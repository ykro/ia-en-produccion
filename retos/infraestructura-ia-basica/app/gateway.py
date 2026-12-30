import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import random
import time
from typing import AsyncIterator, Callable

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send


class StreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(..., min_length=2, max_length=4000)
    max_tokens: int = Field(default=12, ge=1, le=128)
    complexity: str = Field(default="auto", pattern="^(auto|simple|complex)$")
    cached_prefix_tokens: int = Field(default=0, ge=0, le=32000)


@dataclass
class GatewayConfig:
    max_concurrency: int = 4
    max_queue_waiters: int = 4
    acquire_timeout_sec: float = 5.0
    rate_limit_per_min: int = 60
    base_ttft_ms: float = 25.0
    base_tpot_ms: float = 6.0
    upstream_transient_fail_prob: float = 0.0
    max_upstream_retries: int = 2


@dataclass
class GatewayState:
    config: GatewayConfig
    semaphore: asyncio.Semaphore = field(init=False)
    in_flight: int = 0
    queued: int = 0
    total_requests: int = 0
    completed: int = 0
    rate_limited_429: int = 0
    rejected_503_backpressure: int = 0
    cancelled: int = 0
    upstream_retries: int = 0
    upstream_errors: int = 0
    routed_small: int = 0
    routed_large: int = 0
    tenant_windows: dict[str, deque[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.config.max_concurrency)


class ManagedStreamingResponse(StreamingResponse):
    """Garantiza liberar el permiso de concurrencia aun si falla http.response.start."""

    def __init__(self, content: AsyncIterator[str], release_once: Callable[[], None], **kwargs):
        super().__init__(content, **kwargs)
        self._release_once = release_once

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release_once()


def route_model(prompt: str, complexity: str) -> str:
    if complexity == "small" or complexity == "simple":
        return "small-fast"
    if complexity == "complex":
        return "large-accurate"
    complex_signals = ("arquitectura", "postmortem", "migración", "optimiza", "sql")
    if len(prompt) > 160 or any(s in prompt.lower() for s in complex_signals):
        return "large-accurate"
    return "small-fast"


def _check_rate_limit(state: GatewayState, tenant_key: str, now: float) -> tuple[bool, int]:
    """Rate limit por X-Api-Key declarada dentro del proceso actual (en multi-worker usar Redis)."""
    window = state.tenant_windows.setdefault(tenant_key, deque())
    cutoff = now - 60.0
    while window and window[0] <= cutoff:
        window.popleft()
    if len(window) >= state.config.rate_limit_per_min:
        retry_after = max(1, math.ceil(window[0] + 60.0 - now))
        return False, retry_after
    window.append(now)
    return True, 0


def create_gateway_app(
    config: GatewayConfig | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    cfg = config or GatewayConfig(
        max_concurrency=int(os.getenv("MAX_CONCURRENCY", "4")),
        max_queue_waiters=int(os.getenv("MAX_QUEUE_WAITERS", "4")),
        acquire_timeout_sec=float(os.getenv("ACQUIRE_TIMEOUT_SEC", "5.0")),
        rate_limit_per_min=int(os.getenv("RATE_LIMIT_PER_MIN", "60")),
        base_ttft_ms=float(os.getenv("BASE_TTFT_MS", "25")),
        base_tpot_ms=float(os.getenv("BASE_TPOT_MS", "6")),
    )
    now_fn = clock or time.monotonic
    state = GatewayState(config=cfg)
    app = FastAPI(title="asistente-ia · Serving Gateway Async")
    app.state.gateway = state

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "max_concurrency": state.config.max_concurrency,
            "max_queue_waiters": state.config.max_queue_waiters,
            "in_flight": state.in_flight,
            "queued": state.queued,
        }

    @app.get("/metrics")
    async def metrics():
        return {
            "total_requests": state.total_requests,
            "completed": state.completed,
            "rate_limited_429": state.rate_limited_429,
            "rejected_503_backpressure": state.rejected_503_backpressure,
            "cancelled": state.cancelled,
            "upstream_retries": state.upstream_retries,
            "upstream_errors": state.upstream_errors,
            "in_flight": state.in_flight,
            "queued": state.queued,
            "routed_small": state.routed_small,
            "routed_large": state.routed_large,
        }

    @app.post("/v1/stream")
    async def stream_inference(
        req: StreamRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ):
        state.total_requests += 1
        tenant_key = (x_api_key or "").strip()
        if not tenant_key:
            raise HTTPException(status_code=401, detail="Falta cabecera X-Api-Key.")

        allowed, retry_after = _check_rate_limit(state, tenant_key, now_fn())
        if not allowed:
            state.rate_limited_429 += 1
            raise HTTPException(
                status_code=429,
                detail="Rate limit por tenant excedido.",
                headers={"Retry-After": str(retry_after)},
            )

        # Rechaza con 503 antes de enviar cabeceras HTTP 200 si el queue llegó al tope
        if state.in_flight >= state.config.max_concurrency and state.queued >= state.config.max_queue_waiters:
            state.rejected_503_backpressure += 1
            raise HTTPException(
                status_code=503,
                detail="Gateway saturado (queue lleno). Aplica backoff con jitter.",
                headers={"Retry-After": "1"},
            )

        model = route_model(req.prompt, req.complexity)
        if model == "small-fast":
            state.routed_small += 1
        else:
            state.routed_large += 1

        waiting = False
        acquired = False
        try:
            if state.semaphore.locked():
                if state.queued >= state.config.max_queue_waiters:
                    state.rejected_503_backpressure += 1
                    raise HTTPException(
                        status_code=503,
                        detail="Gateway saturado (queue lleno). Aplica backoff con jitter.",
                        headers={"Retry-After": "1"},
                    )
                state.queued += 1
                waiting = True

            try:
                await asyncio.wait_for(
                    state.semaphore.acquire(),
                    timeout=state.config.acquire_timeout_sec,
                )
            except asyncio.TimeoutError as exc:
                state.rejected_503_backpressure += 1
                raise HTTPException(
                    status_code=503,
                    detail="Timeout esperando capacidad disponible en el gateway.",
                    headers={"Retry-After": "1"},
                ) from exc

            acquired = True
            if waiting:
                state.queued = max(0, state.queued - 1)
                waiting = False
            state.in_flight += 1
        except BaseException:
            if waiting:
                state.queued = max(0, state.queued - 1)
            if acquired:
                state.in_flight = max(0, state.in_flight - 1)
                state.semaphore.release()
            raise

        released = False

        def release_once() -> None:
            nonlocal released
            if not released:
                released = True
                state.in_flight = max(0, state.in_flight - 1)
                state.semaphore.release()

        async def event_stream() -> AsyncIterator[str]:
            try:
                upstream_failed = False
                for attempt in range(state.config.max_upstream_retries + 1):
                    if (
                        state.config.upstream_transient_fail_prob > 0.0
                        and random.random() < state.config.upstream_transient_fail_prob
                    ):
                        if attempt < state.config.max_upstream_retries:
                            state.upstream_retries += 1
                            await asyncio.sleep(0.01 * (2 ** attempt) + random.uniform(0.0, 0.005))
                            continue
                        upstream_failed = True
                        break
                    break

                if upstream_failed:
                    state.upstream_errors += 1
                    err = json.dumps(
                        {
                            "error": "upstream_unavailable",
                            "retries": state.config.max_upstream_retries,
                        },
                        ensure_ascii=False,
                    )
                    yield f"event: error\ndata: {err}\n\n"
                    return

                # Prefill (TTFT) ajustado por concurrencia activa y prefix caching
                cache_factor = 0.65 if req.cached_prefix_tokens > 0 else 1.0
                load_factor = 1.0 + 0.12 * max(state.in_flight - 1, 0)
                ttft_sec = (state.config.base_ttft_ms / 1000.0) * cache_factor * load_factor
                await asyncio.sleep(ttft_sec)

                tpot_sec = (state.config.base_tpot_ms / 1000.0) * (1.0 + 0.08 * max(state.in_flight - 1, 0))
                if model == "large-accurate":
                    tpot_sec *= 1.4

                for idx in range(req.max_tokens):
                    if await request.is_disconnected():
                        state.cancelled += 1
                        return
                    chunk = json.dumps(
                        {"index": idx, "token": f"tok{idx}", "model": model},
                        ensure_ascii=False,
                    )
                    yield f"event: token\ndata: {chunk}\n\n"
                    if idx < req.max_tokens - 1:
                        await asyncio.sleep(tpot_sec)

                done = json.dumps(
                    {
                        "model": model,
                        "tokens_emitted": req.max_tokens,
                        "cached_prefix_tokens": req.cached_prefix_tokens,
                    },
                    ensure_ascii=False,
                )
                yield f"event: done\ndata: {done}\n\n"
                state.completed += 1
            except asyncio.CancelledError:
                state.cancelled += 1
                raise
            finally:
                release_once()

        return ManagedStreamingResponse(
            event_stream(),
            release_once=release_once,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_gateway_app()
