import asyncio
import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import pytest

from app.gateway import GatewayConfig, create_gateway_app
from app.serving_lab import (
    _start_ephemeral_uvicorn,
    estimate_inference_economics,
    estimate_vram_and_bandwidth,
    run_load_test,
)


def test_rate_limit_isolates_tenants_computes_retry_after_and_recovers_after_window():
    async def _run():
        clock_now = [1000.0]
        app = create_gateway_app(
            GatewayConfig(max_concurrency=4, max_queue_waiters=4, rate_limit_per_min=2, base_ttft_ms=5, base_tpot_ms=1),
            clock=lambda: clock_now[0],
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            no_key = await client.post("/v1/stream", json={"prompt": "hola mundo", "max_tokens": 3})
            assert no_key.status_code == 401

            blank = await client.post("/v1/stream", headers={"X-Api-Key": "t1"}, json={"prompt": "   ", "max_tokens": 2})
            assert blank.status_code == 422

            r1 = await client.post("/v1/stream", headers={"X-Api-Key": "t1"}, json={"prompt": "hola uno", "max_tokens": 2})
            clock_now[0] += 10.0
            r2 = await client.post("/v1/stream", headers={"X-Api-Key": "t1"}, json={"prompt": "hola dos", "max_tokens": 2})
            clock_now[0] += 5.0
            r3 = await client.post("/v1/stream", headers={"X-Api-Key": "t1"}, json={"prompt": "hola tres", "max_tokens": 2})
            other = await client.post("/v1/stream", headers={"X-Api-Key": "t2"}, json={"prompt": "hola t2", "max_tokens": 2})

            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
            # La primera entrada fue en t=1000 y ahora es t=1015 -> faltan 45 segundos
            assert r3.headers.get("Retry-After") == "45"
            assert other.status_code == 200

            # Al llegar a t=1060 expira la entrada de t=1000 (<= cutoff) y vuelve a aceptar
            clock_now[0] = 1060.0
            recovered = await client.post("/v1/stream", headers={"X-Api-Key": "t1"}, json={"prompt": "hola cuatro", "max_tokens": 2})
            assert recovered.status_code == 200

    asyncio.run(_run())


def test_backpressure_rejects_excess_load_with_503_and_releases_semaphore():
    async def _run():
        app = create_gateway_app(
            GatewayConfig(
                max_concurrency=1,
                max_queue_waiters=1,
                rate_limit_per_min=100,
                base_ttft_ms=40,
                base_tpot_ms=10,
            )
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def hit(i: int) -> int:
                resp = await client.post(
                    "/v1/stream",
                    headers={"X-Api-Key": f"t{i}"},
                    json={"prompt": f"consulta #{i}", "max_tokens": 4},
                )
                return resp.status_code

            codes = await asyncio.gather(*(hit(i) for i in range(6)))
            assert 200 in codes
            assert 503 in codes

            metrics = (await client.get("/metrics")).json()
            assert metrics["in_flight"] == 0
            assert metrics["queued"] == 0
            assert metrics["rejected_503_backpressure"] >= 1

    asyncio.run(_run())


def test_acquire_timeout_returns_503_and_cleans_queue():
    async def _run():
        app = create_gateway_app(
            GatewayConfig(
                max_concurrency=1,
                max_queue_waiters=2,
                acquire_timeout_sec=0.05,
                rate_limit_per_min=50,
                base_ttft_ms=150,
                base_tpot_ms=20,
            )
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            slow_task = asyncio.create_task(
                client.post("/v1/stream", headers={"X-Api-Key": "slow"}, json={"prompt": "petición lenta", "max_tokens": 4})
            )
            await asyncio.sleep(0.01)
            timed_out = await client.post(
                "/v1/stream",
                headers={"X-Api-Key": "waiter"},
                json={"prompt": "petición en cola", "max_tokens": 2},
            )
            slow_resp = await slow_task

            assert slow_resp.status_code == 200
            assert timed_out.status_code == 503
            metrics = (await client.get("/metrics")).json()
            assert metrics["in_flight"] == 0
            assert metrics["queued"] == 0
            assert metrics["rejected_503_backpressure"] >= 1

    asyncio.run(_run())


def test_client_cancellation_over_tcp_marks_cancelled_and_frees_slot():
    async def _run():
        app = create_gateway_app(
            GatewayConfig(
                max_concurrency=1,
                max_queue_waiters=0,
                rate_limit_per_min=50,
                base_ttft_ms=10,
                base_tpot_ms=40,
            )
        )
        server, server_task, base_url = await _start_ephemeral_uvicorn(app)
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
                async with client.stream(
                    "POST",
                    "/v1/stream",
                    headers={"X-Api-Key": "cancel-user"},
                    json={"prompt": "stream largo por tcp", "max_tokens": 30},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data:"):
                            break  # cierra el socket TCP tras el primer token

                # Espera acotada a que el servidor detecte la desconexión TCP y libere el slot
                metrics = {}
                for _ in range(40):
                    metrics = (await client.get("/metrics")).json()
                    if metrics["in_flight"] == 0 and metrics["cancelled"] >= 1:
                        break
                    await asyncio.sleep(0.05)

                assert metrics["cancelled"] == 1
                assert metrics["completed"] == 0
                assert metrics["in_flight"] == 0
                assert metrics["queued"] == 0

                # Confirma que el slot vuelve a aceptar tráfico inmediatamente
                follow_up = await client.post(
                    "/v1/stream",
                    headers={"X-Api-Key": "next-user"},
                    json={"prompt": "consulta posterior", "max_tokens": 3},
                )
                assert follow_up.status_code == 200
        finally:
            server.should_exit = True
            await server_task

    asyncio.run(_run())


def test_semaphore_released_if_send_fails_on_response_start():
    async def _run():
        app = create_gateway_app(
            GatewayConfig(max_concurrency=1, max_queue_waiters=0, rate_limit_per_min=50, base_ttft_ms=5, base_tpot_ms=5)
        )
        body_bytes = json.dumps({"prompt": "hola fallo header", "max_tokens": 4}).encode("utf-8")
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def failing_send(message):
            if message["type"] == "http.response.start":
                raise OSError("broken pipe al emitir cabeceras")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/stream",
            "raw_path": b"/v1/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"x-api-key", b"header-fail-user"),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }

        saw_os_error = False
        try:
            await app(scope, receive, failing_send)
        except* OSError:
            saw_os_error = True

        assert saw_os_error is True

        state = app.state.gateway
        assert state.in_flight == 0
        assert not state.semaphore.locked()

    asyncio.run(_run())


def test_upstream_failure_emits_error_event_and_load_test_excludes_it():
    async def _run():
        fail_cfg = GatewayConfig(
            max_concurrency=2,
            max_queue_waiters=2,
            rate_limit_per_min=50,
            base_ttft_ms=5,
            base_tpot_ms=2,
            upstream_transient_fail_prob=1.0,
            max_upstream_retries=2,
        )
        res = await run_load_test(
            total_requests=2,
            concurrency=2,
            max_tokens=4,
            gateway_config=fail_cfg,
        )
        assert res["status_counts"].get("stream_error", 0) == 2
        assert res["successful_streams"] == 0
        assert res["tokens_received"] == 0
        assert res["ttft_ms"]["p50"] is None
        assert res["tpot_ms"]["p50"] is None
        assert res["gateway_metrics"]["completed"] == 0
        assert res["gateway_metrics"]["upstream_errors"] == 2
        assert res["gateway_metrics"]["upstream_retries"] == 4
        assert res["gateway_metrics"]["in_flight"] == 0

    asyncio.run(_run())


def test_load_test_reports_ttft_tpot_p95_and_throughput():
    res = asyncio.run(
        run_load_test(
            total_requests=10,
            concurrency=4,
            max_tokens=6,
            max_gateway_concurrency=4,
            max_queue_waiters=4,
        )
    )
    assert res["status_counts"].get("200", 0) == 10
    assert res["successful_streams"] == 10
    assert res["throughput_tok_s"] > 0
    assert res["ttft_ms"]["p50"] is not None and 0 < res["ttft_ms"]["p50"] <= res["ttft_ms"]["p95"]
    assert res["tpot_ms"]["p50"] is not None and 0 < res["tpot_ms"]["p50"] <= res["tpot_ms"]["p95"]
    assert res["gateway_metrics"]["in_flight"] == 0


def test_vram_quantization_uses_decimal_gb_and_exact_bandwidth_ceilings():
    fp16 = estimate_vram_and_bandwidth(params_b=8.0, precision="fp16", seq_len=8192, concurrency=8, gpu_vram_gb=24.0, gpu_bandwidth_gb_s=300.0)
    int4 = estimate_vram_and_bandwidth(params_b=8.0, precision="int4", seq_len=8192, concurrency=8, gpu_vram_gb=24.0, gpu_bandwidth_gb_s=300.0)

    assert fp16["weights_gb"] == 16.0
    assert int4["weights_gb"] == 4.0
    assert fp16["decode_bandwidth_ceiling_tok_s"] == 18.75
    assert int4["decode_bandwidth_ceiling_tok_s"] == 75.0
    assert int4["fits_on_gpu"] is True
    assert fp16["fits_on_gpu"] is False

    llama70 = estimate_vram_and_bandwidth(
        params_b=70.0,
        precision="int4",
        seq_len=8192,
        concurrency=8,
        layers=80,
        kv_heads=8,
        head_dim=128,
        gpu_vram_gb=80.0,
        gpu_bandwidth_gb_s=2000.0,
    )
    assert llama70["weights_gb"] == 35.0
    assert llama70["layers"] == 80
    assert llama70["fits_on_gpu"] is True


def test_economics_routing_caching_and_capacity_check():
    low_vol = estimate_inference_economics(monthly_requests=200_000, gpu_hourly_usd=1.50, gpu_replicas=2)
    high_vol = estimate_inference_economics(monthly_requests=5_000_000, gpu_hourly_usd=1.50, gpu_replicas=2)
    sized = estimate_inference_economics(
        monthly_requests=5_000_000,
        gpu_hourly_usd=1.50,
        gpu_replicas=2,
        replica_output_tok_s=300.0,
        peak_factor=2.5,
        monthly_ops_usd=1500.0,
    )

    assert low_vol["api_optimized_routing_cache_usd"] < low_vol["api_all_large_usd"]
    assert low_vol["optimization_savings_pct"] > 50.0
    assert low_vol["cheapest_by_cost"] == "api-optimized"
    assert high_vol["cheapest_by_cost"] == "self-hosting"
    assert 570.0 <= high_vol["required_avg_output_tok_s"] <= 572.0
    # 570.8 * 2.5 = 1427 tok/s -> requiere 5 réplicas de 300 tok/s
    assert sized["effective_gpu_replicas"] == 5

    # Break-even que cruza de 2 a 3 réplicas debe sostener capacidad y ser realmente <= API optimizado
    crossing = estimate_inference_economics(
        monthly_requests=500_000,
        gpu_hourly_usd=1.50,
        gpu_replicas=2,
        replica_output_tok_s=300.0,
        peak_factor=2.5,
        monthly_ops_usd=1500.0,
    )
    be_req = crossing["breakeven_monthly_requests_vs_optimized_api"]
    assert be_req is not None
    assert crossing["breakeven_gpu_replicas"] == 3
    at_breakeven = estimate_inference_economics(
        monthly_requests=be_req,
        gpu_hourly_usd=1.50,
        gpu_replicas=2,
        replica_output_tok_s=300.0,
        peak_factor=2.5,
        monthly_ops_usd=1500.0,
    )
    assert at_breakeven["effective_gpu_replicas"] == 3
    assert at_breakeven["self_hosted_gpu_monthly_usd"] <= at_breakeven["api_optimized_routing_cache_usd"]


def test_cli_subcommands_return_valid_json():
    script = ROOT_DIR / "app" / "serving_lab.py"
    for cmd in [
        ["load-test", "--requests", "6", "--concurrency", "3", "--max-tokens", "4"],
        ["vram-budget", "--params-b", "8", "--precision", "int4", "--seq-len", "8192", "--concurrency", "8", "--layers", "32", "--kv-heads", "8", "--head-dim", "128"],
        ["economics", "--monthly-requests", "500000", "--routed-small-ratio", "0.7", "--cached-prefix-ratio", "0.6"],
    ]:
        proc = subprocess.run(
            [sys.executable, str(script), *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        assert isinstance(json.loads(proc.stdout), dict)


def test_cli_load_test_exits_1_on_incomplete_stream_and_excludes_from_metrics():
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    async def _run():
        broken_app = FastAPI()

        @broken_app.get("/metrics")
        async def metrics():
            return {"broken": True}

        @broken_app.post("/v1/stream")
        async def broken_stream():
            async def gen():
                yield 'event: token\ndata: {"index": 0, "token": "tok0"}\n\n'
                # Cierra sin emitir event: done

            return StreamingResponse(gen(), media_type="text/event-stream")

        server, server_task, base_url = await _start_ephemeral_uvicorn(broken_app)
        try:
            script = ROOT_DIR / "app" / "serving_lab.py"
            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(script), "load-test", "--requests", "2", "--concurrency", "1", "--base-url", base_url],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 1
            payload = json.loads(proc.stdout)
            assert payload["status_counts"].get("stream_incomplete") == 2
            assert payload["tokens_received"] == 0
            assert payload["ttft_ms"]["p50"] is None
            assert payload["tpot_ms"]["p50"] is None
        finally:
            server.should_exit = True
            await server_task

    asyncio.run(_run())
