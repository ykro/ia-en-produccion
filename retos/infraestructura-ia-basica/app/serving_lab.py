import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any

import httpx
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.gateway import GatewayConfig, create_gateway_app

PRECISION_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def estimate_vram_and_bandwidth(
    params_b: float,
    precision: str,
    seq_len: int,
    concurrency: int,
    layers: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    gpu_vram_gb: float = 24.0,
    gpu_bandwidth_gb_s: float = 300.0,
) -> dict[str, Any]:
    """Estima VRAM en GB decimales (1e9 bytes) y techo de tokens/s en decode por memory bandwidth."""
    if params_b <= 0 or seq_len <= 0 or concurrency <= 0:
        raise ValueError("params_b, seq_len y concurrency deben ser mayores a 0.")
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        raise ValueError("layers, kv_heads y head_dim deben ser mayores a 0.")
    if precision not in PRECISION_BYTES:
        raise ValueError(f"Precisión inválida '{precision}'. Usa {sorted(PRECISION_BYTES)}")
    if gpu_vram_gb <= 0 or gpu_bandwidth_gb_s <= 0:
        raise ValueError("gpu_vram_gb y gpu_bandwidth_gb_s deben ser mayores a 0.")

    bytes_per_param = PRECISION_BYTES[precision]
    # Unidades decimales (1 GB = 1e9 bytes) consistentes con specs de ancho de banda GB/s
    weights_gb = (params_b * 1e9 * bytes_per_param) / 1e9
    # KV cache en FP16 (2 bytes) para K y V: 2 * layers * kv_heads * head_dim * seq_len * 2 bytes
    kv_per_user_gb = (2 * layers * kv_heads * head_dim * seq_len * 2) / 1e9
    kv_total_gb = kv_per_user_gb * concurrency
    overhead_gb = (weights_gb + kv_total_gb) * 0.15
    total_vram_gb = weights_gb + kv_total_gb + overhead_gb

    # En decode (batch=1), cada token lee todos los pesos una vez -> techo = bandwidth_gb_s / weights_gb
    max_single_stream_tok_s = gpu_bandwidth_gb_s / max(weights_gb, 1e-6)

    return {
        "params_b": params_b,
        "precision": precision,
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "unit": "decimal_gb_1e9",
        "weights_gb": round(weights_gb, 2),
        "kv_cache_per_user_gb": round(kv_per_user_gb, 3),
        "kv_cache_total_gb": round(kv_total_gb, 2),
        "overhead_15pct_gb": round(overhead_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "gpu_vram_gb": gpu_vram_gb,
        "fits_on_gpu": total_vram_gb <= gpu_vram_gb,
        "gpu_bandwidth_gb_s": gpu_bandwidth_gb_s,
        "decode_bandwidth_ceiling_tok_s": round(max_single_stream_tok_s, 2),
    }


def estimate_inference_economics(
    monthly_requests: int,
    avg_input_tokens: int = 1200,
    avg_output_tokens: int = 300,
    cached_prefix_ratio: float = 0.60,
    routed_small_ratio: float = 0.70,
    large_in_per_1m: float = 2.50,
    large_out_per_1m: float = 10.00,
    small_in_per_1m: float = 0.15,
    small_out_per_1m: float = 0.60,
    cache_discount: float = 0.75,
    gpu_hourly_usd: float = 1.10,
    gpu_replicas: int = 2,
    replica_output_tok_s: float | None = None,
    peak_factor: float = 2.5,
    monthly_ops_usd: float = 0.0,
) -> dict[str, Any]:
    """Compara costo mensual de API sin optimizar, API con routing+caching y self-hosting GPU."""
    if monthly_requests <= 0 or avg_input_tokens <= 0 or avg_output_tokens <= 0:
        raise ValueError("Volumen y tokens promedio deben ser mayores a 0.")
    if not (0.0 <= cached_prefix_ratio <= 1.0) or not (0.0 <= routed_small_ratio <= 1.0):
        raise ValueError("cached_prefix_ratio y routed_small_ratio deben estar entre 0 y 1.")
    if not (0.0 <= cache_discount <= 1.0):
        raise ValueError("cache_discount debe estar entre 0 y 1.")
    if gpu_hourly_usd <= 0 or gpu_replicas <= 0 or peak_factor < 1.0 or monthly_ops_usd < 0:
        raise ValueError("gpu_hourly_usd, gpu_replicas, peak_factor y monthly_ops_usd deben ser válidos.")
    if replica_output_tok_s is not None and replica_output_tok_s <= 0:
        raise ValueError("replica_output_tok_s debe ser mayor a 0.")

    in_m = (monthly_requests * avg_input_tokens) / 1_000_000.0
    out_m = (monthly_requests * avg_output_tokens) / 1_000_000.0

    api_all_large = in_m * large_in_per_1m + out_m * large_out_per_1m

    eff_in_factor = (1.0 - cached_prefix_ratio) + cached_prefix_ratio * (1.0 - cache_discount)
    cost_small = (in_m * routed_small_ratio * eff_in_factor) * small_in_per_1m + (
        out_m * routed_small_ratio
    ) * small_out_per_1m
    cost_large = (in_m * (1.0 - routed_small_ratio) * eff_in_factor) * large_in_per_1m + (
        out_m * (1.0 - routed_small_ratio)
    ) * large_out_per_1m
    api_optimized = cost_small + cost_large

    # Demanda promedio y pico de tokens de salida sobre 730 horas/mes
    required_avg_output_tok_s = (monthly_requests * avg_output_tokens) / (730.0 * 3600.0)
    required_peak_output_tok_s = required_avg_output_tok_s * peak_factor

    effective_replicas = gpu_replicas
    if replica_output_tok_s is not None:
        min_replicas_for_peak = math.ceil(required_peak_output_tok_s / replica_output_tok_s)
        effective_replicas = max(gpu_replicas, min_replicas_for_peak)

    self_hosted_monthly = gpu_hourly_usd * 730.0 * effective_replicas + monthly_ops_usd
    cost_per_req_opt = api_optimized / monthly_requests

    breakeven_requests: int | None
    breakeven_replicas: int | None = None
    if replica_output_tok_s is None:
        breakeven_requests = math.ceil(self_hosted_monthly / max(cost_per_req_opt, 1e-12))
        breakeven_replicas = effective_replicas
    else:
        cap_per_replica = (replica_output_tok_s * 730.0 * 3600.0) / (avg_output_tokens * peak_factor)
        marginal_gpu_per_req = (gpu_hourly_usd * 730.0) / max(cap_per_replica, 1e-12)
        breakeven_requests = None
        max_replicas_to_scan = gpu_replicas if marginal_gpu_per_req >= cost_per_req_opt else gpu_replicas + 200
        for r in range(gpu_replicas, max_replicas_to_scan + 1):
            cost_r = gpu_hourly_usd * 730.0 * r + monthly_ops_usd
            max_req_r = math.floor(r * cap_per_replica)
            min_req_r = 1 if r == gpu_replicas else math.floor((r - 1) * cap_per_replica) + 1
            candidate = max(math.ceil(cost_r / max(cost_per_req_opt, 1e-12)), min_req_r)
            if candidate <= max_req_r:
                breakeven_requests = candidate
                breakeven_replicas = r
                break

    cheapest_by_cost = "self-hosting" if self_hosted_monthly < api_optimized else "api-optimized"
    capacity_note = (
        f"Capacidad ajustada a {effective_replicas} réplicas para cubrir pico de {round(required_peak_output_tok_s, 1)} tok/s."
        + (
            f" El punto de equilibrio con capacidad pico requiere {breakeven_replicas} réplicas."
            if breakeven_requests is not None and breakeven_replicas is not None
            else " Con estos precios de GPU y throughput, el API optimizado sigue siendo más barato a cualquier volumen."
        )
        if replica_output_tok_s is not None
        else "Comparación con capacidad fija (sin límite de tok/s por réplica). Antes de migrar a self-hosting, pasa --replica-output-tok-s, --peak-factor y --monthly-ops-usd para validar que las réplicas sostengan el pico."
    )

    return {
        "monthly_requests": monthly_requests,
        "required_avg_output_tok_s": round(required_avg_output_tok_s, 1),
        "required_peak_output_tok_s": round(required_peak_output_tok_s, 1),
        "effective_gpu_replicas": effective_replicas,
        "api_all_large_usd": round(api_all_large, 2),
        "api_optimized_routing_cache_usd": round(api_optimized, 2),
        "optimization_savings_pct": round(((api_all_large - api_optimized) / api_all_large) * 100, 1),
        "self_hosted_gpu_monthly_usd": round(self_hosted_monthly, 2),
        "breakeven_monthly_requests_vs_optimized_api": breakeven_requests,
        "breakeven_gpu_replicas": breakeven_replicas,
        "cheapest_by_cost": cheapest_by_cost,
        "capacity_note": capacity_note,
    }


async def _start_ephemeral_uvicorn(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], str]:
    """Levanta Uvicorn sobre 127.0.0.1 en un puerto efímero para medir streaming por TCP."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(128)
    sock.setblocking(False)

    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, f"http://127.0.0.1:{port}"


async def run_load_test(
    total_requests: int = 16,
    concurrency: int = 8,
    max_tokens: int = 10,
    max_gateway_concurrency: int = 4,
    max_queue_waiters: int = 4,
    rate_limit_per_min: int = 200,
    base_url: str | None = None,
    gateway_config: GatewayConfig | None = None,
) -> dict[str, Any]:
    """Corre un load test concurrente sobre HTTP midiendo TTFT, TPOT, p95, throughput y 200/429/503."""
    ttft_list: list[float] = []
    tpot_list: list[float] = []
    e2e_list: list[float] = []
    status_counts: dict[str, int] = {}
    total_tokens_received = 0
    wall_sec = 1e-6

    server: uvicorn.Server | None = None
    server_task: asyncio.Task[None] | None = None

    if base_url:
        target_url = base_url
    else:
        cfg = gateway_config or GatewayConfig(
            max_concurrency=max_gateway_concurrency,
            max_queue_waiters=max_queue_waiters,
            rate_limit_per_min=rate_limit_per_min,
            base_ttft_ms=20.0,
            base_tpot_ms=6.0,
        )
        app = create_gateway_app(cfg)
        server, server_task, target_url = await _start_ephemeral_uvicorn(app)

    client_sem = asyncio.Semaphore(concurrency)

    try:
        async with httpx.AsyncClient(base_url=target_url, timeout=15.0) as client:
            async def one_request(i: int) -> None:
                nonlocal total_tokens_received
                async with client_sem:
                    req_start = time.perf_counter()
                    first_tok_at: float | None = None
                    last_tok_at: float | None = None
                    tok_count = 0
                    got_done = False
                    had_error = False
                    headers = {"X-Api-Key": f"tenant-{(i % 3) + 1}"}
                    body = {
                        "prompt": f"Diagnóstico rápido de latencia #{i}" if i % 2 == 0 else f"Optimiza la arquitectura SQL del servicio #{i}",
                        "max_tokens": max_tokens,
                        "cached_prefix_tokens": 800 if i % 2 == 0 else 0,
                    }
                    try:
                        async with client.stream("POST", "/v1/stream", json=body, headers=headers) as resp:
                            code = str(resp.status_code)
                            status_counts[code] = status_counts.get(code, 0) + 1
                            if resp.status_code != 200:
                                await resp.aread()
                                return
                            current_event = "message"
                            async for line in resp.aiter_lines():
                                if line.startswith("event:"):
                                    current_event = line.split(":", 1)[1].strip()
                                elif line.startswith("data:"):
                                    if current_event == "token":
                                        now = time.perf_counter()
                                        if first_tok_at is None:
                                            first_tok_at = now
                                        last_tok_at = now
                                        tok_count += 1
                                    elif current_event == "done":
                                        got_done = True
                                    elif current_event == "error":
                                        had_error = True
                    except httpx.HTTPError:
                        status_counts["stream_incomplete"] = status_counts.get("stream_incomplete", 0) + 1
                        return

                    end = time.perf_counter()
                    if had_error:
                        status_counts["stream_error"] = status_counts.get("stream_error", 0) + 1
                        return
                    if not got_done or first_tok_at is None or last_tok_at is None:
                        status_counts["stream_incomplete"] = status_counts.get("stream_incomplete", 0) + 1
                        return

                    ttft_ms = (first_tok_at - req_start) * 1000.0
                    e2e_ms = (end - req_start) * 1000.0
                    ttft_list.append(ttft_ms)
                    e2e_list.append(e2e_ms)
                    total_tokens_received += tok_count
                    if tok_count > 1:
                        tpot_list.append(((last_tok_at - first_tok_at) * 1000.0) / (tok_count - 1))

            wall_start = time.perf_counter()
            await asyncio.gather(*(one_request(i) for i in range(total_requests)))
            wall_sec = max(time.perf_counter() - wall_start, 1e-6)

            metrics_resp = await client.get("/metrics")
            gateway_metrics = metrics_resp.json() if metrics_resp.status_code == 200 else {}
    finally:
        if server is not None and server_task is not None:
            server.should_exit = True
            await server_task

    return {
        "total_requests": total_requests,
        "client_concurrency": concurrency,
        "successful_streams": len(ttft_list),
        "wall_time_sec": round(wall_sec, 3),
        "status_counts": status_counts,
        "tokens_received": total_tokens_received,
        "throughput_tok_s": round(total_tokens_received / wall_sec, 1),
        "ttft_ms": {"p50": percentile(ttft_list, 50), "p95": percentile(ttft_list, 95)},
        "tpot_ms": {"p50": percentile(tpot_list, 50), "p95": percentile(tpot_list, 95)},
        "e2e_ms": {"p50": percentile(e2e_list, 50), "p95": percentile(e2e_list, 95)},
        "gateway_metrics": gateway_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Laboratorio local de Serving y Escala de Modelos")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_load = sub.add_parser("load-test")
    p_load.add_argument("--requests", type=int, default=16)
    p_load.add_argument("--concurrency", type=int, default=8)
    p_load.add_argument("--max-tokens", type=int, default=10)
    p_load.add_argument("--max-gateway-concurrency", type=int, default=4)
    p_load.add_argument("--max-queue-waiters", type=int, default=4)
    p_load.add_argument("--rate-limit-per-min", type=int, default=200)
    p_load.add_argument("--base-url", default=os.getenv("TARGET_BASE_URL") or None)

    p_vram = sub.add_parser("vram-budget")
    p_vram.add_argument("--params-b", type=float, default=8.0)
    p_vram.add_argument("--precision", default="int4", choices=sorted(PRECISION_BYTES))
    p_vram.add_argument("--seq-len", type=int, default=8192)
    p_vram.add_argument("--concurrency", type=int, default=8)
    p_vram.add_argument("--layers", type=int, default=32)
    p_vram.add_argument("--kv-heads", type=int, default=8)
    p_vram.add_argument("--head-dim", type=int, default=128)
    p_vram.add_argument("--gpu-vram-gb", type=float, default=24.0)
    p_vram.add_argument("--gpu-bandwidth-gb-s", type=float, default=300.0)

    p_econ = sub.add_parser("economics")
    p_econ.add_argument("--monthly-requests", type=int, default=500_000)
    p_econ.add_argument("--avg-input-tokens", type=int, default=1200)
    p_econ.add_argument("--avg-output-tokens", type=int, default=300)
    p_econ.add_argument("--cached-prefix-ratio", type=float, default=0.60)
    p_econ.add_argument("--routed-small-ratio", type=float, default=0.70)
    p_econ.add_argument("--large-in-per-1m", type=float, default=2.50)
    p_econ.add_argument("--large-out-per-1m", type=float, default=10.00)
    p_econ.add_argument("--small-in-per-1m", type=float, default=0.15)
    p_econ.add_argument("--small-out-per-1m", type=float, default=0.60)
    p_econ.add_argument("--cache-discount", type=float, default=0.75)
    p_econ.add_argument("--gpu-hourly-usd", type=float, default=1.10)
    p_econ.add_argument("--gpu-replicas", type=int, default=2)
    p_econ.add_argument("--replica-output-tok-s", type=float, default=None)
    p_econ.add_argument("--peak-factor", type=float, default=2.5)
    p_econ.add_argument("--monthly-ops-usd", type=float, default=0.0)

    args = parser.parse_args()
    exit_code = 0
    if args.cmd == "load-test":
        res = asyncio.run(
            run_load_test(
                total_requests=args.requests,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                max_gateway_concurrency=args.max_gateway_concurrency,
                max_queue_waiters=args.max_queue_waiters,
                rate_limit_per_min=args.rate_limit_per_min,
                base_url=args.base_url,
            )
        )
        sc = res.get("status_counts", {})
        if sc.get("stream_error", 0) > 0 or sc.get("stream_incomplete", 0) > 0:
            exit_code = 1
    elif args.cmd == "vram-budget":
        res = estimate_vram_and_bandwidth(
            params_b=args.params_b,
            precision=args.precision,
            seq_len=args.seq_len,
            concurrency=args.concurrency,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            gpu_vram_gb=args.gpu_vram_gb,
            gpu_bandwidth_gb_s=args.gpu_bandwidth_gb_s,
        )
    elif args.cmd == "economics":
        res = estimate_inference_economics(
            monthly_requests=args.monthly_requests,
            avg_input_tokens=args.avg_input_tokens,
            avg_output_tokens=args.avg_output_tokens,
            cached_prefix_ratio=args.cached_prefix_ratio,
            routed_small_ratio=args.routed_small_ratio,
            large_in_per_1m=args.large_in_per_1m,
            large_out_per_1m=args.large_out_per_1m,
            small_in_per_1m=args.small_in_per_1m,
            small_out_per_1m=args.small_out_per_1m,
            cache_discount=args.cache_discount,
            gpu_hourly_usd=args.gpu_hourly_usd,
            gpu_replicas=args.gpu_replicas,
            replica_output_tok_s=args.replica_output_tok_s,
            peak_factor=args.peak_factor,
            monthly_ops_usd=args.monthly_ops_usd,
        )
    else:
        return 1

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
