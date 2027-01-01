#!/usr/bin/env python3
"""推理延迟与吞吐基准测试工具（纯标准库，keep-alive 长连接）。

用法：
    python tools/benchmark_latency.py --url http://127.0.0.1:8091 --agent demo --requests 300 --concurrency 1,4,16
"""

from __future__ import annotations

import argparse
import http.client
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

CASES = [
    ("short", "查一下天气", {"multi_segment": False}),
    ("medium", "明天北京朝阳区天气怎么样，会不会下雨啊", {"multi_segment": False}),
    (
        "long",
        "明天北京朝阳区的天气到底怎么样啊听说有一股冷空气要来了不知道会不会下雨降温我要不要出门的时候多穿一点衣服",
        {"multi_segment": False},
    ),
    (
        "multi_segment",
        "明天北京天气怎么样。顺便帮我看看今天农历是多少。如果下雨我就不出门去公园跑步了。",
        {"multi_segment": True},
    ),
]


def parse_metrics(text: str) -> tuple[int, float]:
    reqs = 0
    total_ms = 0.0
    for line in text.splitlines():
        if line.startswith("inference_requests_total "):
            reqs = int(float(line.split()[1]))
        elif line.startswith("inference_latency_ms_total "):
            total_ms = float(line.split()[1])
    return reqs, total_ms


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((p / 100.0) * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def run_batch(host: str, port: int, path: str, payload: dict, n: int, concurrency: int) -> dict:
    local = threading.local()

    def get_conn() -> http.client.HTTPConnection:
        conn = getattr(local, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection(host, port, timeout=60)
            local.conn = conn
        return conn

    def request_once() -> float:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        t0 = time.perf_counter()
        for attempt in (0, 1):
            conn = get_conn()
            try:
                conn.request(
                    "POST",
                    path,
                    body=body,
                    headers={
                        "Content-Type": "application/json; charset=utf-8",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                raw = resp.read()
                if resp.will_close:
                    conn.close()
                    local.conn = None
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:200]!r}")
                return (time.perf_counter() - t0) * 1000.0
            except (http.client.HTTPException, OSError):
                conn.close()
                local.conn = None
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    # 预热连接
    conns = [http.client.HTTPConnection(host, port, timeout=10) for _ in range(concurrency)]
    for c in conns:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        c.request(
            "POST", path, body=body, headers={"Content-Type": "application/json; charset=utf-8"}
        )
        r = c.getresponse()
        r.read()
    for c in conns:
        c.close()

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: request_once(), range(n)))
    wall_s = time.perf_counter() - t_start

    sorted_ms = sorted(results)
    mean_ms = statistics.mean(results)
    qps = n / wall_s if wall_s > 0 else 0.0
    return {
        "n": n,
        "concurrency": concurrency,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(percentile(sorted_ms, 50), 2),
        "p95_ms": round(percentile(sorted_ms, 95), 2),
        "p99_ms": round(percentile(sorted_ms, 99), 2),
        "max_ms": round(sorted_ms[-1], 2),
        "qps": round(qps, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark dx-isd /predict latency and throughput")
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    parser.add_argument("--agent", default="demo")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", default="1,4,16")
    args = parser.parse_args()

    u = urlparse(args.url)
    host, port = u.hostname, u.port or 80
    path = f"/v1/agents/{args.agent}/predict"

    meta_conn = http.client.HTTPConnection(host, port, timeout=10)
    meta_conn.request("GET", "/metrics")
    r0, t0 = parse_metrics(meta_conn.getresponse().read().decode())

    all_rows = []
    for case_name, text, extra in CASES:
        for c in [int(x) for x in args.concurrency.split(",")]:
            payload = {"text": text, "top_k": 3, **extra}
            summary = run_batch(host, port, path, payload, args.requests, c)
            summary["case"] = case_name
            summary["chars"] = len(text)
            all_rows.append(summary)
            print(
                f"{case_name:13s} ({len(text):2d}字) c={c:2d} | "
                f"client mean={summary['mean_ms']:6.2f}ms p50={summary['p50_ms']:6.2f} "
                f"p95={summary['p95_ms']:6.2f} p99={summary['p99_ms']:6.2f} | qps={summary['qps']:7.1f}",
                flush=True,
            )

    meta_conn.request("GET", "/metrics")
    r1, t1 = parse_metrics(meta_conn.getresponse().read().decode())
    meta_conn.close()
    total_reqs = r1 - r0
    if total_reqs > 0:
        print(f"SERVER_INTERNAL_MEAN_MS={(t1 - t0) / total_reqs:.2f} (requests={total_reqs})")

    print("\nJSON_SUMMARY=" + json.dumps(all_rows, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
