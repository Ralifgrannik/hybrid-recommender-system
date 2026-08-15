"""Small asynchronous latency benchmark for the recommendation endpoint."""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx


async def benchmark(base_url: str, requests: int, concurrency: int) -> dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    failures = 0

    async with httpx.AsyncClient(base_url=base_url, timeout=10) as client:

        async def send(index: int) -> None:
            nonlocal failures
            async with semaphore:
                started = time.perf_counter()
                response = await client.get(f"/v1/recommendations/{index % 10 + 1}?limit=10")
                latencies.append((time.perf_counter() - started) * 1000)
                if response.status_code != 200:
                    failures += 1

        await asyncio.gather(*(send(index) for index in range(requests)))

    ordered = sorted(latencies)
    return {
        "requests": float(requests),
        "failures": float(failures),
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": ordered[int(0.50 * (len(ordered) - 1))],
        "p95_ms": ordered[int(0.95 * (len(ordered) - 1))],
        "p99_ms": ordered[int(0.99 * (len(ordered) - 1))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    results = asyncio.run(benchmark(args.base_url, args.requests, args.concurrency))
    for key, value in results.items():
        print(f"{key}: {value:.2f}")


if __name__ == "__main__":
    main()
