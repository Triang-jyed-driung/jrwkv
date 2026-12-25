# SPDX-License-Identifier: Apache-2.0
"""Measure local chat HTTP throughput and time between full decode batches."""

import argparse
import asyncio
import json
import statistics
import time

from aiohttp import TCPConnector
from aiohttp.test_utils import TestClient, TestServer

from jrwkv.engine import AsyncLLM
from jrwkv.runner import GPUModelRunner
from jrwkv.server import create_app


async def benchmark(args):
    calls = []
    clients = args.batch_size // args.n

    class TimedRunner(GPUModelRunner):
        def execute_model(self, batch):
            start = time.perf_counter()
            sampled = super().execute_model(batch)
            end = time.perf_counter()
            full = len(batch.requests) == args.batch_size and all(
                r.output_token_ids for r in batch.requests
            )
            calls.append((start, end, full))
            return sampled

    engine = AsyncLLM(
        args.model,
        device=args.device,
        consistency=args.consistency,
        max_num_seqs=[args.batch_size],
        max_num_batched_tokens=args.max_num_batched_tokens,
        prefix_cache_slots=0,
        runner_factory=TimedRunner,
    )
    body = dict(
        model="rwkv7",
        messages=[{"role": "user", "content": "Hi"}],
        n=args.n,
        max_tokens=args.max_tokens,
        seed=543,
        ignore_eos=True,
        stop_token_ids=[],
        stop=args.stop,
        stream=args.stream,
    )
    if args.stream:
        body["stream_options"] = {"include_usage": True}

    async def request(client):
        async with client.post("/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            if not args.stream:
                result = await response.json()
            else:
                # Only parse the final usage event to minimize client CPU work.
                last = None
                async for line in response.content:
                    if line.startswith(b"data: {"):
                        last = line[6:]
                    if line.startswith(b"data: [DONE]"):
                        break
                if last is None:
                    raise RuntimeError("Empty event stream")
                result = json.loads(last)
            return result["usage"]["completion_tokens"]

    await engine.start()
    try:
        async with TestClient(
            TestServer(create_app(engine)), connector=TCPConnector(limit=clients)
        ) as client:
            # Establish the HTTP connections and warm up both templates and model.
            async with client.post(
                "/v1/chat/completions", json={**body, "max_tokens": 3}
            ) as response:
                response.raise_for_status()
                await response.read()
            connections = await asyncio.gather(
                *(client.get("/health") for _ in range(clients))
            )
            for response in connections:
                response.release()
            calls.clear()
            start = time.perf_counter()
            counts = await asyncio.gather(*(request(client) for _ in range(clients)))
            elapsed = time.perf_counter() - start
    finally:
        await engine.close()

    gaps = [
        (next_start - end) * 1000
        for (_, end, full), (next_start, _, next_full) in zip(calls, calls[1:])
        if full and next_full
    ]
    if not gaps:
        raise RuntimeError("No consecutive full decode batches. Increase --max-tokens.")
    return {
        "batch_size": args.batch_size,
        "clients": clients,
        "n": args.n,
        "stream": args.stream,
        "completion_tokens": sum(counts),
        "tokens_per_second": round(sum(counts) / elapsed, 1),
        "full_decode_intervals": len(gaps),
        "median_gap_ms": round(statistics.median(gaps), 3),
        "p95_gap_ms": round(sorted(gaps)[int(0.95 * len(gaps))], 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--stop", action="append", default=[])
    parser.add_argument("--consistency", choices=("strict", "none"), default="strict")
    args = parser.parse_args()
    if args.batch_size < 1 or args.n < 1 or args.batch_size % args.n:
        parser.error("--batch-size must be positive and divisible by a positive --n")
    print(json.dumps(asyncio.run(benchmark(args)), indent=2))
