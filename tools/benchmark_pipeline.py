"""Measure synchronized GPU decode at total B=1,2,4, including sampling.

Requires both local native packages. Does not start an HTTP service.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from jrwkv.io import RwkvTokenizer
from jrwkv.request import Request, SchedulerOutput
from jrwkv.runner import GPUModelRunner
from jrwkv.sampling_params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--device", default="cuda:0,cuda:1")
    parser.add_argument("--consistency", choices=("strict", "none"), default="strict")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument(
        "--blas-workspace-mib", type=int,
        help="limit BLAS workspaces for memory-constrained tests (recent PyTorch)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.blas_workspace_mib is not None:
        setters = [getattr(torch.backends.cuda, name, None) for name in (
            "cublas_workspace_size", "cublaslt_workspace_size"
        )]
        if args.blas_workspace_mib < 1 or not all(callable(f) for f in setters):
            parser.error(
                "BLAS workspace limit requires a positive size and newer PyTorch"
            )
        for setter in setters:
            setter(args.blas_workspace_mib * 1024**2)
    tokenizer = RwkvTokenizer(args.model)
    runner = GPUModelRunner(
        args.model,
        device=args.device,
        max_num_seqs=4,
        consistency=args.consistency,
        prefix_cache_slots=0,
        tokenizer=tokenizer,
    )
    devices = getattr(runner.model.native, "devices", (runner.device,))
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "请详细解释流水线并行与张量并行的区别。"}]
    )
    results = []
    try:
        with torch.inference_mode():
            for batch in (1, 2, 4):
                micros = [size for size in (1, 2, 4) if size <= batch]
                for micro in micros if len(devices) > 1 else [None]:
                    if micro is not None:
                        runner.model.native.microbatch_size = micro
                    requests = tuple(
                        Request(
                            str(i),
                            prompt.copy(),
                            SamplingParams(temperature=0, seed=42),
                            slot=i,
                        )
                        for i in range(batch)
                    )
                    runner.add_requests(requests)
                    first = runner.execute_model(
                        SchedulerOutput(requests, (len(prompt),) * batch)
                    )
                    for request, token in zip(requests, first):
                        request.num_computed_tokens = len(prompt)
                        request.output_token_ids.append(token)
                    scheduled = SchedulerOutput(requests, (1,) * batch)
                    elapsed = []
                    for step in range(args.steps + 3):
                        start = time.perf_counter()
                        output = runner.execute_model(scheduled)
                        duration = time.perf_counter() - start
                        for request, token in zip(requests, output):
                            request.output_token_ids.append(token)
                        if step >= 3:
                            elapsed.append(duration)
                    seconds = statistics.median(elapsed)
                    result = dict(
                        batch=batch,
                        microbatch=micro,
                        median_ms=seconds * 1000,
                        tokens_per_second=batch / seconds,
                        consistency=args.consistency,
                        backend="rocm" if torch.version.hip else "cuda",
                        torch_version=torch.__version__,
                        blas_workspace_mib=args.blas_workspace_mib,
                        gpu_names=[torch.cuda.get_device_name(d) for d in devices],
                        allocated_mib=[
                            torch.cuda.memory_allocated(d) / 2**20
                            for d in devices
                        ],
                    )
                    results.append(result)
                    print(json.dumps(result), flush=True)
                    args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
