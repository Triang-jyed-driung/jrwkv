"""Compare original/current headers on unmodified real files, including binary data."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("files", nargs="+", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="jrwkv-tokenizer-") as temp:
    temp = Path(temp)
    snapshots, manifest = [], []
    for i, path in enumerate(args.files):
        data = path.read_bytes()
        snapshot = temp / f"input-{i}"
        snapshot.write_bytes(data)
        snapshots.append(snapshot)
        manifest.append(
            dict(
                path=str(path.resolve()),
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    for name, flags in [
        ("original", [f'-DTOKENIZER_HEADER="{args.baseline.resolve()}"']),
        ("compact", []),
    ]:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                str(root / "tools/benchmark_tokenizer.cpp"),
                *flags,
                "-o",
                str(temp / name),
            ],
            check=True,
        )
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    runs = {name: [] for name in ("original", "compact")}
    for order in [
        ("original", "compact"),
        ("compact", "original"),
        ("original", "compact"),
    ]:
        for name in order:
            result = subprocess.check_output(
                [
                    str(temp / name),
                    str(temp / (name + ".tokens")),
                    *map(str, snapshots),
                ],
                text=True,
            )
            runs[name].append(json.loads(result))
    assert (temp / "original.tokens").read_bytes() == (
        temp / "compact.tokens"
    ).read_bytes()
    results = {}
    for name, samples in runs.items():
        result = samples[0]
        for i, case in enumerate(result["cases"]):
            for key in ("encode_us", "encode_MBps", "decode_MBps"):
                case[key] = statistics.median(
                    sample["cases"][i][key] for sample in samples
                )
        results[name] = result
    report = dict(
        cpu=cpu,
        machine=platform.platform(),
        files=manifest,
        token_sequences_equal=True,
        results=results,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
