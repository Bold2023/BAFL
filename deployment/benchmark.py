"""Benchmark per-inference latency from a preprocessed NPZ input array."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from deployment.inference import load_gpu_model, load_lynxi_engine, run_lynxi


def summarize(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        raise ValueError("No latency samples were collected.")
    return {
        "count": int(len(array)),
        "median_ms": float(np.median(array)),
        "q1_ms": float(np.percentile(array, 25)),
        "q3_ms": float(np.percentile(array, 75)),
        "p05_ms": float(np.percentile(array, 5)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(array.mean()),
        "std_ms": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def _gpu_runner(model_path: Path, device_index: int) -> Callable[[np.ndarray], None]:
    model, device = load_gpu_model(model_path, device_index)

    def run(x: np.ndarray) -> None:
        tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        with torch.inference_mode():
            model(tensor)
        torch.cuda.synchronize(device)

    return run


def _lynxi_runner(model_path: Path, device_index: int, input_name: str) -> Callable[[np.ndarray], None]:
    engine = load_lynxi_engine(model_path, device_index)

    def run(x: np.ndarray) -> None:
        run_lynxi(engine, x, input_name)

    return run


def benchmark(
    run: Callable[[np.ndarray], None],
    x: np.ndarray,
    warmup: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup):
        run(x[index % len(x) : index % len(x) + 1])

    latencies: list[float] = []
    for _ in range(repeats):
        for index in range(len(x)):
            start = time.perf_counter()
            run(x[index : index + 1])
            latencies.append((time.perf_counter() - start) * 1000.0)
    return latencies


def save_results(latencies: list[float], output_dir: Path, metadata: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "latency_ms.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["latency_ms"])
        writer.writerows([value] for value in latencies)
    report = {**metadata, **summarize(latencies)}
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gpu", "lynxi"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="NPZ file containing normalized array 'x'.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--input-name", default="x")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        if "x" not in data:
            raise KeyError("Input NPZ must contain an array named 'x'.")
        x = np.asarray(data["x"], dtype=np.float32)
    if x.ndim != 4 or not len(x):
        raise ValueError(f"Expected non-empty x with shape [N, F, T, C], received {x.shape}.")

    runner = (
        _gpu_runner(args.model, args.device)
        if args.backend == "gpu"
        else _lynxi_runner(args.model, args.device, args.input_name)
    )
    latencies = benchmark(runner, x, args.warmup, args.repeats)
    save_results(
        latencies,
        args.output_dir,
        {
            "backend": args.backend,
            "model": args.model.name,
            "input_shape": list(x.shape),
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
    )


if __name__ == "__main__":
    main()
