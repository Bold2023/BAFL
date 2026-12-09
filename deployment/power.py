"""Measure idle-subtracted power during sustained GPU or Lynxi inference."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from deployment.benchmark import _gpu_runner, _lynxi_runner


PowerReader = Callable[[], float | None]


def gpu_power_reader(device_index: int) -> tuple[PowerReader, Callable[[], None]]:
    try:
        import pynvml
    except ImportError as exc:
        raise RuntimeError("Install nvidia-ml-py to measure NVIDIA GPU power.") from exc

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def read() -> float:
        return pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0

    return read, pynvml.nvmlShutdown


def lynxi_power_reader() -> tuple[PowerReader, Callable[[], None]]:
    pattern = re.compile(r"Power\(Usage/Cap\):\s*([0-9.]+)")

    def read() -> float | None:
        result = subprocess.run(
            ["lynxi-smi"], capture_output=True, text=True, check=False, timeout=5
        )
        match = pattern.search(result.stdout)
        return float(match.group(1)) if match else None

    return read, lambda: None


def sample_for(reader: PowerReader, duration: float, interval: float) -> list[float]:
    values: list[float] = []
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        value = reader()
        if value is not None:
            values.append(value)
        time.sleep(interval)
    if not values:
        raise RuntimeError("The power monitor returned no readings.")
    return values


def record_power(
    reader: PowerReader,
    stop: threading.Event,
    interval: float,
    idle_watts: float,
    rows: list[tuple[str, float, float, float, float]],
) -> None:
    start = time.perf_counter()
    while not stop.is_set():
        value = reader()
        if value is not None:
            elapsed = time.perf_counter() - start
            rows.append(
                (
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    elapsed,
                    value,
                    idle_watts,
                    max(value - idle_watts, 0.0),
                )
            )
        time.sleep(interval)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gpu", "lynxi"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="NPZ file containing normalized array 'x'.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--input-name", default="x")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--idle-duration", type=float, default=10.0)
    parser.add_argument("--interval", type=float, default=None)
    parser.add_argument("--warmup", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        if "x" not in data:
            raise KeyError("Input NPZ must contain an array named 'x'.")
        x = np.asarray(data["x"], dtype=np.float32)
    if x.ndim != 4 or not len(x):
        raise ValueError(f"Expected non-empty x with shape [N, F, T, C], received {x.shape}.")

    if args.backend == "gpu":
        runner = _gpu_runner(args.model, args.device)
        reader, close_reader = gpu_power_reader(args.device)
        interval = args.interval or 0.005
    else:
        runner = _lynxi_runner(args.model, args.device, args.input_name)
        reader, close_reader = lynxi_power_reader()
        interval = args.interval or 0.2

    try:
        idle_values = sample_for(reader, args.idle_duration, interval)
        idle_watts = float(np.mean(idle_values))
        for index in range(args.warmup):
            runner(x[index % len(x) : index % len(x) + 1])

        rows: list[tuple[str, float, float, float, float]] = []
        stop = threading.Event()
        monitor = threading.Thread(
            target=record_power,
            args=(reader, stop, interval, idle_watts, rows),
            daemon=True,
        )
        monitor.start()
        start = time.perf_counter()
        inferences = 0
        while time.perf_counter() - start < args.duration:
            index = inferences % len(x)
            runner(x[index : index + 1])
            inferences += 1
        elapsed = time.perf_counter() - start
        stop.set()
        monitor.join()
    finally:
        close_reader()

    if not rows:
        raise RuntimeError("The power monitor returned no active-inference readings.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "power.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp_utc", "elapsed_s", "total_power_w", "idle_power_w", "dynamic_power_w"])
        writer.writerows(rows)

    total = np.asarray([row[2] for row in rows], dtype=np.float64)
    dynamic = np.asarray([row[4] for row in rows], dtype=np.float64)
    report = {
        "backend": args.backend,
        "elapsed_s": elapsed,
        "inferences": inferences,
        "throughput_per_s": inferences / elapsed,
        "idle_power_w": idle_watts,
        "mean_total_power_w": float(total.mean()),
        "mean_dynamic_power_w": float(dynamic.mean()),
        "energy_per_inference_j": float(dynamic.mean() * elapsed / inferences),
    }
    (args.output_dir / "power_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
