"""Small backend adapters shared by deployment benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_gpu_model(model_path: Path, device_index: int = 0) -> tuple[torch.nn.Module, torch.device]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device(f"cuda:{device_index}")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()
    return model, device


def load_lynxi_engine(compiled_model_path: Path, device_index: int = 0) -> Any:
    try:
        import lyngor as lyn
    except ImportError as exc:
        raise RuntimeError("Install the vendor Lyngor runtime before using the Lynxi backend.") from exc
    return lyn.load(path=str(compiled_model_path), device=device_index)


def first_output(output: Any) -> np.ndarray:
    if isinstance(output, dict):
        output = next(iter(output.values()))
    elif isinstance(output, (list, tuple)):
        output = output[0]
    return np.asarray(output)


def run_lynxi(engine: Any, x: np.ndarray, input_name: str = "x") -> np.ndarray:
    engine.run(**{input_name: np.asarray(x, dtype=np.float32)})
    return first_output(engine.get_output())
