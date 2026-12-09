"""Convert a training checkpoint into a self-contained deployment model."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from deployment.model import Wave2Vector


TASK_DEFAULT_DROPOUT = {"motor": 0.4, "emotion": 0.4, "visual": 0.2, "recognition": 0.6}


def _arguments(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args", {})
    if isinstance(args, Mapping):
        return dict(args)
    return vars(args) if hasattr(args, "__dict__") else {}


def _first_tensor(state: Mapping[str, torch.Tensor], *names: str) -> torch.Tensor | None:
    for name in names:
        value = state.get(name)
        if torch.is_tensor(value):
            return value
    return None


def _infer_architecture(
    checkpoint: Mapping[str, Any], task: str, dropout_override: float | None
) -> dict[str, Any]:
    state = checkpoint["model_state"]
    args = _arguments(checkpoint)
    encoder_weight = _first_tensor(state, "encoder.0.weight")
    channel_weight = _first_tensor(state, "channel_pool.0.weight")
    output_weight = _first_tensor(state, "output_layer.weight")
    if encoder_weight is None or channel_weight is None or output_weight is None:
        raise KeyError("Checkpoint does not contain the expected BAFL model weights.")

    adapter_indices = {
        int(match.group(1))
        for key in state
        if (match := re.match(r"band_adapters\.(\d+)\.", key))
    }
    block_indices = {
        int(match.group(1))
        for key in state
        if (match := re.match(r"encoder\.(\d+)\.conv1\.weight$", key))
    }
    n_bands = int(checkpoint.get("n_bands", args.get("n_bands", len(adapter_indices))))
    if not n_bands:
        band_logits = _first_tensor(state, "band_logits")
        n_bands = int(band_logits.numel()) if band_logits is not None else 1

    dynamic = bool(args.get("use_dynamic_gate", any(key.startswith("gate_head.") for key in state)))
    uniform = bool(args.get("uniform_fusion", not dynamic and "band_logits" not in state))
    return {
        "n_channels": int(checkpoint.get("n_channels", channel_weight.shape[-1])),
        "hidden_dim": int(encoder_weight.shape[0]),
        "num_blocks_per_band": len(block_indices),
        "output_dim": int(output_weight.shape[0]),
        "dropout": float(
            dropout_override
            if dropout_override is not None
            else args.get("dropout", TASK_DEFAULT_DROPOUT[task])
        ),
        "n_bands": n_bands,
        "use_dynamic_gate": dynamic,
        "uniform_fusion": uniform,
        "segment_output": output_weight.ndim == 2,
    }


def _cpu_value(value: Any) -> Any:
    return value.detach().cpu() if torch.is_tensor(value) else value


def _attach_metadata(model: Wave2Vector, checkpoint: Mapping[str, Any], task: str) -> None:
    args = _arguments(checkpoint)
    model.deployment_metadata = {"task": task, "format_version": 1}

    if task == "motor":
        if "norm_stats" not in checkpoint:
            raise KeyError("Motor checkpoint is missing 'norm_stats'.")
        model.norm_stats = {key: _cpu_value(value) for key, value in checkpoint["norm_stats"].items()}
    elif task == "emotion":
        for key in ("x_mean", "x_std"):
            if key not in checkpoint:
                raise KeyError(f"Emotion checkpoint is missing '{key}'.")
            setattr(model, key, _cpu_value(checkpoint[key]))
        for key in (
            "task",
            "stage",
            "pool_size",
            "representation",
            "baseline_correction",
            "match_raw_bands",
            "raw_n_bands",
        ):
            if key in args:
                setattr(model, key, args[key])
    elif task == "visual":
        for key in ("x_mean", "x_std", "label_to_id", "class_names"):
            if key not in checkpoint:
                raise KeyError(f"Visual checkpoint is missing '{key}'.")
            setattr(model, key, _cpu_value(checkpoint[key]))
        model.pool_size = args.get("pool_size", 1)
        model.representation = args.get("representation", "raw")
    elif task == "recognition":
        for key in ("stats", "class_names", "fs", "segment_samples", "stride_samples"):
            if key not in checkpoint:
                raise KeyError(f"Recognition checkpoint is missing '{key}'.")
            value = checkpoint[key]
            if key == "stats":
                value = {name: _cpu_value(item) for name, item in value.items()}
            setattr(model, key, _cpu_value(value))
        model.vote_method = args.get("vote_method", "mean_prob")
        model.representation = args.get("representation", "harmonic")


def convert_checkpoint(
    checkpoint_path: Path, output_path: Path, task: str, dropout: float | None = None
) -> Wave2Vector:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model_state" not in checkpoint:
        raise TypeError("Expected a checkpoint dictionary containing 'model_state'.")

    architecture = _infer_architecture(checkpoint, task, dropout)
    model = Wave2Vector(**architecture)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    _attach_metadata(model, checkpoint, task)
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, output_path)
    print(f"Task: {task}")
    print(f"Architecture: {architecture}")
    print(f"Saved deployment model to {output_path}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASK_DEFAULT_DROPOUT), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Only needed when a legacy checkpoint does not store the dropout setting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_checkpoint(args.checkpoint, args.output, args.task, args.dropout)


if __name__ == "__main__":
    main()
