"""Compile a self-contained BAFL model with the Lyngor toolchain."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch


DEFAULT_INPUT_SHAPES = {
    "motor": (1, 6, 50, 96),
    "emotion": (1, 6, 100, 128),
    "visual": (1, 6, 39, 90),
    "recognition": (1, 6, 1000, 80),
}


def compile_model(
    model_path: Path,
    output_dir: Path,
    input_shape: tuple[int, int, int, int],
    target: str = "apu",
) -> Path:
    try:
        import lyngor as lyn
    except ImportError as exc:
        raise RuntimeError("Install the vendor Lyngor SDK before compiling for Lynxi hardware.") from exc

    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.eval()
    if input_shape[1] != int(model.n_bands) or input_shape[3] != int(model.n_channels):
        raise ValueError(
            f"Input shape {input_shape} is incompatible with model bands/channels "
            f"({model.n_bands}, {model.n_channels})."
        )

    input_name = next(iter(inspect.signature(model.forward).parameters))
    output_dir.mkdir(parents=True, exist_ok=True)
    lyn_model = lyn.DLModel()
    lyn_model.load(model, model_type="Pytorch", inputs_dict={input_name: input_shape})
    builder = lyn.Builder(target=target, is_map=True)
    output = builder.build(
        lyn_model.graph,
        lyn_model.params,
        out_path=str(output_dir),
        build_mode="auto",
        apu_only=True,
        save_graph=False,
    )
    print(f"Input: {input_name} {input_shape}")
    print(f"Compiled model: {output}")
    return Path(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(DEFAULT_INPUT_SHAPES), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-shape", type=int, nargs=4, metavar=("N", "F", "T", "C"))
    parser.add_argument("--target", default="apu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shape = tuple(args.input_shape or DEFAULT_INPUT_SHAPES[args.task])
    compile_model(args.model, args.output_dir, shape, args.target)


if __name__ == "__main__":
    main()
