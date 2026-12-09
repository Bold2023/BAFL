"""Report BAFL shared- and independent-encoder parameter counts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bafl.models.bafl import Wave2Vector


TASKS = {
    "motor": {"n_channels": 96, "hidden_dim": 16, "dropout": 0.4, "output_dim": 2},
    "emotion": {"n_channels": 128, "hidden_dim": 32, "dropout": 0.4, "output_dim": 2},
    "visual": {"n_channels": 90, "hidden_dim": 64, "dropout": 0.2, "output_dim": 8},
    "recognition": {"n_channels": 80, "hidden_dim": 16, "dropout": 0.6, "output_dim": 2},
}


def parameter_count(task: dict[str, float | int], shared_encoder: bool) -> int:
    model = Wave2Vector(
        **task,
        n_bands=6,
        num_blocks_per_band=1,
        use_dynamic_gate=False,
        uniform_fusion=False,
        segment_output=True,
        use_shared_encoder=shared_encoder,
    )
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    print(f"{'task':<14}{'shared':>14}{'independent':>16}")
    for name, settings in TASKS.items():
        shared = parameter_count(settings, shared_encoder=True)
        independent = parameter_count(settings, shared_encoder=False)
        print(f"{name:<14}{shared:>14,}{independent:>16,}")


if __name__ == "__main__":
    main()
