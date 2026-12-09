import os
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tasks.motor.dataset import LFPVelocityDataset
from bafl.models.bafl import Wave2Vector


def regression_r2(pred, target):
    pred = pred.reshape(-1, pred.shape[-1])
    target = target.reshape(-1, target.shape[-1])

    ss_res = ((target - pred) ** 2).sum(dim=0)
    ss_tot = (
        (target - target.mean(dim=0, keepdim=True)) ** 2
    ).sum(dim=0).clamp(min=1e-8)

    return 1.0 - ss_res / ss_tot


def regression_corr(pred, target):
    pred = pred.reshape(-1, pred.shape[-1])
    target = target.reshape(-1, target.shape[-1])

    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)

    numerator = (pred_centered * target_centered).sum(dim=0)

    denominator = torch.sqrt(
        (pred_centered ** 2).sum(dim=0)
        * (target_centered ** 2).sum(dim=0)
    ).clamp(min=1e-8)

    return numerator / denominator


def denormalize_velocity(value, norm_stats):
    y_mean = norm_stats["y_mean"].cpu()

    while y_mean.ndim > value.ndim:
        y_mean = y_mean.squeeze(0)

    y_std = norm_stats["y_std"].cpu()
    while y_std.ndim > value.ndim:
        y_std = y_std.squeeze(0)

    return value * (y_std + 1e-8) + y_mean


def build_model(checkpoint):
    saved_args = checkpoint["args"]

    model = Wave2Vector(
        n_channels=checkpoint.get(
            "n_channels",
            saved_args["n_channels"],
        ),
        hidden_dim=checkpoint.get(
            "hidden_dim",
            saved_args["hidden_dim"],
        ),
        num_blocks_per_band=saved_args["num_blocks_per_band"],
        output_dim=2,
        dropout=saved_args["dropout"],
        n_bands=checkpoint.get(
            "n_bands",
            saved_args["n_bands"],
        ),
        use_dynamic_gate=checkpoint.get(
            "use_dynamic_gate",
            saved_args.get("use_dynamic_gate", False),
        ),
        segment_output=checkpoint.get(
            "label_mean_timestep",
            saved_args.get("label_mean_timestep", False),
        ),
        uniform_fusion=checkpoint.get(
            "uniform_fusion",
            saved_args.get("uniform_fusion", False),
        ),
    )

    model.load_state_dict(checkpoint["model_state"])

    return model


def check_test_data_shape(test_dataset, checkpoint):
    x = test_dataset.x

    if x.ndim == 3:
        # raw: [N, T, C]
        representation = "raw"
        n_channels = int(x.shape[-1])
        n_bands = 1

    elif x.ndim == 4:
        # harmonic: [N, T, C, F]
        representation = "harm"
        n_channels = int(x.shape[-2])
        n_bands = int(x.shape[-1])

    else:
        raise ValueError(
            f"Unsupported test data shape: {x.shape}. "
            f"Expected [N,T,C] or [N,T,C,F]."
        )

    model_channels = checkpoint.get(
        "n_channels",
        checkpoint["args"]["n_channels"],
    )

    model_bands = checkpoint.get(
        "n_bands",
        checkpoint["args"]["n_bands"],
    )

    if n_channels != model_channels:
        raise ValueError(
            f"Channel mismatch: test data has {n_channels} channels, "
            f"but model expects {model_channels}."
        )

    if n_bands != model_bands:
        raise ValueError(
            f"Band mismatch: test data has {n_bands} bands, "
            f"but model expects {model_bands}."
        )

    return representation, n_channels, n_bands


def test_model(model, test_loader, device):
    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for x, target in test_loader:
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            prediction = model(x)

            if prediction.shape != target.shape:
                raise RuntimeError(
                    "Prediction and target shapes do not match: "
                    f"prediction={prediction.shape}, "
                    f"target={target.shape}"
                )

            all_predictions.append(prediction.cpu())
            all_targets.append(target.cpu())

    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)

    return predictions, targets


def main():
    parser = argparse.ArgumentParser(
        description="Test a trained Flint Wave2Vector model"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained checkpoint",
    )

    parser.add_argument(
        "--test_dir",
        type=str,
        required=True,
        help="Directory containing test .pt files",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )


    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint does not exist: {args.checkpoint}"
        )

    if not os.path.isdir(args.test_dir):
        raise NotADirectoryError(
            f"Test directory does not exist: {args.test_dir}"
        )

    device = torch.device(args.device)

    print("=" * 70)
    print(" Flint Wave2Vector Test")
    print("=" * 70)
    print(f"Device     : {device}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Test dir   : {args.test_dir}")

    # ---------------------------------------------------------
    # Load checkpoint
    # ---------------------------------------------------------
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    saved_args = checkpoint["args"]

    label_mean_timestep = checkpoint.get(
        "label_mean_timestep",
        saved_args.get("label_mean_timestep", False),
    )

    print("\nCheckpoint information:")
    print(f"  Epoch              : {checkpoint.get('epoch')}")
    print(f"  Seed               : {checkpoint.get('seed', saved_args.get('seed'))}")
    print(f"  Train directory    : {checkpoint.get('train_dir')}")
    print(f"  Validation loss    : {checkpoint.get('val_loss')}")
    print(f"  Validation R2      : {checkpoint.get('val_acc')}")
    print(f"  Mean timestep label: {label_mean_timestep}")

    # ---------------------------------------------------------
    # Load test data
    # ---------------------------------------------------------
    test_dataset = LFPVelocityDataset(
        data_dir=args.test_dir,
        label_mean_timestep=label_mean_timestep,
    )

    representation, n_channels, n_bands = check_test_data_shape(
        test_dataset,
        checkpoint,
    )

    # print("\nTest data information:")
    # print(f"  Representation : {representation}")
    # print(f"  Samples        : {len(test_dataset)}")
    # print(f"  Channels       : {n_channels}")
    # print(f"  Bands          : {n_bands}")
    # print(f"  LFP shape      : {test_dataset.x.shape}")
    # print(f"  Target shape   : {test_dataset.y.shape}")

    # ---------------------------------------------------------
    # Apply training normalization
    # ---------------------------------------------------------
    norm_stats = checkpoint.get("norm_stats")

    if norm_stats is not None:
        test_dataset.apply_normalization(
            norm_stats,
            normalize_x=True,
            normalize_y=True,
        )

        print("\nApplied normalization statistics from checkpoint.")
    else:
        print(
            "\nWarning: checkpoint does not contain norm_stats. "
            "The test data will not be normalized."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # ---------------------------------------------------------
    # Build and load model
    # ---------------------------------------------------------
    model = build_model(checkpoint)
    model = model.to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {total_parameters:,}")

    # ---------------------------------------------------------
    # Test
    # ---------------------------------------------------------
    predictions_normalized, targets_normalized = test_model(
        model,
        test_loader,
        device,
    )

    normalized_mse = F.mse_loss(
        predictions_normalized,
        targets_normalized,
    ).item()

    r2_per_dim = regression_r2(
        predictions_normalized,
        targets_normalized,
    )

    corr_per_dim = regression_corr(
        predictions_normalized,
        targets_normalized,
    )

    if norm_stats is not None:
        predictions_original = denormalize_velocity(
            predictions_normalized,
            norm_stats,
        )

        targets_original = denormalize_velocity(
            targets_normalized,
            norm_stats,
        )
    else:
        predictions_original = predictions_normalized
        targets_original = targets_normalized

    original_mse = F.mse_loss(
        predictions_original,
        targets_original,
    ).item()

    original_rmse = torch.sqrt(
        F.mse_loss(
            predictions_original,
            targets_original,
        )
    ).item()

    print("\n" + "=" * 70)
    print(" Test Results")
    print("=" * 70)
    print(f"Prediction shape : {predictions_original.shape}")
    print(f"Target shape     : {targets_original.shape}")
    print(f"Normalized MSE   : {normalized_mse:.6f}")
    print(f"Original MSE     : {original_mse:.6f}")
    print(f"Original RMSE    : {original_rmse:.6f}")
    print(f"Mean R2          : {r2_per_dim.mean().item():.6f}")
    print(
        f"R2 x/y           : "
        f"{r2_per_dim[0].item():.6f} / "
        f"{r2_per_dim[1].item():.6f}"
    )
    print(
        f"Corr x/y         : "
        f"{corr_per_dim[0].item():.6f} / "
        f"{corr_per_dim[1].item():.6f}"
    )

if __name__ == "__main__":
    main()
