import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
import random
import numpy as np

from tasks.motor.dataset import LFPVelocityDataset
from bafl.models.bafl import Wave2Vector


def list_pt_files(data_dir):
    pt_files = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.endswith(".pt"):
                pt_files.append(os.path.join(root, f))
    return sorted(pt_files)


def split_trial_files(data_dir, val_split=0.2, seed=42):
    pt_files = list_pt_files(data_dir)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pt_files), generator=generator).tolist()

    val_num = int(len(pt_files) * val_split)
    val_indices = perm[:val_num]
    train_indices = perm[val_num:]

    train_files = [pt_files[i] for i in train_indices]
    val_files = [pt_files[i] for i in val_indices]

    return train_files, val_files


def build_model_from_args(args):
    model = Wave2Vector(
        n_channels=args.n_channels,
        hidden_dim=args.hidden_dim,
        num_blocks_per_band=args.num_blocks_per_band,
        output_dim=2,
        dropout=args.dropout,
        n_bands=args.n_bands,
        use_dynamic_gate=args.use_dynamic_gate,
        segment_output=args.label_mean_timestep,
        uniform_fusion=args.uniform_fusion,
        band_kernel_size=args.band_kernel_size,
        use_shared_encoder=not args.no_shared_encoder,
    )
    return model


def regression_r2(pred, y, return_per_dim=False):
    pred_flat = pred.reshape(-1, pred.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])

    ss_res = ((y_flat - pred_flat) ** 2).sum(dim=0)
    ss_tot = ((y_flat - y_flat.mean(dim=0, keepdim=True)) ** 2).sum(dim=0).clamp(min=1e-8)

    r2 = 1 - ss_res / ss_tot
    if return_per_dim:
        return r2.detach().cpu()
    return r2.mean().item()


def regression_corr(pred, y):
    pred_flat = pred.reshape(-1, pred.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])

    pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
    y_centered = y_flat - y_flat.mean(dim=0, keepdim=True)
    numerator = (pred_centered * y_centered).sum(dim=0)
    denominator = torch.sqrt(
        (pred_centered ** 2).sum(dim=0) * (y_centered ** 2).sum(dim=0)
    ).clamp(min=1e-8)
    return (numerator / denominator).detach().cpu()


# def prepare_predictions_and_targets(pred, y):

#     if len(y.shape) == 2:  # [B, 2]
#         # pred = pred[:, -1, :]  # [B, 2]
#         pred = pred.mean(dim=1)  # [B, 2]
#     return pred, y

def prepare_predictions_and_targets(pred, y):

    if y.ndim == 2:
        if pred.ndim == 3:
            pred = pred.mean(dim=1)
        elif pred.ndim == 2:
            pass
        else:
            raise ValueError(f"Unsupported pred shape {pred.shape} for y shape {y.shape}")
    return pred, y


def train_one_epoch(model, loader, optimizer, criterion, device, args):
    """
    Single training epoch.
    """
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    pbar = tqdm(loader, desc='Training')
    
    for x, y in pbar:
        x = x.to(device)  # [B, T, C]
        y = y.to(device)  # [B, T, 2] or [B, 2]
        
        # Forward pass
        pred = model(x)  # [B, T, 2]
        
        pred, y = prepare_predictions_and_targets(pred, y)
        
        # Compute loss
        loss = criterion(pred, y)
        acc = regression_r2(pred, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_acc += acc
        pbar.set_postfix({'loss': loss.item(), 'acc': f'{acc:.4f}'})
    
    return total_loss / len(loader), total_acc / len(loader)


def evaluate(model, loader, criterion, device):
    """
    Validation loop.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            
            pred = model(x)  # [B, T, 2]
            pred, y = prepare_predictions_and_targets(pred, y)
            
            loss = criterion(pred, y)

            total_loss += loss.item()
            all_preds.append(pred.detach().cpu())
            all_targets.append(y.detach().cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    r2_per_dim = regression_r2(all_preds, all_targets, return_per_dim=True)
    corr_per_dim = regression_corr(all_preds, all_targets)

    return {
        "loss": total_loss / len(loader),
        "r2": r2_per_dim.mean().item(),
        "r2_per_dim": r2_per_dim,
        "corr_per_dim": corr_per_dim,
    }
  

def main():
    parser = argparse.ArgumentParser(description='Wave2Vector Training')
    
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    # Data arguments
    parser.add_argument('--train_dir', type=str, required=True)
    parser.add_argument('--val_dir', type=str, default=None)
    parser.add_argument('--test_dir', type=str, default=None)
    parser.add_argument('--val_split', type=float, default=0.2)

    parser.add_argument('--delta', type=float, default=2.0, help='Sampling interval (ms)')
    parser.add_argument('--label_mean_timestep', action='store_true', default=False, help='If True, predict only last timestep [B,2]; else [B,T,2]')
    
    # Model arguments
    parser.add_argument('--n_channels', type=int, default=96, help='Number of LFP channels')
    parser.add_argument('--hidden_dim', type=int, default=16, help='Hidden dimension for band encoders')
    parser.add_argument('--num_blocks_per_band', type=int, default=1, help='Number of ResNet blocks per band')
    parser.add_argument('--dropout', type=float, default=0.4, help='Dropout probability used in model blocks')
    parser.add_argument('--n_bands', type=int, default=1)
    parser.add_argument('--use_dynamic_gate', action='store_true', default=False, help='Whether to use dynamic gating in model blocks')
    parser.add_argument('--uniform_fusion', action="store_true", default=False, help="Use fixed uniform band weights (1/F) instead of adaptive fusion")

    parser.add_argument(
        "--band_kernel_size",
        type=int,
        default=None,
        help="If provided, use this kernel size for every band-specific adapter.",
    )

    parser.add_argument(
        "--no_shared_encoder",
        action="store_true",
        help="Remove the shared encoder and use private per-band input projections.",
    )
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device (cuda or cpu)')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints_flint', help='Directory to save checkpoints')
    
    parser.add_argument('--train_zscore', action='store_true', default=True, help='Apply z-score normalization to train and val data based on train stats')

    args = parser.parse_args()

    if args.use_dynamic_gate and args.uniform_fusion:
        parser.error(
            "--use_dynamic_gate and --uniform_fusion cannot be used together"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    print("=" * 70)
    print(" Wave2Vector Training")
    print("=" * 70)
    print(f"\nArgs: {args}\n")
    
    device = torch.device(args.device)
    
    # ---- Load Data ----
    print(f"Loading training data from {args.train_dir}...")

    if args.val_dir is None:
        train_files, val_files = split_trial_files(
            args.train_dir,
            val_split=args.val_split,
            seed=args.seed
        )

        print(f"Validation data is split by trial files with ratio={args.val_split}")
        print(f"Train trials: {len(train_files)}, Val trials: {len(val_files)}")

        train_data = LFPVelocityDataset(
            pt_files=train_files,
            label_mean_timestep=args.label_mean_timestep
        )

        val_data = LFPVelocityDataset(
            pt_files=val_files,
            label_mean_timestep=args.label_mean_timestep
        )

    else:
        train_data = LFPVelocityDataset(
            args.train_dir,
            label_mean_timestep=args.label_mean_timestep
        )

        print(f"Loading validation data from {args.val_dir}...")
        val_data = LFPVelocityDataset(
            args.val_dir,
            label_mean_timestep=args.label_mean_timestep
        )

    if args.train_zscore:
        norm_stats = train_data.compute_normalization_stats(normalize_x=True, normalize_y=True)
        train_data.apply_normalization(norm_stats, normalize_x=True, normalize_y=True)
        val_data.apply_normalization(norm_stats, normalize_x=True, normalize_y=True)
        print("Applied z-score normalization to train and val data based on train stats.")
    else:
        norm_stats = None
        print("No normalization applied to train and val data.")
    

    if train_data.x.ndim == 3:
        args.n_channels = int(train_data.x.shape[-1])
        args.n_bands = 1
    else:
        args.n_channels = int(train_data.x.shape[-2])
        args.n_bands = int(train_data.x.shape[-1])


    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")

    
    # ---- Build Model ----
    print("Building model...")
    model = build_model_from_args(args)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,.0f}\n")
    
    # ---- Loss & Optimizer ----
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- Checkpoint Path ----
    train_dir_name = os.path.basename(
        os.path.normpath(args.train_dir)
    )

    if args.use_dynamic_gate:
        fusion_name = "dynamic"
    elif args.uniform_fusion:
        fusion_name = "uniform"
    else:
        fusion_name = "static"

    ckpt_name = (
        f"best_model_"
        f"{train_dir_name}_"
        f"fusion_{fusion_name}_"
        f"seed{args.seed}.pt"
    )

    ckpt_path = os.path.join(
        args.checkpoint_dir,
        ckpt_name,
    )

    print(f"Checkpoint path: {ckpt_path}")
    
    # ---- Training Loop ----
    print("Starting training...\n")
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["r2"]
        val_r2_xy = val_metrics["r2_per_dim"]
        val_corr_xy = val_metrics["corr_per_dim"]
        
        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_loss:.6f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.6f} | Val R2: {val_acc:.4f} | "
            f"Val R2(x/y): {val_r2_xy[0]:.4f}/{val_r2_xy[1]:.4f} | "
            f"Val Corr(x/y): {val_corr_xy[0]:.4f}/{val_corr_xy[1]:.4f}"
        )
        
        # Checkpoint best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0

            # train_dir_name = os.path.basename(os.path.normpath(args.train_dir))
            # ckpt_name = f"best_model_{train_dir_name}_seed{args.seed}.pt"
            # ckpt_path = os.path.join(args.checkpoint_dir, ckpt_name)
            # print(f"Checkpoint path: {ckpt_path}")

            torch.save({
                'epoch': epoch + 1,

                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),

                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_r2_per_dim': val_r2_xy,
                'val_corr_per_dim': val_corr_xy,

                'seed': args.seed,
                'train_dir': args.train_dir,
                'val_dir': args.val_dir,
                'test_dir': args.test_dir,

                'n_channels': args.n_channels,
                'n_bands': args.n_bands,
                'hidden_dim': args.hidden_dim,
                'use_dynamic_gate': args.use_dynamic_gate,
                'uniform_fusion': args.uniform_fusion,
                'label_mean_timestep': args.label_mean_timestep,

                'norm_stats': norm_stats,

                'args': vars(args),
            }, ckpt_path)

            print(f"Saved checkpoint to {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping after {epoch+1} epochs (patience={patience})")
                break
    
    if args.test_dir is not None:
        print(f"\nLoading test data from {args.test_dir}...")
        test_dataset = LFPVelocityDataset(args.test_dir, label_mean_timestep=args.label_mean_timestep)

        if norm_stats is not None:
            test_dataset.apply_normalization(norm_stats, normalize_x=True, normalize_y=True)

        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state'])

        test_metrics = evaluate(
            model, test_loader, criterion, device,
        )

        print(f"Test samples: {len(test_dataset)}")
        print(
            f"Test Loss: {test_metrics['loss']:.6f} | Test R2: {test_metrics['r2']:.4f} | "
            f"Test R2(x/y): {test_metrics['r2_per_dim'][0]:.4f}/{test_metrics['r2_per_dim'][1]:.4f} | "
            f"Test Corr(x/y): {test_metrics['corr_per_dim'][0]:.4f}/{test_metrics['corr_per_dim'][1]:.4f}"
        )

    print("\n" + "=" * 70)
    print(f"Training completed! Best val loss: {best_val_loss:.6f} | Best val acc: {best_val_acc:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()

# e2
