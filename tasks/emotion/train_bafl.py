import argparse
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from tasks.emotion.dataset import MovieClassificationDataset
from bafl.models.bafl import Wave2Vector


def accuracy(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

def confusion_matrix(pred, target, num_classes=6):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for t, p in zip(target.view(-1), pred.view(-1)):
        cm[t.long(), p.long()] += 1

    return cm

def print_confusion_matrix(cm, class_names=None, title="Confusion Matrix"):
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    print(f"\n{title}")
    print("rows=true, cols=pred")

    header = "true\\pred".ljust(12) + "".join(name.rjust(8) for name in class_names)
    print(header)

    for i, name in enumerate(class_names):
        row = name.ljust(12) + "".join(str(int(v)).rjust(8) for v in cm[i])
        print(row)

    row_sum = cm.sum(dim=1).clamp(min=1)
    per_class_acc = cm.diag().float() / row_sum.float()

    print("per-class acc:")
    for name, acc in zip(class_names, per_class_acc):
        print(f"  class {name}: {acc.item():.4f}")

def count_correct(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).sum().item(), y.numel()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in tqdm(loader, desc="Training"):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        batch_size = y.numel()
        correct, n = count_correct(logits.detach(), y)

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_samples += n

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_pred = []
    all_y = []

    for x, y in tqdm(loader, desc="Evaluating"):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        batch_size = y.numel()
        correct, n = count_correct(logits, y)

        total_loss += loss.item() * batch_size
        total_correct += correct
        total_samples += n

        all_pred.append(logits.argmax(dim=1).cpu())
        all_y.append(y.cpu())

    all_pred = torch.cat(all_pred)
    all_y = torch.cat(all_y)

    cm = confusion_matrix(all_pred, all_y, num_classes=num_classes)

    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "pred": all_pred,
        "target": all_y,
        "confusion_matrix": cm,
    }


def files_for_days(root, representation, days):
    root = Path(root) / representation
    pt_files = []

    for day in days:
        day_dir = root / day
        files = sorted(day_dir.glob("*.pt"))

        if not files:
            raise FileNotFoundError(f"No .pt files found in {day_dir}")

        pt_files.extend(files)

    return pt_files

def transform_dataset_x(dataset, baseline_correction=False):
    xs = []

    for i in range(len(dataset.x)):
        trial = dataset.x[i]

        x = dataset._select_stage(trial)
        x = dataset._temporal_pool(x)

        if baseline_correction:
            waiting = trial[0:2500]
            waiting = dataset._temporal_pool(waiting)

            # waiting: [T_wait, C] or [T_wait, C, F]
            # x:       [T_stage, C] or [T_stage, C, F]
            # Use trial-wise waiting mean as baseline.
            baseline = waiting.mean(dim=0, keepdim=True)
            x = x - baseline

        xs.append(x)

    return torch.stack(xs, dim=0)

# def transform_dataset_x(dataset):
#     xs = []

#     for i in range(len(dataset.x)):
#         x = dataset.x[i]
#         x = dataset._select_stage(x)
#         x = dataset._temporal_pool(x)
#         xs.append(x)

#     return torch.stack(xs, dim=0)

def expand_raw_to_bands(x, n_bands):
    if x.ndim != 3:
        return x

    # [N, T, C] -> [N, T, C, F]
    return x.unsqueeze(-1).repeat(1, 1, 1, n_bands)


def main():
    parser = argparse.ArgumentParser()

    # Kin2 & Chibi
    parser.add_argument("--match_raw_bands", action="store_true")
    parser.add_argument("--raw_n_bands", type=int, default=6)

    parser.add_argument("--data_dir", type=str, default="./movie_pt")
    parser.add_argument("--representation", type=str, choices=["raw", "harmonic"], default="raw")
    parser.add_argument("--train_days", nargs="+", default=["20110704", "20110705"])
    parser.add_argument("--test_day", type=str, default="20110706")
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--task", type=str, default="movie6", choices=["movie6", "context3", "emotion2"])
    parser.add_argument("--stage", type=str, default="emotion", choices=["waiting", "context", "emotion", "context_emotion", "full"])
    parser.add_argument("--pool_size", type=int, default=30)
    parser.add_argument("--split_mode", type=str, default="cross_day",choices=["cross_day", "within_day"])
    parser.add_argument("--baseline_correction", action="store_true")


    parser.add_argument("--use_dynamic_gate",action="store_true")
    parser.add_argument("--uniform_fusion",action="store_true")
    parser.add_argument("--band_kernel_size",type=int,default=None)
    parser.add_argument("--no_shared_encoder",action="store_true")


    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--num_blocks_per_band", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints_movie")
    args = parser.parse_args()

    if args.use_dynamic_gate and args.uniform_fusion:
        parser.error(
            "--use_dynamic_gate and --uniform_fusion cannot be used together"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)


    if args.task == "movie6":
        label_key = "label"
        output_dim = 6
    elif args.task == "context3":
        label_key = "context_label"
        output_dim = 3
    elif args.task == "emotion2":
        label_key = "emotion_label"
        output_dim = 2
    else:
        raise ValueError(f"Unknown task: {args.task}")


    if args.split_mode == "within_day":
        day = args.train_days[0]
        all_files = files_for_days(args.data_dir, args.representation, [day])

        full_data = MovieClassificationDataset(
            all_files,
            stage=args.stage,
            pool_size=args.pool_size,
            label_key=label_key,
            baseline_correction=args.baseline_correction
        )

        g = torch.Generator().manual_seed(args.seed)

        train_indices = []
        val_indices = []
        test_indices = []

        for cls in torch.unique(full_data.y):
            idx = torch.where(full_data.y == cls)[0]
            idx = idx[torch.randperm(len(idx), generator=g)]

            n = len(idx)
            n_test = int(n * 0.2)
            n_val = int(n * 0.1)

            test_indices.append(idx[:n_test])
            val_indices.append(idx[n_test:n_test + n_val])
            train_indices.append(idx[n_test + n_val:])

        train_indices = torch.cat(train_indices)
        val_indices = torch.cat(val_indices)
        test_indices = torch.cat(test_indices)

        full_train = full_data
        train_data = torch.utils.data.Subset(full_train, train_indices)
        val_data = torch.utils.data.Subset(full_train, val_indices)
        test_data = torch.utils.data.Subset(full_train, test_indices)

    else:
        train_files = files_for_days(args.data_dir, args.representation, args.train_days)
        test_files = files_for_days(args.data_dir, args.representation, [args.test_day])

        full_train = MovieClassificationDataset(
            train_files,
            stage=args.stage,
            pool_size=args.pool_size,
            label_key=label_key,
            baseline_correction=args.baseline_correction
        )

        test_data = MovieClassificationDataset(
            test_files,
            stage=args.stage,
            pool_size=args.pool_size,
            label_key=label_key,
            baseline_correction=args.baseline_correction
        )

        g = torch.Generator().manual_seed(args.seed)
        train_indices = []
        val_indices = []

        for cls in torch.unique(full_train.y):
            idx = torch.where(full_train.y == cls)[0]
            idx = idx[torch.randperm(len(idx), generator=g)]
            n_val = max(1, int(len(idx) * args.val_split))
            val_indices.append(idx[:n_val])
            train_indices.append(idx[n_val:])

        train_indices = torch.cat(train_indices)
        val_indices = torch.cat(val_indices)

        train_data = torch.utils.data.Subset(full_train, train_indices)
        val_data = torch.utils.data.Subset(full_train, val_indices)
        
    # full_train.x = transform_dataset_x(full_train, baseline_correction=args.baseline_correction)

    # if isinstance(test_data, torch.utils.data.Subset):
    #     test_data.dataset.x = full_train.x
    # else:
    #     test_data.x = transform_dataset_x(test_data, baseline_correction=args.baseline_correction)

    if args.representation == "raw" and args.match_raw_bands:
        full_train.x = expand_raw_to_bands(full_train.x, args.raw_n_bands)

        if isinstance(test_data, torch.utils.data.Subset):
            test_data.dataset.x = full_train.x
        else:
            test_data.x = expand_raw_to_bands(test_data.x, args.raw_n_bands)

    print("After transform x shape:", full_train.x.shape)

    train_x = full_train.x[train_indices].float()

    x_mean = train_x.mean(dim=(0, 1), keepdim=True)
    x_std = train_x.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)

    full_train.x = (full_train.x.float() - x_mean) / x_std

    if isinstance(test_data, torch.utils.data.Subset):
        test_data.dataset.x = full_train.x
    else:
        test_data.x = (test_data.x.float() - x_mean) / x_std

    # Stage/pooling have already been applied by transform_dataset_x.
    full_train.stage = "full"
    full_train.pool_size = None

    if isinstance(test_data, torch.utils.data.Subset):
        test_data.dataset.stage = "full"
        test_data.dataset.pool_size = None
    else:
        test_data.stage = "full"
        test_data.pool_size = None


    if full_train.x.ndim == 3:
        n_channels = full_train.x.shape[-1]
        n_bands = 1
    else:
        n_channels = full_train.x.shape[-2]
        n_bands = full_train.x.shape[-1]

    model = Wave2Vector(
        n_channels=n_channels,
        hidden_dim=args.hidden_dim,
        num_blocks_per_band=args.num_blocks_per_band,
        output_dim=output_dim,
        dropout=args.dropout,
        n_bands=n_bands,
        use_dynamic_gate=args.use_dynamic_gate,
        uniform_fusion=args.uniform_fusion,
        segment_output=True,
        band_kernel_size=args.band_kernel_size,
        use_shared_encoder=not args.no_shared_encoder,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    best_val_acc = float("-inf")

    data_dir_name = Path(args.data_dir).name

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device, output_dim)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
        )

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            ckpt_path = Path(args.checkpoint_dir) / f"{args.representation}_{args.test_day}_{data_dir_name}_{args.seed}.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "val_acc": best_val_acc,
                    "x_mean": x_mean,
                    "x_std": x_std,
                },
                ckpt_path,
            )
            print(f"Saved {ckpt_path}")

    ckpt_path = Path(args.checkpoint_dir) / f"{args.representation}_{args.test_day}_{data_dir_name}_{args.seed}.pt"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    

    test_metrics = evaluate(model, test_loader, criterion, device, output_dim)
    print(f"Test day: {args.test_day}")
    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Test acc: {test_metrics['acc']:.4f}")

    print_confusion_matrix(
        test_metrics["confusion_matrix"],
        title=f"Test Confusion Matrix - {args.test_day}",
    )
    print(f"Best val acc: {checkpoint['val_acc']:.4f} | Loaded model from {ckpt_path}")

if __name__ == "__main__":
    main()
