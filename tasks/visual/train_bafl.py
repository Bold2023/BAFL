import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# from wav2vec_mouse import Wave2Vector
from bafl.models.bafl import Wave2Vector


def safe_torch_load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_session_files(data_dir, representation, sessions=None):
    root = Path(data_dir) / representation

    if sessions is None:
        files = sorted(root.glob("*/*.pt"))
    else:
        files = []
        for session in sessions:
            files.extend(sorted((root / session).glob("*.pt")))

    if not files:
        raise FileNotFoundError(f"No .pt files found under {root}")

    return files


def load_label_name(pt_file):
    item = safe_torch_load(pt_file)
    return str(item["label_name"])


def filter_files_by_labels(pt_files, include_labels=None):
    if not include_labels:
        return list(pt_files)

    include_labels = set(include_labels)
    return [pt_file for pt_file in pt_files if load_label_name(pt_file) in include_labels]


def build_label_map(train_files, val_files, label_order=None):
    if label_order:
        label_to_id = {name: idx for idx, name in enumerate(label_order)}
    else:
        labels = sorted(set(load_label_name(f) for f in train_files))
        label_to_id = {name: idx for idx, name in enumerate(labels)}

    val_labels = set(load_label_name(f) for f in val_files)
    missing = sorted(label for label in val_labels if label not in label_to_id)

    if missing:
        raise ValueError(f"Validation labels not found in train label map: {missing}")

    return label_to_id


def stratified_split(pt_files, val_split, seed):
    rng = random.Random(seed)
    by_label = {}

    for pt_file in pt_files:
        label_name = load_label_name(pt_file)
        by_label.setdefault(label_name, []).append(pt_file)

    train_files = []
    val_files = []

    for _, files in sorted(by_label.items()):
        files = list(files)
        rng.shuffle(files)

        n_val = max(1, int(round(len(files) * val_split))) if len(files) > 1 else 0
        val_files.extend(files[:n_val])
        train_files.extend(files[n_val:])

    rng.shuffle(train_files)
    rng.shuffle(val_files)

    return train_files, val_files


def temporal_pool(x, pool_size):
    if pool_size is None or pool_size <= 1:
        return x.float()

    usable = (x.shape[0] // pool_size) * pool_size
    x = x[:usable].float()

    if x.ndim == 2:
        x = x.reshape(-1, pool_size, x.shape[1])
        return torch.sqrt((x ** 2).mean(dim=1) + 1e-8)

    if x.ndim == 3:
        x = x.reshape(-1, pool_size, x.shape[1], x.shape[2])
        power = (x ** 2).mean(dim=1)
        return torch.log1p(power)

    raise ValueError(f"Unsupported LFP shape: {x.shape}")


class MouseClassificationDataset(Dataset):
    def __init__(self, pt_files, label_to_id, pool_size=1):
        self.pt_files = list(pt_files)
        self.label_to_id = dict(label_to_id)
        self.pool_size = pool_size

        xs = []
        ys = []

        for pt_file in self.pt_files:
            item = safe_torch_load(pt_file)
            label_name = str(item["label_name"])

            if label_name not in self.label_to_id:
                continue

            x = temporal_pool(item["lfp"].float(), self.pool_size)

            xs.append(x)
            ys.append(self.label_to_id[label_name])

        if not xs:
            raise ValueError("No usable samples found.")

        self.x = torch.stack(xs, dim=0)
        self.y = torch.tensor(ys, dtype=torch.long)

        print("Loaded MouseClassificationDataset")
        print(f"  files: {len(self.x)}")
        print(f"  x shape: {tuple(self.x.shape)}")
        print(f"  y shape: {tuple(self.y.shape)}")
        print(f"  label counts: {torch.bincount(self.y)}")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]

        if x.ndim == 2:
            x = rearrange(x, "t c -> 1 t c")
        elif x.ndim == 3:
            x = rearrange(x, "t c f -> f t c")
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        return x.float(), self.y[idx]

    def compute_normalization_stats(self):
        return {
            "x_mean": self.x.float().mean(dim=(0, 1), keepdim=True),
            "x_std": self.x.float().std(dim=(0, 1), keepdim=True).clamp(min=1e-6),
        }

    def apply_normalization(self, stats):
        self.x = (self.x.float() - stats["x_mean"]) / stats["x_std"]


def count_correct(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).sum().item(), y.numel()


def confusion_matrix(pred, target, num_classes):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for t, p in zip(target.view(-1), pred.view(-1)):
        cm[t.long(), p.long()] += 1

    return cm


def balanced_accuracy_from_cm(cm):
    row_sum = cm.sum(dim=1).clamp(min=1)
    per_class_acc = cm.diag().float() / row_sum.float()
    return per_class_acc.mean().item()


def print_confusion_matrix(cm, class_names):
    print("\nConfusion Matrix")
    print("rows=true, cols=pred")

    header = "true\\pred".ljust(12) + "".join(name.rjust(10) for name in class_names)
    print(header)

    for i, name in enumerate(class_names):
        row = name.ljust(12) + "".join(str(int(v)).rjust(10) for v in cm[i])
        print(row)

    row_sum = cm.sum(dim=1).clamp(min=1)
    per_class_acc = cm.diag().float() / row_sum.float()

    print("per-class acc:")
    for name, acc in zip(class_names, per_class_acc):
        print(f"  {name}: {acc.item():.4f}")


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

        correct, n = count_correct(logits.detach(), y)

        total_loss += loss.item() * n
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

    for x, y in tqdm(loader, desc="Validation"):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        correct, n = count_correct(logits, y)

        total_loss += loss.item() * n
        total_correct += correct
        total_samples += n

        all_pred.append(logits.argmax(dim=1).cpu())
        all_y.append(y.cpu())

    all_pred = torch.cat(all_pred)
    all_y = torch.cat(all_y)

    cm = confusion_matrix(all_pred, all_y, num_classes)
    bal_acc = balanced_accuracy_from_cm(cm)

    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "bal_acc": bal_acc,
        "confusion_matrix": cm,
    }


def infer_model_shape(dataset):
    x = dataset[0][0]
    n_bands = x.shape[0]
    n_channels = x.shape[-1]
    return n_bands, n_channels


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default="./mouse_trial_pt")
    parser.add_argument("--representation", type=str, choices=["raw", "harmonic"], default="raw")

    parser.add_argument("--train_sessions", nargs="+", required=True)
    parser.add_argument("--val_sessions", nargs="*", default=None)
    parser.add_argument("--include_labels", nargs="*", default=None)
    parser.add_argument("--label_order", nargs="*", default=None)

    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--pool_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--hidden_dim", type=int, default=16)
    parser.add_argument("--num_blocks_per_band", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--use_dynamic_gate", action="store_true")
    parser.add_argument("--uniform_fusion", action="store_true")

    parser.add_argument("--band_kernel_size",type=int,default=None)
    parser.add_argument("--no_shared_encoder",action="store_true")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints_mouse")

    args = parser.parse_args()

    if args.use_dynamic_gate and args.uniform_fusion:
        parser.error("--use_dynamic_gate and --uniform_fusion cannot be used together")

    set_seed(args.seed)

    train_files = list_session_files(args.data_dir, args.representation, args.train_sessions)
    train_files = filter_files_by_labels(train_files, args.include_labels)

    if args.val_sessions:
        val_files = list_session_files(args.data_dir, args.representation, args.val_sessions)
        val_files = filter_files_by_labels(val_files, args.include_labels)
    else:
        train_files, val_files = stratified_split(train_files, args.val_split, args.seed)

    if not train_files or not val_files:
        raise ValueError("Empty train or validation files.")

    label_to_id = build_label_map(train_files, val_files, args.label_order)
    id_to_label = {idx: name for name, idx in label_to_id.items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]

    print("Label map:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")

    train_data = MouseClassificationDataset(train_files, label_to_id, pool_size=args.pool_size)
    val_data = MouseClassificationDataset(val_files, label_to_id, pool_size=args.pool_size)

    stats = train_data.compute_normalization_stats()
    train_data.apply_normalization(stats)
    val_data.apply_normalization(stats)

    n_bands, n_channels = infer_model_shape(train_data)
    output_dim = len(label_to_id)

    print(f"Model input: n_bands={n_bands}, n_channels={n_channels}, output_dim={output_dim}")

    device = torch.device(args.device)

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

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = checkpoint_dir / f"best_mouse_pool{args.pool_size}_seed{args.seed}.pt"
    best_val_bal_acc = float("-inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device, output_dim)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_bal_acc={val_metrics['bal_acc']:.4f}"
        )

        if val_metrics["bal_acc"] > best_val_bal_acc:
            best_val_bal_acc = val_metrics["bal_acc"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "label_to_id": label_to_id,
                    "class_names": class_names,
                    "x_mean": stats["x_mean"],
                    "x_std": stats["x_std"],
                    "n_bands": n_bands,
                    "n_channels": n_channels,
                    "output_dim": output_dim,
                    "best_val_bal_acc": best_val_bal_acc,
                },
                ckpt_path,
            )

            print(f"Saved checkpoint: {ckpt_path}")

    checkpoint = safe_torch_load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    final_metrics = evaluate(model, val_loader, criterion, device, output_dim)

    print(f"\nBest val balanced accuracy: {checkpoint['best_val_bal_acc']:.4f}")
    print(f"Checkpoint: {ckpt_path}")

    print_confusion_matrix(final_metrics["confusion_matrix"], class_names)

    metrics_path = checkpoint_dir / "metrics_mouse_w2v.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_bal_acc": float(checkpoint["best_val_bal_acc"]),
                "final_val_acc": float(final_metrics["acc"]),
                "final_val_bal_acc": float(final_metrics["bal_acc"]),
                "label_to_id": label_to_id,
                "confusion_matrix": final_metrics["confusion_matrix"].tolist(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
