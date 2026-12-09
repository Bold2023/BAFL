import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from bafl.models.bafl import Wave2Vector


def safe_torch_load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def list_session_files(data_dir, representation, sessions):
    root = Path(data_dir) / representation
    files = []

    for session in sessions:
        files.extend(sorted((root / session).glob("*.pt")))

    if not files:
        raise FileNotFoundError(f"No .pt files found under {root} for sessions {sessions}")

    return files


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


class MouseTestDataset(Dataset):
    def __init__(self, pt_files, label_to_id, x_mean, x_std, pool_size=1, include_labels=None):
        self.pt_files = []
        self.xs = []
        self.ys = []
        self.label_names = []
        self.metas = []

        include_labels = set(include_labels) if include_labels else None

        for pt_file in pt_files:
            item = safe_torch_load(pt_file)
            label_name = str(item["label_name"])

            if include_labels is not None and label_name not in include_labels:
                continue

            if label_name not in label_to_id:
                continue

            x = temporal_pool(item["lfp"].float(), pool_size)
            x = (x - x_mean) / x_std

            self.pt_files.append(pt_file)
            self.xs.append(x)
            self.ys.append(label_to_id[label_name])
            self.label_names.append(label_name)
            self.metas.append(item.get("meta", {}))

        if not self.xs:
            raise ValueError("No usable test samples found.")

        self.x = torch.stack(self.xs, dim=0)
        self.y = torch.tensor(self.ys, dtype=torch.long)

        print("Loaded MouseTestDataset")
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

        return x.float(), self.y[idx], self.label_names[idx], str(self.pt_files[idx])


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


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes, class_names):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_pred = []
    all_y = []
    rows = []

    for x, y, label_names, pt_files in tqdm(loader, desc="Testing"):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)
        prob = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)

        total_loss += loss.item() * y.numel()
        total_correct += (pred == y).sum().item()
        total_samples += y.numel()

        all_pred.append(pred.cpu())
        all_y.append(y.cpu())

        for i in range(y.numel()):
            pred_id = int(pred[i].cpu().item())
            true_id = int(y[i].cpu().item())

            rows.append({
                "pt_file": pt_files[i],
                "true_id": true_id,
                "pred_id": pred_id,
                "true_label": label_names[i],
                "pred_label": class_names[pred_id],
                "prob_pred": float(prob[i, pred[i]].cpu().item()),
            })

    all_pred = torch.cat(all_pred)
    all_y = torch.cat(all_y)

    cm = confusion_matrix(all_pred, all_y, num_classes)
    bal_acc = balanced_accuracy_from_cm(cm)

    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "bal_acc": bal_acc,
        "confusion_matrix": cm,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default="./mouse_trial_pt")
    parser.add_argument("--representation", type=str, choices=["raw", "harmonic"], default="raw")
    parser.add_argument("--test_sessions", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--include_labels", nargs="*", default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_csv", type=str, default=None)

    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = safe_torch_load(args.checkpoint, map_location=device)

    ckpt_args = checkpoint["args"]
    label_to_id = checkpoint["label_to_id"]
    class_names = checkpoint["class_names"]

    model = Wave2Vector(
        n_channels=checkpoint["n_channels"],
        hidden_dim=ckpt_args["hidden_dim"],
        num_blocks_per_band=ckpt_args["num_blocks_per_band"],
        output_dim=checkpoint["output_dim"],
        dropout=ckpt_args["dropout"],
        n_bands=checkpoint["n_bands"],
        use_dynamic_gate=ckpt_args.get("use_dynamic_gate", False),
        uniform_fusion=ckpt_args.get("uniform_fusion", False),
        segment_output=True,
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])

    pt_files = list_session_files(args.data_dir, args.representation, args.test_sessions)

    dataset = MouseTestDataset(
        pt_files=pt_files,
        label_to_id=label_to_id,
        x_mean=checkpoint["x_mean"].cpu(),
        x_std=checkpoint["x_std"].cpu(),
        pool_size=ckpt_args.get("pool_size", 1),
        include_labels=args.include_labels,
    )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    metrics = evaluate(model, loader, criterion, device, len(class_names), class_names)

    print(f"\nTest loss: {metrics['loss']:.4f}")
    print(f"Test acc: {metrics['acc']:.4f}")
    print(f"Test bal_acc: {metrics['bal_acc']:.4f}")

    print_confusion_matrix(metrics["confusion_matrix"], class_names)

    if args.save_csv:
        save_path = Path(args.save_csv)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "pt_file",
                    "true_id",
                    "pred_id",
                    "true_label",
                    "pred_label",
                    "prob_pred",
                ],
            )
            writer.writeheader()
            writer.writerows(metrics["rows"])

        print(f"Saved predictions: {save_path}")


if __name__ == "__main__":
    main()
