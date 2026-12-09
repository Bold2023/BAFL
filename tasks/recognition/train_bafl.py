import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from tasks.recognition.dataset import (
    CLASS_NAMES,
    HumanRandomSegmentDataset,
    compute_normalization_stats,
    get_model_shape_from_file,
    lfp_to_model_input,
    list_trial_files,
    load_all_segments_for_trial,
    load_trial_file,
    normalize_lfp,
    make_aligned_segment_starts,
)
from bafl.models.bafl import Wave2Vector


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def confusion_matrix(pred, target, num_classes=2):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(target.view(-1), pred.view(-1)):
        cm[t.long(), p.long()] += 1
    return cm


def balanced_accuracy_from_cm(cm):
    row_sum = cm.sum(dim=1).clamp(min=1)
    per_class_acc = cm.diag().float() / row_sum.float()
    return per_class_acc.mean().item()


def print_confusion_matrix(cm):
    print("\nConfusion Matrix")
    print("rows=true, cols=pred")
    header = "true\\pred".ljust(12) + "".join(name.rjust(10) for name in CLASS_NAMES)
    print(header)

    for i, name in enumerate(CLASS_NAMES):
        row = name.ljust(12) + "".join(str(int(v)).rjust(10) for v in cm[i])
        print(row)

    row_sum = cm.sum(dim=1).clamp(min=1)
    per_class_acc = cm.diag().float() / row_sum.float()

    for name, acc in zip(CLASS_NAMES, per_class_acc):
        print(f"{name} acc: {acc.item():.4f}")


def stratified_split(pt_files, val_split, seed):
    rng = random.Random(seed)
    by_label = {0: [], 1: []}

    for pt_file in pt_files:
        _, y, _ = load_trial_file(pt_file)
        by_label[int(y.item())].append(pt_file)

    train_files = []
    val_files = []

    for _, files in by_label.items():
        rng.shuffle(files)
        n_val = max(1, int(round(len(files) * val_split))) if len(files) > 1 else 0
        val_files.extend(files[:n_val])
        train_files.extend(files[n_val:])

    rng.shuffle(train_files)
    rng.shuffle(val_files)

    return train_files, val_files

def filter_files_by_sessions(pt_files, sessions, split_name):
    if sessions is None:
        return list(pt_files)

    sessions = set(sessions)
    kept_files = []

    for pt_file in pt_files:
        _, _, meta = load_trial_file(pt_file)
        if meta["session_id"] in sessions:
            kept_files.append(pt_file)

    if not kept_files:
        raise ValueError(f"No files found for {split_name} sessions: {sorted(sessions)}")

    return kept_files


def count_labels(pt_files):
    counts = {0: 0, 1: 0}

    for pt_file in pt_files:
        _, y, _ = load_trial_file(pt_file)
        counts[int(y.item())] += 1

    return counts


def build_train_val_files(args, all_files):
    has_session_split = args.train_sessions is not None or args.val_sessions is not None

    if has_session_split:
        if args.train_sessions is None or args.val_sessions is None:
            raise ValueError("For cross-session training, both --train_sessions and --val_sessions are required.")

        train_files = filter_files_by_sessions(all_files, args.train_sessions, "train")
        val_files = filter_files_by_sessions(all_files, args.val_sessions, "val")

        train_set = set(train_files)
        val_set = set(val_files)
        overlap = train_set.intersection(val_set)

        if overlap:
            raise ValueError(f"Train and val sessions overlap. Example duplicated file: {next(iter(overlap))}")

        random.Random(args.seed).shuffle(train_files)
        random.Random(args.seed).shuffle(val_files)

        return train_files, val_files

    return stratified_split(all_files, args.val_split, args.seed)


class HumanAllSegmentDataset(Dataset):
    def __init__(self, pt_files, segment_samples, stride_samples, stats=None, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
        self.pt_files = list(pt_files)
        self.segment_samples = int(segment_samples)
        self.stride_samples = int(stride_samples)
        self.stats = stats
        self.items = []

        for pt_file in self.pt_files:
            x, _, meta = load_trial_file(pt_file)
            starts = make_aligned_segment_starts(
                x,
                meta,
                self.segment_samples,
                self.stride_samples,
                alignment=alignment,
                response_window_start=response_window_start,
                response_window_end=response_window_end,
            )
            for start in starts:
                self.items.append((pt_file, start))

        if not self.items:
            raise ValueError("No valid segments found for training")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        pt_file, start = self.items[idx]
        x, y, _ = load_trial_file(pt_file)
        seg = x[start:start + self.segment_samples]
        seg = normalize_lfp(seg, self.stats)
        return lfp_to_model_input(seg), y


def vote_trial_prediction(logits, vote_method):
    probs = torch.softmax(logits, dim=1)

    if vote_method == "mean_prob":
        prob_familiar = probs[:, 1].mean().item()
        pred = int(prob_familiar >= 0.5)
        return pred, prob_familiar

    if vote_method == "majority":
        seg_pred = logits.argmax(dim=1)
        familiar_votes = int((seg_pred == 1).sum().item())
        novel_votes = int((seg_pred == 0).sum().item())
        pred = 1 if familiar_votes >= novel_votes else 0
        prob_familiar = familiar_votes / max(familiar_votes + novel_votes, 1)
        return pred, float(prob_familiar)

    raise ValueError(f"Unknown vote_method: {vote_method}")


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

        pred = logits.argmax(dim=1)
        batch_size = y.numel()

        total_loss += loss.item() * batch_size
        total_correct += (pred == y).sum().item()
        total_samples += batch_size

    return (
        total_loss / max(total_samples, 1),
        total_correct / max(total_samples, 1),
    )


@torch.no_grad()
def evaluate_trial_level(
    model,
    pt_files,
    criterion,
    device,
    segment_samples,
    stride_samples,
    stats,
    vote_method,
    alignment,
    response_window_start,
    response_window_end,
):
    model.eval()

    all_pred = []
    all_y = []
    total_loss = 0.0
    total_segments = 0
    trial_rows = []

    for pt_file in tqdm(pt_files, desc="Validation"):
        x_segments, y, meta = load_all_segments_for_trial(
            pt_file,
            segment_samples,
            stride_samples,
            stats,
            alignment=alignment,
            response_window_start=response_window_start,
            response_window_end=response_window_end,
        )

        if x_segments is None:
            continue

        x_segments = x_segments.to(device)
        y_segments = y.repeat(x_segments.shape[0]).to(device)

        logits = model(x_segments)
        loss = criterion(logits, y_segments)

        trial_pred, prob_familiar = vote_trial_prediction(logits, vote_method)
        label = int(y.item())

        total_loss += loss.item() * x_segments.shape[0]
        total_segments += x_segments.shape[0]
        all_pred.append(trial_pred)
        all_y.append(label)

        trial_rows.append(
            {
                "pt_file": str(pt_file),
                "subject_id": meta["subject_id"],
                "session_id": meta["session_id"],
                "trial_index": meta["trial_index"],
                "stimulus_file": meta["stimulus_file"],
                "label": label,
                "pred": trial_pred,
                "prob_familiar": prob_familiar,
                "num_segments": int(x_segments.shape[0]),
            }
        )

    pred = torch.tensor(all_pred, dtype=torch.long)
    target = torch.tensor(all_y, dtype=torch.long)

    acc = (pred == target).float().mean().item() if len(target) else 0.0
    cm = (
        confusion_matrix(pred, target, num_classes=2)
        if len(target)
        else torch.zeros(2, 2, dtype=torch.long)
    )
    bal_acc = balanced_accuracy_from_cm(cm)

    return {
        "loss": total_loss / max(total_segments, 1),
        "acc": acc,
        "bal_acc": bal_acc,
        "confusion_matrix": cm,
        "rows": trial_rows,
    }


def build_train_dataset(args, train_files, segment_samples, stride_samples, stats):
    if args.train_mode == "random":
        return HumanRandomSegmentDataset(
            train_files,
            segment_samples,
            samples_per_trial=args.samples_per_trial,
            stats=stats,
            alignment=args.alignment,
            response_window_start=args.response_window_start,
            response_window_end=args.response_window_end,
        )

    if args.train_mode == "all":
        return HumanAllSegmentDataset(
            train_files,
            segment_samples,
            stride_samples,
            stats=stats,
            alignment=args.alignment,
            response_window_start=args.response_window_start,
            response_window_end=args.response_window_end,
        )

    raise ValueError(f"Unknown train_mode: {args.train_mode}")


def build_model(args,n_channels,n_bands,device):
    model = Wave2Vector(
        n_channels=n_channels,
        hidden_dim=args.hidden_dim,
        num_blocks_per_band=args.num_blocks_per_band,
        output_dim=2,
        dropout=args.dropout,
        n_bands=n_bands,
        use_dynamic_gate=args.use_dynamic_gate,
        uniform_fusion=args.uniform_fusion,
        segment_output=True,
        band_kernel_size=args.band_kernel_size,
        use_shared_encoder=not args.no_shared_encoder,
    )

    return model.to(device)


def get_args():
    parser = argparse.ArgumentParser(
        description="Train human familiar/novel decoder with segment voting"
    )

    parser.add_argument("--data_dir", type=str, default="./human_trial_pt")
    parser.add_argument(
        "--representation",
        type=str,
        default="harmonic",
        choices=["raw", "harmonic"],
    )
    parser.add_argument("--train_subjects", nargs="+", required=True)
    parser.add_argument("--train_sessions", nargs="+", default=None)
    parser.add_argument("--val_sessions", "--test_sessions", dest="val_sessions", nargs="+", default=None)
    parser.add_argument(
        "--val_split",
        "--val_ratio",
        dest="val_split",
        type=float,
        default=0.2,
        help="Fraction of trials used for validation. --val_ratio is an alias.",
    )
    parser.add_argument("--segment_seconds", type=float, default=1.0)
    parser.add_argument("--stride_seconds", type=float, default=1.0)
    parser.add_argument(
        "--train_mode",
        type=str,
        default="random",
        choices=["random", "all"],
    )
    parser.add_argument("--samples_per_trial", type=int, default=1)
    parser.add_argument(
        "--vote_method",
        type=str,
        default="mean_prob",
        choices=["mean_prob", "majority"],
    )

    parser.add_argument("--alignment", type=str, default="full_trial", choices=["full_trial", "response"])
    parser.add_argument("--response_window_start", type=float, default=-1.2)
    parser.add_argument("--response_window_end", type=float, default=-0.2)

    parser.add_argument("--hidden_dim", type=int, default=16)
    parser.add_argument("--num_blocks_per_band", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--use_dynamic_gate", action="store_true")
    parser.add_argument("--uniform_fusion", action="store_true")

    parser.add_argument("--band_kernel_size",type=int,default=None)
    parser.add_argument("--no_shared_encoder",action="store_true")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints_human")

    return parser.parse_args()


def main():
    args = get_args()

    if args.use_dynamic_gate and args.uniform_fusion:
        raise ValueError(
            "--use_dynamic_gate and --uniform_fusion cannot be used together"
        )
    
    set_seed(args.seed)

    device = torch.device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_files = list_trial_files(
        args.data_dir,
        args.representation,
        args.train_subjects,
    )
    train_files, val_files = build_train_val_files(args, all_files)

    n_channels, n_bands = get_model_shape_from_file(train_files[0])
    _, _, first_meta = load_trial_file(train_files[0])

    fs = float(first_meta["fs"])
    segment_samples = int(round(args.segment_seconds * fs))
    stride_samples = int(round(args.stride_seconds * fs))

    if args.alignment == "response":
        if not args.response_window_start < args.response_window_end <= 0:
            raise ValueError("Response window must satisfy start < end <= 0")
        window_samples = int(round((args.response_window_end - args.response_window_start) * fs))
        if window_samples < segment_samples:
            raise ValueError("Response window is shorter than segment_seconds")

    print(f"Train subjects: {args.train_subjects}")
    print(f"Train trials: {len(train_files)} | Val trials: {len(val_files)}")
    print(f"Train sessions: {args.train_sessions}")
    print(f"Val/Test sessions: {args.val_sessions}")
    print(f"Train label counts: {count_labels(train_files)}")
    print(f"Val label counts: {count_labels(val_files)}")
    print(f"Representation: {args.representation}")
    print(f"Train mode: {args.train_mode} | Vote method: {args.vote_method}")
    print(
        f"fs={fs} | "
        f"segment_seconds={args.segment_seconds} | "
        f"stride_seconds={args.stride_seconds}"
    )
    print(f"segment_samples={segment_samples} | stride_samples={stride_samples}")
    print(f"Model shape: n_channels={n_channels}, n_bands={n_bands}")

    stats = compute_normalization_stats(
        train_files,
        segment_samples,
        stride_samples,
        alignment=args.alignment,
        response_window_start=args.response_window_start,
        response_window_end=args.response_window_end,
    )
    train_dataset = build_train_dataset(
        args,
        train_files,
        segment_samples,
        stride_samples,
        stats,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model = build_model(args, n_channels, n_bands, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_bal_acc = -1.0
    train_tag = "-".join(args.train_subjects)

    if args.train_sessions is not None and args.val_sessions is not None:
        train_session_tag = "-".join(args.train_sessions)
        val_session_tag = "-".join(args.val_sessions)
        split_tag = f"trainSess-{train_session_tag}_valSess-{val_session_tag}"
    else:
        split_tag = f"randomSplit-{args.val_split}"

    ckpt_path = checkpoint_dir / (
        f"human_{args.representation}_{args.train_mode}_{args.vote_method}_"
        f"sub-{train_tag}_{split_tag}_seed{args.seed}.pt"
    )
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )
        val_metrics = evaluate_trial_level(
            model,
            val_files,
            criterion,
            device,
            segment_samples,
            stride_samples,
            stats,
            args.vote_method,
            args.alignment,
            args.response_window_start,
            args.response_window_end,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_metrics['loss']:.4f} "
            f"trial_acc {val_metrics['acc']:.4f} "
            f"bal_acc {val_metrics['bal_acc']:.4f}"
        )

        if val_metrics["bal_acc"] > best_bal_acc:
            best_bal_acc = val_metrics["bal_acc"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "stats": stats,
                    "n_channels": n_channels,
                    "n_bands": n_bands,
                    "fs": fs,
                    "segment_samples": segment_samples,
                    "stride_samples": stride_samples,
                    "class_names": CLASS_NAMES,
                    "val_acc": val_metrics["acc"],
                    "val_bal_acc": best_bal_acc,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint: {ckpt_path}")

    checkpoint = safe_torch_load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    final_val = evaluate_trial_level(
        model,
        val_files,
        criterion,
        device,
        segment_samples,
        stride_samples,
        stats,
        args.vote_method,
        args.alignment,
        args.response_window_start,
        args.response_window_end,
    )

    print(f"\nBest val trial acc: {final_val['acc']:.4f}")
    print(f"Best val balanced acc: {final_val['bal_acc']:.4f}")
    print_confusion_matrix(final_val["confusion_matrix"])


if __name__ == "__main__":
    main()
