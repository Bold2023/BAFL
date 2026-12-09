import argparse
import csv
from pathlib import Path

import torch
from tqdm import tqdm

from tasks.recognition.dataset import CLASS_NAMES, list_trial_files, load_all_segments_for_trial
from tasks.recognition.train_bafl import confusion_matrix, print_confusion_matrix
from bafl.models.bafl import Wave2Vector


@torch.no_grad()
def evaluate_test(model, pt_files, device, segment_samples, stride_samples, stats, alignment, response_window_start, response_window_end):
    model.eval()
    rows = []
    all_pred = []
    all_y = []
    for pt_file in tqdm(pt_files, desc="Testing"):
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
        logits = model(x_segments)
        probs = torch.softmax(logits, dim=1)
        prob_familiar = probs[:, 1].mean().item()
        pred = int(prob_familiar >= 0.5)
        label = int(y.item())
        rows.append({"pt_file": str(pt_file), "subject_id": meta["subject_id"], "session_id": meta["session_id"], "trial_index": meta["trial_index"], "stimulus_file": meta["stimulus_file"], "label": label, "label_name": CLASS_NAMES[label], "pred": pred, "pred_name": CLASS_NAMES[pred], "prob_familiar": prob_familiar, "num_segments": int(x_segments.shape[0]), "trial_seconds": meta.get("trial_seconds", "")})
        all_pred.append(pred)
        all_y.append(label)
    pred = torch.tensor(all_pred, dtype=torch.long)
    target = torch.tensor(all_y, dtype=torch.long)
    acc = (pred == target).float().mean().item() if len(target) else 0.0
    cm = confusion_matrix(pred, target, num_classes=2) if len(target) else torch.zeros(2, 2, dtype=torch.long)
    return {"acc": acc, "confusion_matrix": cm, "rows": rows}


def save_csv(rows, output_csv):
    if not output_csv:
        return
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["pt_file", "subject_id", "session_id", "trial_index", "stimulus_file", "label", "label_name", "pred", "pred_name", "prob_familiar", "num_segments", "trial_seconds"]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved trial predictions to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Test human recognition decoder with trial-level probability voting")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./human_trial_pt")
    parser.add_argument("--representation", type=str, default=None, choices=["raw", "harmonic", None])
    parser.add_argument("--test_subjects", nargs="+", required=True)
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint["args"]
    alignment = train_args.get("alignment", "full_trial")
    response_window_start = float(train_args.get("response_window_start", -1.2))
    response_window_end = float(train_args.get("response_window_end", -0.2))
    representation = args.representation if args.representation is not None else train_args["representation"]
    stats = checkpoint["stats"]
    segment_samples = int(checkpoint["segment_samples"])
    stride_samples = int(checkpoint["stride_samples"])

    test_files = list_trial_files(args.data_dir, representation, args.test_subjects)
    model = Wave2Vector(n_channels=int(checkpoint["n_channels"]), hidden_dim=int(train_args["hidden_dim"]), num_blocks_per_band=int(train_args["num_blocks_per_band"]), output_dim=2, dropout=float(train_args["dropout"]), n_bands=int(checkpoint["n_bands"]), use_dynamic_gate=bool(train_args.get("use_dynamic_gate", False)), uniform_fusion=bool(train_args.get("uniform_fusion", False)), segment_output=True).to(device)
    model.load_state_dict(checkpoint["model_state"])

    print(f"Testing subjects: {args.test_subjects}")
    print(f"Representation: {representation} | trials={len(test_files)} | segment_samples={segment_samples} | stride_samples={stride_samples}")
    metrics = evaluate_test(
        model,
        test_files,
        device,
        segment_samples,
        stride_samples,
        stats,
        alignment,
        response_window_start,
        response_window_end,
    )
    print(f"\nTest trial acc: {metrics['acc']:.4f}")
    print_confusion_matrix(metrics["confusion_matrix"])

    for row in metrics["rows"]:
        print(f"{row['subject_id']} trial={row['trial_index']:03d} stim={row['stimulus_file']} true={row['label_name']} pred={row['pred_name']} p_familiar={row['prob_familiar']:.4f} segments={row['num_segments']}")

    save_csv(metrics["rows"], args.output_csv)


if __name__ == "__main__":
    main()
