import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from bafl.data.preprocessing import (
    common_average_reference,
    highpass_filter,
    lowpass_filter,
    bandpass_filter_bank,
)


BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 12),
    "Beta": (12, 30),
    "Low_gamma": (30, 80),
    "High_gamma": (80, 249),
}


def load_day(day_dir, n_channels=128):
    day_dir = Path(day_dir)

    channels = []
    for ch in range(1, n_channels + 1):
        mat = loadmat(day_dir / f"LFP_ch{ch}.mat", squeeze_me=True)
        lfp_ch = np.asarray(mat["LFP"], dtype=np.float32).reshape(-1)
        channels.append(lfp_ch)

    lfp = np.stack(channels, axis=1)  # [T, 128]

    starts = loadmat(day_dir / "Movie_start_time.mat", squeeze_me=True)["Movie_start_time"]
    starts = np.asarray(starts).reshape(-1).astype(np.int64)

    task = loadmat(day_dir / "Task_info.mat", squeeze_me=True, struct_as_record=False)
    session = task["SessionData"]

    movie_seq = np.asarray(session.MovieSequence).reshape(-1).astype(np.int64)
    movie_name = np.asarray(session.MovieSequenceName).reshape(-1).astype(str)

    labels = movie_seq - 1  # 6-class labels: 0..5

    return lfp, starts, labels, movie_seq, movie_name


def save_trial_pt(
    save_path,
    lfp,
    label,
    day_name,
    trial_idx,
    movie_seq,
    movie_name,
    representation,
    args,
):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    emotion_name, context_name = str(movie_name).split("_")

    context_map = {
        "Tama": 0,
        "WallwSnd": 1,
        "Yasuo": 2,
    }

    emotion_map = {
        "cF2": 0,
        "cN1": 1,
    }

    context_label = context_map[context_name]
    emotion_label = emotion_map[emotion_name]

    torch.save(
        {
            "lfp": torch.tensor(lfp, dtype=torch.float32),
            "label": torch.tensor(int(label), dtype=torch.long),
            "context_label": torch.tensor(context_label, dtype=torch.long),
            "emotion_label": torch.tensor(emotion_label, dtype=torch.long),
            "args": vars(args),
            "meta": {
                "session_id": day_name,
                "trial_name": f"Trial_{trial_idx + 1}",
                "trial_index": int(trial_idx),
                "target": int(label),
                "context_label": int(context_label),
                "emotion_label": int(emotion_label),
                "context_name": context_name,
                "emotion_name": emotion_name,
                "movie_seq": int(movie_seq),
                "movie_name": str(movie_name),
                "representation": representation,
                "fs": int(args.fs),
                "clip_seconds": float(args.clip_seconds),
                "stage_samples": {
                    "waiting": [0, 2500],
                    "context": [2500, 4000],
                    "emotion": [4000, 7000],
                },
                "normalization_scope": "none",
                "preprocessing": (
                    "CAR; no notch; remove slow band below 0.5Hz; "
                    "raw=0.5-249Hz; harmonic=Delta/Theta/Alpha/Beta/Low_gamma/High_gamma; "
                    "full 7s trial, no temporal binning"
                ),
                "harmonic_decomp": representation == "harmonic",
                "harmonic_bands": BANDS if representation == "harmonic" else None,
            },
        },
        save_path,
    )


def process_day(day_dir, output_dir, args):
    day_dir = Path(day_dir)
    output_dir = Path(output_dir)
    day_name = day_dir.name

    lfp, starts, labels, movie_seq, movie_name = load_day(
        day_dir,
        n_channels=args.n_channels,
    )

    lfp = common_average_reference(lfp)  # torch.Tensor, [T, 128]

    clip_samples = int(round(args.clip_seconds * args.fs))
    pad_samples = int(round(args.filter_pad_seconds * args.fs))

    saved = 0
    skipped = 0

    for trial_idx, start in enumerate(starts):
        trial_start = int(start)
        trial_end = trial_start + clip_samples

        segment_start = max(0, trial_start - pad_samples)
        segment_end = min(lfp.shape[0], trial_end + pad_samples)

        left_pad = trial_start - segment_start
        right_available = segment_end - trial_end

        if trial_end > lfp.shape[0]:
            print(
                f"[Skip] {day_name} trial {trial_idx + 1}: "
                f"end={trial_end} exceeds signal length={lfp.shape[0]}"
            )
            skipped += 1
            continue

        if left_pad < pad_samples or right_available < pad_samples:
            print(
                f"[Warn] {day_name} trial {trial_idx + 1}: "
                f"filter padding is shorter than requested "
                f"(left={left_pad}, right={right_available})"
            )

        segment = lfp[segment_start:segment_end]

        raw_segment = highpass_filter(
            segment,
            fs=args.fs,
            cutoff=0.5,
            order=args.filter_order,
        )
        raw_segment = lowpass_filter(
            raw_segment,
            fs=args.fs,
            cutoff=249,
            order=args.filter_order,
        )

        harmonic_segment = bandpass_filter_bank(
            segment,
            fs=args.fs,
            bands=BANDS,
            order=args.filter_order,
            flatten=False,
        )

        crop_start = trial_start - segment_start
        crop_end = crop_start + clip_samples

        raw_trial = raw_segment[crop_start:crop_end].numpy().astype(np.float32)
        harmonic_trial = harmonic_segment[crop_start:crop_end].numpy().astype(np.float32)

        raw_path = (
            output_dir
            / "raw"
            / day_name
            / f"Movie_{day_name}_Trial_{trial_idx + 1:03d}.pt"
        )
        harmonic_path = (
            output_dir
            / "harmonic"
            / day_name
            / f"Movie_{day_name}_Trial_{trial_idx + 1:03d}.pt"
        )

        save_trial_pt(
            save_path=raw_path,
            lfp=raw_trial,
            label=labels[trial_idx],
            day_name=day_name,
            trial_idx=trial_idx,
            movie_seq=movie_seq[trial_idx],
            movie_name=movie_name[trial_idx],
            representation="raw",
            args=args,
        )

        save_trial_pt(
            save_path=harmonic_path,
            lfp=harmonic_trial,
            label=labels[trial_idx],
            day_name=day_name,
            trial_idx=trial_idx,
            movie_seq=movie_seq[trial_idx],
            movie_name=movie_name[trial_idx],
            representation="harmonic",
            args=args,
        )

        saved += 1

    print(f"{day_name}: saved={saved}, skipped={skipped}")


def main():
    parser = argparse.ArgumentParser(description="Movie ECoG preprocessing to per-trial .pt files")
    parser.add_argument("--movie_dir", type=str, default="./movie")
    parser.add_argument("--output_dir", type=str, default="./movie_pt")
    parser.add_argument("--fs", type=int, default=1000)
    parser.add_argument("--clip_seconds", type=float, default=7.0)
    parser.add_argument("--filter_pad_seconds", type=float, default=2.0)
    parser.add_argument("--n_channels", type=int, default=128)
    parser.add_argument("--filter_order", type=int, default=2)
    args = parser.parse_args()

    movie_dir = Path(args.movie_dir)
    day_dirs = sorted(
        p for p in movie_dir.iterdir()
        if p.is_dir() and p.name.isdigit()
    )

    if not day_dirs:
        raise ValueError(f"No day directories found in {movie_dir}")

    for day_dir in day_dirs:
        print(f"Processing {day_dir.name}")
        process_day(day_dir, args.output_dir, args)

    print(f"\nSaved per-trial pt files to: {args.output_dir}")


if __name__ == "__main__":
    main()
