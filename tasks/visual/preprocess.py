import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch

from bafl.data.preprocessing import (
    common_average_reference,
    notch_filter,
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


def decode_value(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def decode_array(values):
    return [decode_value(value) for value in values]


def find_image_presentation_table(session_h5, stimulus_table=None):
    intervals = session_h5["intervals"]
    if stimulus_table is not None:
        return stimulus_table, intervals[stimulus_table]
    names = sorted(name for name in intervals.keys() if name.startswith("Natural_Images") and name.endswith("_presentations"))
    if not names:
        raise KeyError(f"No Natural_Images presentation table found. intervals={list(intervals.keys())}")
    return names[0], intervals[names[0]]


def read_scalar_string(h5, key, default=""):
    if key not in h5:
        return default
    return decode_value(h5[key][()])


def parse_probe_id(path):
    match = re.search(r"probe-(\d+)", str(path))
    return match.group(1) if match else "unknown_probe"


def find_lfp_group(h5):
    acquisition = h5["acquisition"]

    for key in acquisition.keys():
        obj = acquisition[key]

        if hasattr(obj, "keys") and "data" in obj and "timestamps" in obj:
            return obj, f"acquisition/{key}"

        if not hasattr(obj, "keys"):
            continue

        for child_key in obj.keys():
            child = obj[child_key]
            if hasattr(child, "keys") and "data" in child and "timestamps" in child:
                return child, f"acquisition/{key}/{child_key}"

    raise RuntimeError("Cannot find LFP group with data and timestamps in acquisition.")


def estimate_fs(timestamps, n=10000):
    n = min(n, len(timestamps))
    if n < 2:
        raise ValueError("Not enough LFP timestamps to estimate sampling rate.")
    return float(1.0 / np.median(np.diff(timestamps[:n])))


def pad_or_trim_channels(x, n_channels):
    if x.shape[1] == n_channels:
        return x

    if x.shape[1] > n_channels:
        return x[:, :n_channels]

    pad_shape = list(x.shape)
    pad_shape[1] = n_channels - x.shape[1]

    if isinstance(x, torch.Tensor):
        pad = torch.zeros(*pad_shape, dtype=x.dtype)
        return torch.cat([x, pad], dim=1)

    pad = np.zeros(pad_shape, dtype=x.dtype)
    return np.concatenate([x, pad], axis=1)


# def read_trials(session_h5, args):
#     trials = session_h5["intervals/trials"]

#     start_time = trials["start_time"][:].astype(float)
#     stop_time = trials["stop_time"][:].astype(float)
#     aborted = trials["aborted"][:].astype(bool)
#     auto_rewarded = trials["auto_rewarded"][:].astype(bool)
#     is_change = trials["is_change"][:].astype(bool)

#     change_time = trials["change_time_no_display_delay"][:].astype(float)
#     initial_image_name = decode_array(trials["initial_image_name"][:])
#     change_image_name = decode_array(trials["change_image_name"][:])

#     if args.label_key == "change_image_name":
#         label_names = change_image_name
#         align_times = change_time
#         align_key = "change_time_no_display_delay"
#     elif args.label_key == "initial_image_name":
#         label_names = initial_image_name
#         align_times = start_time
#         align_key = "start_time"
#     else:
#         raise ValueError(f"Unsupported label_key: {args.label_key}")

#     include_labels = set(args.include_labels) if args.include_labels else None

#     rows = []
#     skipped = {
#         "aborted": 0,
#         "auto_rewarded": 0,
#         "not_change": 0,
#         "bad_align_time": 0,
#         "bad_label": 0,
#         "excluded_label": 0,
#     }

#     for trial_index in range(len(start_time)):
#         if args.exclude_aborted and aborted[trial_index]:
#             skipped["aborted"] += 1
#             continue

#         if args.exclude_auto_rewarded and auto_rewarded[trial_index]:
#             skipped["auto_rewarded"] += 1
#             continue

#         if args.require_change and not is_change[trial_index]:
#             skipped["not_change"] += 1
#             continue

#         align_time = float(align_times[trial_index])
#         if not np.isfinite(align_time):
#             skipped["bad_align_time"] += 1
#             continue

#         label_name = label_names[trial_index]
#         if label_name in ("", "nan", "None", "null"):
#             skipped["bad_label"] += 1
#             continue

#         if include_labels is not None and label_name not in include_labels:
#             skipped["excluded_label"] += 1
#             continue

#         rows.append({
#             "trial_index": int(trial_index),
#             "start_time": float(start_time[trial_index]),
#             "stop_time": float(stop_time[trial_index]),
#             "align_time": align_time,
#             "align_key": align_key,
#             "initial_image_name": initial_image_name[trial_index],
#             "change_image_name": change_image_name[trial_index],
#             "label_name": label_name,
#             "is_change": bool(is_change[trial_index]),
#             "aborted": bool(aborted[trial_index]),
#             "auto_rewarded": bool(auto_rewarded[trial_index]),
#         })

#     return rows, skipped


def read_stimulus_presentations(session_h5, args):
    table_name, stim = find_image_presentation_table(session_h5, args.stimulus_table)
    n = len(stim["start_time"])
    start_time = stim["start_time"][:].astype(float)
    stop_time = stim["stop_time"][:].astype(float)
    image_name = decode_array(stim["image_name"][:])
    active = stim["active"][:].astype(bool) if "active" in stim else np.ones(n, dtype=bool)
    omitted = np.nan_to_num(stim["omitted"][:].astype(float), nan=1.0).astype(bool) if "omitted" in stim else np.zeros(n, dtype=bool)
    is_change = np.nan_to_num(stim["is_change"][:].astype(float), nan=0.0).astype(bool) if "is_change" in stim else np.zeros(n, dtype=bool)
    trials_id = stim["trials_id"][:].astype(int) if "trials_id" in stim else np.full(n, -1, dtype=int)

    include_labels = set(args.include_labels) if args.include_labels else None
    rows = []
    skipped = {"inactive": 0, "omitted": 0, "bad_time": 0, "bad_label": 0, "excluded_label": 0}

    for i in range(n):
        if args.require_active and not active[i]:
            skipped["inactive"] += 1
            continue
        if args.exclude_omitted and omitted[i]:
            skipped["omitted"] += 1
            continue

        label_name = image_name[i]
        if label_name in ("", "nan", "None", "null", "omitted"):
            skipped["bad_label"] += 1
            continue
        if include_labels is not None and label_name not in include_labels:
            skipped["excluded_label"] += 1
            continue

        align_time = float(start_time[i])
        if not np.isfinite(align_time):
            skipped["bad_time"] += 1
            continue

        rows.append({"presentation_index": int(i), "stimulus_table": table_name, "trial_index": int(trials_id[i]), "start_time": float(start_time[i]), "stop_time": float(stop_time[i]), "align_time": align_time, "align_key": "start_time", "image_name": label_name, "label_name": label_name, "active": bool(active[i]), "omitted": bool(omitted[i]), "is_change": bool(is_change[i])})

    return rows, skipped


def build_label_map(rows, args):
    if args.label_order:
        label_map = {name: idx for idx, name in enumerate(args.label_order)}
        rows = [row for row in rows if row["label_name"] in label_map]
        return label_map, rows

    label_names = sorted(set(row["label_name"] for row in rows))
    label_map = {name: idx for idx, name in enumerate(label_names)}
    return label_map, rows


def limit_rows_for_debug(rows, args):
    if args.max_per_label is None:
        return rows

    rng = np.random.default_rng(args.sample_seed)
    grouped = {}

    for row in rows:
        grouped.setdefault(row["label_name"], []).append(row)

    limited = []
    for label_name, label_rows in sorted(grouped.items()):
        label_rows = list(label_rows)
        rng.shuffle(label_rows)
        limited.extend(label_rows[:args.max_per_label])

    rng.shuffle(limited)
    return limited


def crop_lfp_with_filter_pad(lfp_data, timestamps, center_time, args, fs):
    segment_start = center_time + args.window_start
    segment_stop = segment_start + args.window_seconds

    padded_start = segment_start - args.filter_pad_seconds
    padded_stop = segment_stop + args.filter_pad_seconds

    if padded_start < timestamps[0] or padded_stop > timestamps[-1]:
        return None

    padded_start_idx = int(np.searchsorted(timestamps, padded_start, side="left"))
    expected_padded_samples = int(round((args.window_seconds + 2 * args.filter_pad_seconds) * fs))
    padded_stop_idx = padded_start_idx + expected_padded_samples

    if padded_stop_idx > lfp_data.shape[0]:
        return None

    crop_start = int(round(args.filter_pad_seconds * fs))
    crop_stop = crop_start + int(round(args.window_seconds * fs))

    actual_channels = min(args.n_channels, lfp_data.shape[1])
    padded = np.asarray(
        lfp_data[padded_start_idx:padded_stop_idx, :actual_channels],
        dtype=np.float32,
    )

    if padded.shape[0] < crop_stop:
        return None

    return {
        "padded_lfp": padded,
        "crop_start": crop_start,
        "crop_stop": crop_stop,
        "segment_start": float(segment_start),
        "segment_stop": float(segment_stop),
        "padded_start": float(padded_start),
        "padded_stop": float(padded_stop),
        "lfp_start_idx": int(padded_start_idx + crop_start),
        "lfp_stop_idx": int(padded_start_idx + crop_stop),
    }


def preprocess_lfp_window(padded_lfp, crop_start, crop_stop, fs, args):
    base = common_average_reference(padded_lfp)
    base = notch_filter(base, fs=fs, freq=args.notch_freq, quality_factor=args.notch_quality)

    raw = highpass_filter(base, fs=fs, cutoff=args.raw_highpass, order=args.filter_order)
    raw = lowpass_filter(raw, fs=fs, cutoff=args.raw_lowpass, order=args.filter_order)

    harmonic = bandpass_filter_bank(
        base,
        fs=fs,
        bands=BANDS,
        order=args.filter_order,
        flatten=False,
    )

    raw = raw[crop_start:crop_stop]
    harmonic = harmonic[crop_start:crop_stop]

    raw = pad_or_trim_channels(raw, args.n_channels).float()
    harmonic = pad_or_trim_channels(harmonic, args.n_channels).float()

    return raw, harmonic


def save_sample(save_path, lfp, label, label_name, representation, meta, args):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    item = {
        "lfp": lfp,
        "label": torch.tensor(int(label), dtype=torch.long),
        "label_name": label_name,
        "args": vars(args),
        "meta": {
            **meta,
            "label": int(label),
            "label_name": label_name,
            "representation": representation,
        },
    }

    torch.save(item, save_path)


def process_pair(args):
    session_path = Path(args.session_nwb)
    lfp_path = Path(args.lfp_nwb)
    output_dir = Path(args.output_dir)

    if not session_path.exists():
        raise FileNotFoundError(f"Session NWB not found: {session_path}")

    if not lfp_path.exists():
        raise FileNotFoundError(f"LFP NWB not found: {lfp_path}")

    with h5py.File(session_path, "r") as session_h5, h5py.File(lfp_path, "r") as lfp_h5:
        session_start = read_scalar_string(session_h5, "session_start_time")
        lfp_session_start = read_scalar_string(lfp_h5, "session_start_time")

        subject_id = decode_value(session_h5["general/subject/subject_id"][()])
        session_description = read_scalar_string(session_h5, "session_description")
        session_identifier = read_scalar_string(session_h5, "identifier")

        if args.strict_session_match and session_start != lfp_session_start:
            raise ValueError(
                "Session NWB and LFP NWB do not match.\n"
                f"session_nwb session_start_time: {session_start}\n"
                f"lfp_nwb session_start_time: {lfp_session_start}"
            )

        lfp_group, lfp_path_in_nwb = find_lfp_group(lfp_h5)
        lfp_data = lfp_group["data"]
        lfp_timestamps = lfp_group["timestamps"][:].astype(float)

        fs = estimate_fs(lfp_timestamps)
        probe_id = parse_probe_id(lfp_path)

        # rows, skipped_trials = read_trials(session_h5, args)
        rows, skipped_presentations = read_stimulus_presentations(session_h5, args)
        label_map, rows = build_label_map(rows, args)
        rows = limit_rows_for_debug(rows, args)

        print("=" * 80)
        print("Mouse LFP Processing")
        print("=" * 80)
        print("session_nwb:", session_path)
        print("lfp_nwb:", lfp_path)
        print("subject_id:", subject_id)
        print("session_name:", args.session_name)
        print("session_start_time:", session_start)
        print("session_description:", session_description)
        print("probe_id:", probe_id)
        print("lfp_path_in_nwb:", lfp_path_in_nwb)
        print("lfp_shape:", lfp_data.shape)
        print("lfp_time:", float(lfp_timestamps[0]), "to", float(lfp_timestamps[-1]))
        print("estimated_fs:", fs)
        print("n_channels:", min(args.n_channels, lfp_data.shape[1]), "->", args.n_channels)
        print("label_key:", args.label_key)
        print("label_map:", label_map)
        print("candidate_trials:", len(rows))
        # print("skipped_trials:", skipped_trials)
        print("skipped_presentations:", skipped_presentations)

        saved = {"raw": 0, "harmonic": 0}
        skipped_windows = {
            "outside_lfp_time": 0,
            "filter_failed": 0,
        }

        manifest_rows = []

        for row in rows:
            label_name = row["label_name"]
            label = label_map[label_name]

            cropped = crop_lfp_with_filter_pad(
                lfp_data=lfp_data,
                timestamps=lfp_timestamps,
                center_time=row["align_time"],
                args=args,
                fs=fs,
            )

            if cropped is None:
                skipped_windows["outside_lfp_time"] += 1
                continue

            try:
                raw, harmonic = preprocess_lfp_window(
                    padded_lfp=cropped["padded_lfp"],
                    crop_start=cropped["crop_start"],
                    crop_stop=cropped["crop_stop"],
                    fs=fs,
                    args=args,
                )
            except Exception as exc:
                skipped_windows["filter_failed"] += 1
                print(f"[Skip] trial {row['trial_index']} filter failed: {exc}")
                continue

            # base_name = (
            #     f"{args.session_name}_trial-{row['trial_index']:04d}_"
            #     f"{label_name}.pt"
            # )
            base_name = f"{args.session_name}_presentation-{row['presentation_index']:05d}_{label_name}.pt"

            common_meta = {
                "subject_id": subject_id,
                "session_name": args.session_name,
                "session_identifier": session_identifier,
                "session_start_time": session_start,
                "session_description": session_description,
                "probe_id": probe_id,
                "lfp_path_in_nwb": lfp_path_in_nwb,
                "trial_index": int(row["trial_index"]),
                # "trial_start_time": float(row["start_time"]),
                # "trial_stop_time": float(row["stop_time"]),
                "stimulus_start_time": float(row["start_time"]),
                "stimulus_stop_time": float(row["stop_time"]),
                "align_key": row["align_key"],
                "align_time": float(row["align_time"]),
                "segment_start": cropped["segment_start"],
                "segment_stop": cropped["segment_stop"],
                "padded_start": cropped["padded_start"],
                "padded_stop": cropped["padded_stop"],
                "lfp_start_idx": cropped["lfp_start_idx"],
                "lfp_stop_idx": cropped["lfp_stop_idx"],
                # "initial_image_name": row["initial_image_name"],
                # "change_image_name": row["change_image_name"],
                "is_change": bool(row["is_change"]),
                # "aborted": bool(row["aborted"]),
                # "auto_rewarded": bool(row["auto_rewarded"]),
                "fs": float(fs),
                "window_start": float(args.window_start),
                "window_seconds": float(args.window_seconds),
                "filter_pad_seconds": float(args.filter_pad_seconds),
                "n_channels": int(args.n_channels),
                "label_key": args.label_key,
                "label_map": label_map,
                "preprocess": (
                    "CAR; notch; raw=highpass+lowpass; "
                    "harmonic=Delta/Theta/Alpha/Beta/Low_gamma/High_gamma"
                ),

                "presentation_index": int(row["presentation_index"]),
                "stimulus_table": row["stimulus_table"],
                "image_name": row["image_name"],
                "omitted": bool(row["omitted"]),
                "active": bool(row["active"]),
            }

            if "raw" in args.representations:
                raw_path = output_dir / "raw" / args.session_name / base_name
                save_sample(raw_path, raw, label, label_name, "raw", common_meta, args)
                saved["raw"] += 1

            if "harmonic" in args.representations:
                harmonic_path = output_dir / "harmonic" / args.session_name / base_name
                save_sample(
                    harmonic_path,
                    harmonic,
                    label,
                    label_name,
                    "harmonic",
                    common_meta,
                    args,
                )
                saved["harmonic"] += 1

            manifest_rows.append({
                "trial_index": int(row["trial_index"]),
                "label": int(label),
                "label_name": label_name,
                "align_time": float(row["align_time"]),
                "segment_start": cropped["segment_start"],
                "segment_stop": cropped["segment_stop"],
                "raw_shape": list(raw.shape),
                "harmonic_shape": list(harmonic.shape),
            })

        counts = {}
        for row in manifest_rows:
            counts[row["label_name"]] = counts.get(row["label_name"], 0) + 1

        summary = {
            "session_nwb": str(session_path),
            "lfp_nwb": str(lfp_path),
            "subject_id": subject_id,
            "session_name": args.session_name,
            "session_start_time": session_start,
            "session_description": session_description,
            "probe_id": probe_id,
            "lfp_path_in_nwb": lfp_path_in_nwb,
            "lfp_shape": list(lfp_data.shape),
            "lfp_time_start": float(lfp_timestamps[0]),
            "lfp_time_stop": float(lfp_timestamps[-1]),
            "fs": float(fs),
            "label_key": args.label_key,
            "label_map": label_map,
            "label_counts": counts,
            "saved": saved,
            # "skipped_trials": skipped_trials,
            "skipped_presentations": skipped_presentations,
            "skipped_windows": skipped_windows,
            "manifest": manifest_rows,
        }

        summary_dir = output_dir / "summaries"
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = summary_dir / f"{args.session_name}_summary.json"

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nSaved:")
        print("  raw:", saved["raw"])
        print("  harmonic:", saved["harmonic"])
        print("Skipped windows:", skipped_windows)
        print("Label counts:")
        for name, count in sorted(counts.items()):
            print(f"  {name}: {count}")
        print("Summary:", summary_path)


def build_argparser():
    parser = argparse.ArgumentParser(
        description="Align mouse visual-behavior labels with probe LFP and save raw/harmonic PT files."
    )

    parser.add_argument("--max_per_label", type=int, default=None)
    parser.add_argument("--sample_seed", type=int, default=42)

    parser.add_argument("--session_nwb", type=str, required=True)
    parser.add_argument("--lfp_nwb", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./mouse_stim_pt")
    parser.add_argument("--session_name", type=str, required=True)

    parser.add_argument(
        "--representations",
        nargs="+",
        default=["raw", "harmonic"],
        choices=["raw", "harmonic"],
    )

    # parser.add_argument(
    #     "--label_key",
    #     type=str,
    #     default="change_image_name",
    #     choices=["change_image_name", "initial_image_name"],
    # )

    parser.add_argument("--label_key", type=str, default="image_name", choices=["image_name"])
    parser.add_argument("--stimulus_table", type=str, default=None)
    parser.add_argument("--exclude_omitted", action="store_true", default=True)
    parser.add_argument("--require_active", action="store_true", default=True)
    parser.add_argument("--require_change", action="store_true", default=False)

    parser.add_argument("--include_labels", nargs="*", default=None)
    parser.add_argument("--label_order", nargs="*", default=None)

    # parser.add_argument("--require_change", action="store_true", default=True)
    # parser.add_argument("--exclude_aborted", action="store_true", default=True)
    # parser.add_argument("--exclude_auto_rewarded", action="store_true", default=True)

    parser.add_argument("--window_start", type=float, default=0.0)
    parser.add_argument("--window_seconds", type=float, default=0.5)
    parser.add_argument("--filter_pad_seconds", type=float, default=2.0)

    parser.add_argument("--n_channels", type=int, default=90)
    parser.add_argument("--filter_order", type=int, default=2)
    parser.add_argument("--notch_freq", type=float, default=60.0)
    parser.add_argument("--notch_quality", type=float, default=30.0)
    parser.add_argument("--raw_highpass", type=float, default=0.5)
    parser.add_argument("--raw_lowpass", type=float, default=249.0)

    parser.add_argument("--strict_session_match", action="store_true", default=True)

    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    process_pair(args)



# trial
# 1007
# A
# C
# 1008


# stim
