import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from einops import rearrange

from bafl.data.preprocessing import common_average_reference, notch_filter, highpass_filter, lowpass_filter, bandpass_filter_bank


BANDS = {"Delta": (0.5, 4), "Theta": (4, 8), "Alpha": (8, 12), "Beta": (12, 30), "Low_gamma": (30, 80), "High_gamma": (80, 249)}
CLASS_NAMES = ["novel", "familiar"]


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def decode_value(x):
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def get_subject_id(nwb_path):
    match = re.search(r"(sub-[A-Za-z0-9]+)", str(nwb_path))
    if match is None:
        raise ValueError(f"Cannot parse subject id from {nwb_path}")
    return match.group(1)


def get_session_id(nwb_path):
    return Path(nwb_path).stem.replace("_behavior+ecephys", "")


def list_nwb_files(nwb_dir):
    nwb_dir = Path(nwb_dir)
    files = sorted(nwb_dir.glob("*.nwb")) + sorted(nwb_dir.glob("sub-*/*.nwb"))
    if not files:
        raise FileNotFoundError(f"No NWB files found in {nwb_dir}")
    return files


def label_from_stimulus(stimulus_file):
    if stimulus_file.startswith("old"):
        return 1
    if stimulus_file.startswith("new"):
        return 0
    return None


def read_trial_table(h5):
    trials = h5["intervals/trials"]
    start_time = trials["start_time"][:].astype(float)
    stop_time = trials["stop_time"][:].astype(float)
    stim_phase = [decode_value(x) for x in trials["stim_phase"][:]]
    stimulus_file = [decode_value(x) for x in trials["stimulus_file"][:]]
    response_time = trials["response_time"][:].astype(float) if "response_time" in trials else np.full_like(start_time, np.nan, dtype=float)
    response_correct = trials["response_correct"][:].astype(float) if "response_correct" in trials else np.full_like(start_time, np.nan, dtype=float)
    actual_response = [decode_value(x) for x in trials["actual_response"][:]] if "actual_response" in trials else ["nan"] * len(start_time)
    return start_time, stop_time, stim_phase, stimulus_file, response_time, response_correct, actual_response


def read_lfp_metadata(h5, series_key):
    series_path = f"processing/ecephys/{series_key}/ElectricalSeries"
    if series_path not in h5:
        raise KeyError(f"{series_path} not found")
    series = h5[series_path]
    data = series["data"]
    fs = float(series["starting_time"].attrs["rate"])
    starting_time = float(series["starting_time"][()])
    return data, fs, starting_time


def pad_channels(x, n_channels):
    if x.shape[1] == n_channels:
        return x
    if x.shape[1] > n_channels:
        return x[:, :n_channels]
    pad_shape = list(x.shape)
    pad_shape[1] = n_channels - x.shape[1]
    pad = torch.zeros(*pad_shape, dtype=x.dtype)
    return torch.cat([x, pad], dim=1)


def crop_full_trial_with_filter_pad(data, fs, starting_time, trial_start, trial_stop, filter_pad_seconds, lfp_padding_seconds, n_channels):
    signal_time_zero = starting_time - lfp_padding_seconds
    trial_start_idx = int(round((trial_start - signal_time_zero) * fs))
    trial_stop_idx = int(round((trial_stop - signal_time_zero) * fs))
    pad_samples = int(round(filter_pad_seconds * fs))
    segment_start_idx = max(0, trial_start_idx - pad_samples)
    segment_stop_idx = min(data.shape[0], trial_stop_idx + pad_samples)
    crop_start = trial_start_idx - segment_start_idx
    crop_stop = trial_stop_idx - segment_start_idx
    if crop_start < 0 or crop_stop <= crop_start or crop_stop > (segment_stop_idx - segment_start_idx):
        return None
    actual_channels = min(n_channels, data.shape[1])
    segment = np.asarray(data[segment_start_idx:segment_stop_idx, :actual_channels], dtype=np.float32)
    return segment, crop_start, crop_stop, float(crop_start / fs), float((segment.shape[0] - crop_stop) / fs)


def preprocess_full_trial(segment, crop_start, crop_stop, fs, n_channels, filter_order):
    base = common_average_reference(segment)
    base = notch_filter(base, fs=fs, freq=60, quality_factor=30)
    raw = highpass_filter(base, fs=fs, cutoff=0.5, order=filter_order)
    raw = lowpass_filter(raw, fs=fs, cutoff=249, order=filter_order)
    harmonic = bandpass_filter_bank(base, fs=fs, bands=BANDS, order=filter_order, flatten=False)
    raw = pad_channels(raw[crop_start:crop_stop], n_channels).float()
    harmonic = pad_channels(harmonic[crop_start:crop_stop], n_channels).float()
    return raw, harmonic


def save_trial(save_path, lfp, label, subject_id, session_id, trial_index, stimulus_file, representation, series_key, fs, trial_start, trial_stop, response_time, response_correct, actual_response, actual_left_pad, actual_right_pad, args):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"lfp": lfp, 
         "label": torch.tensor(int(label), dtype=torch.long), 
         "args": vars(args), 
         "meta": {"subject_id": subject_id, 
                  "session_id": session_id, 
                  "trial_index": int(trial_index), 
                  "stimulus_file": stimulus_file, 
                  "label": int(label), 
                  "label_name": CLASS_NAMES[int(label)], 
                  "representation": representation, 
                  "series_key": series_key, 
                  "fs": float(fs), 
                  "trial_start": float(trial_start), 
                  "trial_stop": float(trial_stop), 
                  "trial_seconds": float(trial_stop - trial_start), 
                  "response_time": float(response_time), 
                  "response_correct": float(response_correct), 
                  "actual_response": actual_response, 
                  "filter_pad_seconds": float(args.filter_pad_seconds), 
                  "actual_left_pad_seconds": float(actual_left_pad), 
                  "actual_right_pad_seconds": float(actual_right_pad), 
                  "n_channels": int(args.n_channels), 
                  "label_rule": "old*.png -> familiar=1; new*.png -> novel=0"}}, save_path)


def process_nwb_file(nwb_path, args):
    subject_id = get_subject_id(nwb_path)
    session_id = get_session_id(nwb_path)
    saved = {"raw": 0, "harmonic": 0}
    skipped = 0

    with h5py.File(nwb_path, "r") as h5:
        data, fs, starting_time = read_lfp_metadata(h5, args.series_key)
        start_time, stop_time, stim_phase, stimulus_file, response_time, response_correct, actual_response = read_trial_table(h5)

        for trial_index, (trial_start, trial_stop, phase, stim_file, rt, correct, response) in enumerate(zip(start_time, stop_time, stim_phase, stimulus_file, response_time, response_correct, actual_response)):
            if phase != "recognition":
                continue
            label = label_from_stimulus(stim_file)
            if label is None or (trial_stop - trial_start) < args.min_trial_seconds:
                skipped += 1
                continue
            cropped = crop_full_trial_with_filter_pad(data, fs, starting_time, trial_start, trial_stop, args.filter_pad_seconds, args.lfp_padding_seconds, args.n_channels)
            if cropped is None:
                skipped += 1
                print(f"[Skip] {session_id} trial {trial_index}: cannot crop full trial")
                continue
            segment, crop_start, crop_stop, actual_left_pad, actual_right_pad = cropped
            raw, harmonic = preprocess_full_trial(segment, crop_start, crop_stop, fs, args.n_channels, args.filter_order)
            base_name = f"{session_id}_recognition_{trial_index:03d}_{CLASS_NAMES[int(label)]}.pt"
            save_trial(Path(args.output_dir) / "raw" / subject_id / base_name, raw, label, subject_id, session_id, trial_index, stim_file, "raw", args.series_key, fs, trial_start, trial_stop, rt, correct, response, actual_left_pad, actual_right_pad, args)
            save_trial(Path(args.output_dir) / "harmonic" / subject_id / base_name, harmonic, label, subject_id, session_id, trial_index, stim_file, "harmonic", args.series_key, fs, trial_start, trial_stop, rt, correct, response, actual_left_pad, actual_right_pad, args)
            saved["raw"] += 1
            saved["harmonic"] += 1

    print(f"{session_id}: saved raw={saved['raw']}, harmonic={saved['harmonic']}, skipped={skipped}")


def process_all(args):
    nwb_files = list_nwb_files(args.nwb_dir)
    print(f"Found {len(nwb_files)} NWB files")
    for nwb_path in nwb_files:
        print(f"Processing {nwb_path}")
        process_nwb_file(nwb_path, args)
    print(f"Saved processed files to {args.output_dir}")


def list_trial_files(data_dir, representation, subjects=None):
    rep_dir = Path(data_dir) / representation
    if subjects is None:
        files = sorted(rep_dir.glob("sub-*/*.pt"))
    else:
        files = []
        for subject in subjects:
            files.extend(sorted((rep_dir / subject).glob("*.pt")))
    if not files:
        raise FileNotFoundError(f"No .pt files found under {rep_dir}")
    return files


def load_trial_file(pt_file):
    data = safe_torch_load(pt_file, map_location="cpu")
    return data["lfp"].float(), data["label"].long().view(()), data["meta"]


def get_model_shape_from_file(pt_file):
    x, _, _ = load_trial_file(pt_file)
    if x.ndim == 2:
        return int(x.shape[1]), 1
    if x.ndim == 3:
        return int(x.shape[1]), int(x.shape[2])
    raise ValueError(f"Unsupported lfp shape: {x.shape}")


def make_segment_starts(num_steps, segment_samples, stride_samples):
    if num_steps < segment_samples:
        return []
    starts = list(range(0, num_steps - segment_samples + 1, stride_samples))
    if not starts:
        starts = [0]
    return starts


def get_analysis_bounds(x, meta, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
    if alignment == "full_trial":
        return 0, int(x.shape[0])
    if alignment != "response":
        raise ValueError(f"Unknown alignment: {alignment}")
    fs = float(meta["fs"])
    response_time = float(meta["response_time"])
    trial_start = float(meta["trial_start"])
    if not np.isfinite(response_time) or not np.isfinite(trial_start):
        return None
    response_idx = int(round((response_time - trial_start) * fs))
    if abs(response_idx - x.shape[0]) <= 2:
        response_idx = int(x.shape[0])
    response_idx = min(max(response_idx, 0), int(x.shape[0]))
    window_start = response_idx + int(round(response_window_start * fs))
    window_stop = response_idx + int(round(response_window_end * fs))
    if window_start < 0 or window_stop > x.shape[0] or window_stop <= window_start:
        return None
    return window_start, window_stop


def make_aligned_segment_starts(x, meta, segment_samples, stride_samples, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
    bounds = get_analysis_bounds(x, meta, alignment, response_window_start, response_window_end)
    if bounds is None:
        return []
    window_start, window_stop = bounds
    relative_starts = make_segment_starts(window_stop - window_start, segment_samples, stride_samples)
    return [window_start + start for start in relative_starts]


def normalize_lfp(x, stats):
    if stats is None:
        return x
    mean = stats["mean"].to(x.device)
    std = stats["std"].to(x.device)
    return (x - mean) / std.clamp(min=1e-6)


def lfp_to_model_input(x):
    if x.ndim == 2:
        return rearrange(x, "t c -> 1 t c")
    if x.ndim == 3:
        return rearrange(x, "t c f -> f t c")
    raise ValueError(f"Unsupported lfp shape: {x.shape}")


def compute_normalization_stats(pt_files, segment_samples, stride_samples, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
    total_steps = 0
    x_sum = None
    x_sq_sum = None
    for pt_file in pt_files:
        x, _, meta = load_trial_file(pt_file)
        starts = make_aligned_segment_starts(x, meta, segment_samples, stride_samples, alignment, response_window_start, response_window_end)
        for start in starts:
            seg = x[start:start + segment_samples]
            if x_sum is None:
                x_sum = torch.zeros(seg.shape[1:], dtype=torch.float64)
                x_sq_sum = torch.zeros(seg.shape[1:], dtype=torch.float64)
            seg64 = seg.double()
            x_sum += seg64.sum(dim=0)
            x_sq_sum += (seg64 ** 2).sum(dim=0)
            total_steps += seg.shape[0]
    if total_steps == 0 or x_sum is None:
        raise ValueError("No valid segments found for normalization")
    mean = (x_sum / total_steps).float()
    var = (x_sq_sum / total_steps - mean.double() ** 2).clamp(min=1e-8)
    return {"mean": mean, "std": torch.sqrt(var).float(), "total_steps": int(total_steps)}


class HumanRandomSegmentDataset(Dataset):
    def __init__(self, pt_files, segment_samples, samples_per_trial=1, stats=None, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
        self.segment_samples = int(segment_samples)
        self.samples_per_trial = int(samples_per_trial)
        self.stats = stats
        self.valid_trials = []
        for pt_file in pt_files:
            x, _, meta = load_trial_file(pt_file)
            bounds = get_analysis_bounds(x, meta, alignment, response_window_start, response_window_end)
            if bounds is not None and bounds[1] - bounds[0] >= self.segment_samples:
                self.valid_trials.append((pt_file, bounds[0], bounds[1]))
        if not self.valid_trials:
            raise ValueError("No valid trial files for requested response window")

    def __len__(self):
        return len(self.valid_trials) * self.samples_per_trial

    def __getitem__(self, idx):
        pt_file, window_start, window_stop = self.valid_trials[idx % len(self.valid_trials)]
        x, y, _ = load_trial_file(pt_file)
        max_start = window_stop - self.segment_samples
        start = window_start if max_start <= window_start else torch.randint(window_start, max_start + 1, (1,)).item()
        seg = normalize_lfp(x[start:start + self.segment_samples], self.stats)
        return lfp_to_model_input(seg), y


def load_all_segments_for_trial(pt_file, segment_samples, stride_samples, stats=None, alignment="full_trial", response_window_start=-1.2, response_window_end=-0.2):
    x, y, meta = load_trial_file(pt_file)
    starts = make_aligned_segment_starts(x, meta, segment_samples, stride_samples, alignment, response_window_start, response_window_end)
    if not starts:
        return None, y, meta
    segments = [lfp_to_model_input(normalize_lfp(x[start:start + segment_samples], stats)) for start in starts]
    return torch.stack(segments, dim=0), y, meta


def main():
    parser = argparse.ArgumentParser(description="Preprocess human DANDI 000623 recognition trials into variable-length raw/harmonic PT files")
    parser.add_argument("--nwb_dir", type=str, default="./human")
    parser.add_argument("--output_dir", type=str, default="./human_trial_pt")
    parser.add_argument("--series_key", type=str, default="LFP_macro", choices=["LFP_macro", "LFP_micro"])
    parser.add_argument("--n_channels", type=int, default=80)
    parser.add_argument("--filter_pad_seconds", type=float, default=2.0)
    parser.add_argument("--lfp_padding_seconds", type=float, default=10.0)
    parser.add_argument("--filter_order", type=int, default=2)
    parser.add_argument("--min_trial_seconds", type=float, default=1.0)
    args = parser.parse_args()
    process_all(args)


if __name__ == "__main__":
    main()
