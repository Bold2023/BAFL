import os
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import find_peaks
from einops import rearrange
from torch.utils.data import Dataset

from bafl.data.preprocessing import (
    common_average_reference,
    notch_filter,
    lowpass_filter,
    highpass_filter,
    bandpass_filter_bank,
    downsample,
    align_signal,
)

class FlintDatasetProcessor:

    def __init__(self, args):
        self.raw_dir = args.raw_dir
        self.output_dir = args.output_dir
        self.delta = args.delta
        self.d_lfp = args.d_lfp
        self.segment_length = args.segment_length
        self.z_score_kinem = args.z_score_kinem
        self.z_score_lfp = args.z_score_lfp
        self.raw_fs = args.raw_fs

        self.crop_after_filter = getattr(args, "crop_after_filter", False)
        self.crop_reach_radius_ratio = getattr(args, "crop_reach_radius_ratio", 0.9)
        self.crop_target_radius_ratio = getattr(args, "crop_target_radius_ratio", 0.22)
        self.crop_start_threshold_ratio = getattr(args, "crop_start_threshold_ratio", 0.2)
        self.crop_peak_prominence_ratio = getattr(args, "crop_peak_prominence_ratio", 0.15)
        self.crop_drift_threshold_ratio = getattr(args, "crop_drift_threshold_ratio", 0.22)
        self.min_crop_steps = getattr(args, "min_crop_steps", 10)
        self.crop_records = None

        self.harmonic_decomp = getattr(args, "harmonic_decomp", False)
        self.include_slow_band = getattr(args, "include_slow_band", False)
        self.slow_cutoff = getattr(args, "slow_cutoff", 0.5)
        self.harmonic_bands = getattr(args, "harmonic_bands", {
            "Delta": (0.5, 4),
            "Theta": (4, 8),
            "Alpha": (8, 12),
            "Beta": (12, 30),
            "Low_gamma": (30, 80),
            "High_gamma": (80, 249),
        })
        self.harmonic_filter_order = getattr(args, "harmonic_filter_order", 2)

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def process_all_sessions(self):
        session_dirs = [
            d for d in sorted(os.listdir(self.raw_dir))
            if os.path.isdir(os.path.join(self.raw_dir, d))
        ]

        if self.crop_after_filter:
            print("Building crop records from full good trials...")
            self.crop_records = self._build_crop_records(session_dirs)
            total_records = sum(len(v) for v in self.crop_records.values())
            print(f"Built crop records for {total_records} trials.")

        for session_dir in session_dirs:
            self.process_session(session_dir)

    def process_all_files(self):
        # Backward-compatible wrapper for older entrypoints.
        self.process_all_sessions()

    def process_session(self, session_dir):
        session_path = os.path.join(self.raw_dir, session_dir)
        trial_files = self._list_trial_files(session_path)

        if not trial_files:
            print(f"[Skip] No trial .mat files found in {session_path}")
            return

        print(f"Processing session: {session_dir} | Trials: {len(trial_files)}")
        session_stats = self._compute_session_stats(session_path, session_dir, trial_files)

        saved_count = 0
        for trial_file in trial_files:
            saved = self._process_single_trial(session_path, session_dir, trial_file, session_stats)
            saved_count += int(saved)

        print(f"[Done] Session {session_dir} | Saved trials: {saved_count}/{len(trial_files)}")

    def _list_trial_files(self, session_path):
        return [
            f for f in sorted(os.listdir(session_path))
            if f.endswith(".mat") and f.startswith("Trial_")
        ]

    def _load_trial_data(self, mat_path):
        data = loadmat(mat_path, struct_as_record=False, squeeze_me=False)

        neuron = data["Neuron"]
        lfp_channels = []
        for idx in range(neuron.shape[0]):
            lfp = neuron[idx, 0].LFP
            if lfp.size == 0:
                continue
            lfp_channels.append(np.asarray(lfp, dtype=np.float32))

        if not lfp_channels:
            raise ValueError("No non-empty LFP channels found.")

        lfp_arr = np.concatenate(lfp_channels, axis=-1)
        time_arr = np.asarray(data["Time"]).reshape(-1)
        vel_arr = np.asarray(data["HandVel"], dtype=np.float32)[:, :2]
        pos_arr = None
        pos_arr = np.asarray(data["HandPos"], dtype=np.float32)[:, :2]

        target = int(np.asarray(data["target"]).reshape(-1)[0]) if "target" in data else None
        crop_info = np.asarray(data["crop_info"]).reshape(-1).tolist() if "crop_info" in data else None

        return {
            "lfp": lfp_arr,
            "time": torch.tensor(time_arr, dtype=torch.float32),
            "vel": torch.tensor(vel_arr, dtype=torch.float32),
            "pos": torch.tensor(pos_arr, dtype=torch.float32) if pos_arr is not None else None,
            "target": target,
            "crop_info": crop_info,
        }

    def _build_crop_records(self, session_dirs):
        valid_pos_list = []

        for session_dir in session_dirs:
            session_path = os.path.join(self.raw_dir, session_dir)
            trial_files = self._list_trial_files(session_path)

            for trial_file in trial_files:
                mat_path = os.path.join(session_path, trial_file)
                try:
                    trial_data = self._load_trial_data(mat_path)
                    pos = trial_data["pos"]
                    if pos is None:
                        continue

                    pos_np = pos.numpy()
                    if len(pos_np) < self.min_crop_steps:
                        continue

                    if not np.isfinite(pos_np).all():
                        continue

                    valid_pos_list.append((session_dir, trial_file, pos_np))

                except Exception as exc:
                    print(f"[Warn] Failed to inspect crop info from {mat_path}: {exc}")

        if not valid_pos_list:
            raise ValueError("No valid HandPos trials found for crop_after_filter.")

        all_starts = np.array([item[2][0] for item in valid_pos_list])
        global_center = np.median(all_starts, axis=0)

        max_dists = [
            np.max(np.linalg.norm(pos_data - global_center, axis=1))
            for _, _, pos_data in valid_pos_list
        ]

        reach_radius = np.median(max_dists) * self.crop_reach_radius_ratio
        target_radius = reach_radius * self.crop_target_radius_ratio
        start_threshold = reach_radius * self.crop_start_threshold_ratio
        drift_threshold = reach_radius * self.crop_drift_threshold_ratio

        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        targets_xy = (
            np.column_stack((np.cos(angles), np.sin(angles))) * reach_radius
            + global_center
        )

        crop_records = {}
        good_count = 0
        bad_count = 0

        for session_dir, trial_file, pos_data in valid_pos_list:
            record = self._compute_crop_record_for_trial(
                pos_data=pos_data,
                global_center=global_center,
                targets_xy=targets_xy,
                target_radius=target_radius,
                start_threshold=start_threshold,
                drift_threshold=drift_threshold,
            )

            if record is None:
                bad_count += 1
                continue

            crop_records.setdefault(session_dir, {})[trial_file] = record
            good_count += 1

        print(
            f"Crop model: center={global_center}, reach_radius={reach_radius:.4f}, "
            f"target_radius={target_radius:.4f}, start_threshold={start_threshold:.4f}"
        )
        print(f"Crop records: kept={good_count}, skipped={bad_count}")

        return crop_records
    
    def _compute_crop_record_for_trial(
        self,
        pos_data,
        global_center,
        targets_xy,
        target_radius,
        start_threshold,
        drift_threshold,
    ):
        dist_from_center = np.linalg.norm(pos_data - global_center, axis=1)

        if len(dist_from_center) < self.min_crop_steps:
            return None

        peak_prominence = np.max(dist_from_center) * self.crop_peak_prominence_ratio
        peaks, _ = find_peaks(dist_from_center, prominence=peak_prominence)

        if len(peaks) > 0:
            first_peak_idx = int(peaks[0])
        else:
            first_peak_idx = int(np.argmax(dist_from_center))

        if first_peak_idx <= 0:
            return None

        pos_outward = pos_data[: first_peak_idx + 1]

        hit_target_id = -1
        cut_point = -1
        min_dist_to_any_target = float("inf")

        for tgt_id, tgt_pos in enumerate(targets_xy):
            dists = np.linalg.norm(pos_outward - tgt_pos, axis=1)
            min_d = np.min(dists)

            if min_d < target_radius and min_d < min_dist_to_any_target:
                min_dist_to_any_target = min_d
                hit_target_id = tgt_id
                cut_point = int(np.argmin(dists))

        if hit_target_id == -1 or cut_point <= 0:
            return None

        dist_to_center = np.linalg.norm(pos_outward[:cut_point] - global_center, axis=1)

        if len(dist_to_center) == 0:
            return None

        start_idx = int(np.argmin(dist_to_center))

        if dist_to_center[start_idx] > start_threshold:
            return None

        if (cut_point - start_idx + 1) < self.min_crop_steps:
            return None

        pos_data_cut = pos_outward[start_idx : cut_point + 1]

        p1 = pos_data_cut[0]
        p2 = targets_xy[hit_target_id]

        x1, y1 = p1
        x2, y2 = p2
        x0 = pos_data_cut[:, 0]
        y0 = pos_data_cut[:, 1]

        line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        if line_length > 1e-5:
            perp_dists = np.abs(
                (x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1)
            ) / line_length

            max_drift = np.max(perp_dists)

            if max_drift > drift_threshold:
                return None

        return {
            "target": int(hit_target_id),
            "start_idx": int(start_idx),
            "end_idx": int(cut_point),
        }

    def _preprocess_trial_signals(self, trial_data):
        lfp_tensor = common_average_reference(trial_data["lfp"])

        lfp_tensor = notch_filter(lfp_tensor, fs=self.raw_fs, freq=60, quality_factor=30)

        target_fs = 1000 / self.delta
        lfp_tensor = lowpass_filter(lfp_tensor, fs=self.raw_fs, cutoff=target_fs / 2)
        # lfp_tensor = highpass_filter(lfp_tensor, fs=self.raw_fs, cutoff=1)

        t_actual = trial_data["time"]
        target_num_steps = int((t_actual[-1] - t_actual[0]) / (self.delta / 1000))
        target_num_steps = max(target_num_steps, 1)

        lfp_tensor, ds_t = downsample(lfp_tensor, t=t_actual, num_samples=target_num_steps)
        vel_tensor = align_signal(trial_data["vel"], t=t_actual, align_t=ds_t)

        lfp_tensor = lfp_tensor[:, :self.d_lfp]
        if lfp_tensor.shape[1] < self.d_lfp:
            pad_channels = self.d_lfp - lfp_tensor.shape[1]
            lfp_tensor = torch.nn.functional.pad(lfp_tensor, (0, pad_channels))

        if not self.include_slow_band:
            lfp_tensor = highpass_filter(
            lfp_tensor,
            fs=target_fs,
            cutoff=self.slow_cutoff,
            order=self.harmonic_filter_order,
        )

        if self.harmonic_decomp:
            lfp_for_bands = lfp_tensor

            band_tensor = bandpass_filter_bank(
                lfp_for_bands,
                fs=target_fs,
                bands=self.harmonic_bands,
                order=self.harmonic_filter_order,
                flatten=False,
            )  # [T, C, 6]

            if self.include_slow_band:
                slow_tensor = lowpass_filter(
                    lfp_for_bands,
                    fs=target_fs,
                    cutoff=self.slow_cutoff,
                    order=self.harmonic_filter_order,
                )  # [T, C]

                lfp_tensor = torch.cat(
                    [slow_tensor.unsqueeze(-1), band_tensor],
                    dim=-1,
                )  # [T, C, 7]
            else:
                lfp_tensor = band_tensor
                
        return lfp_tensor, vel_tensor, ds_t
    
    def _crop_processed_trial(self, trial_data, lfp_tensor, vel_tensor, ds_t, crop_record):
        time = trial_data["time"]

        start_idx = crop_record["start_idx"]
        end_idx = crop_record["end_idx"]

        if start_idx < 0 or end_idx >= len(time) or end_idx <= start_idx:
            raise ValueError(
                f"Invalid crop indices: start={start_idx}, end={end_idx}, time_len={len(time)}"
            )

        start_time = time[start_idx]
        end_time = time[end_idx]

        keep = (ds_t >= start_time) & (ds_t <= end_time)

        if keep.sum() == 0:
            raise ValueError(
                f"Crop produced no processed samples: start_time={start_time}, end_time={end_time}"
            )

        cropped_lfp = lfp_tensor[keep]
        cropped_vel = vel_tensor[keep]
        cropped_t = ds_t[keep]

        crop_meta = {
            "start_idx": int(start_idx),
            "end_idx": int(end_idx),
            "start_time": float(start_time),
            "end_time": float(end_time),
            "processed_steps": int(len(cropped_t)),
            "target": int(crop_record["target"]),
        }

        return cropped_lfp, cropped_vel, cropped_t, crop_meta


    def _compute_session_stats(self, session_path, session_id, trial_files):
        lfp_sum = None
        lfp_sq_sum = None
        vel_sum = torch.zeros(2, dtype=torch.float32)
        vel_sq_sum = torch.zeros(2, dtype=torch.float32)
        total_steps = 0

        for trial_file in trial_files:
            mat_path = os.path.join(session_path, trial_file)
            try:
                trial_data = self._load_trial_data(mat_path)

                lfp_tensor, vel_tensor, ds_t = self._preprocess_trial_signals(trial_data)
                
                if self.crop_after_filter:
                    crop_record = self.crop_records.get(session_id, {}).get(trial_file)
                    if crop_record is None:
                        continue

                    lfp_tensor, vel_tensor, _, _ = self._crop_processed_trial(
                        trial_data=trial_data,
                        lfp_tensor=lfp_tensor,
                        vel_tensor=vel_tensor,
                        ds_t=ds_t,
                        crop_record=crop_record,
                    )

            except Exception as exc:
                print(f"[Warn] Failed to collect stats from {mat_path}: {exc}")
                continue

            if lfp_sum is None:
                lfp_shape = lfp_tensor.shape[1:]
                lfp_sum = torch.zeros(lfp_shape, dtype=torch.float32)
                lfp_sq_sum = torch.zeros(lfp_shape, dtype=torch.float32)

            lfp_sum += lfp_tensor.sum(dim=0)
            lfp_sq_sum += (lfp_tensor ** 2).sum(dim=0)
            vel_sum += vel_tensor.sum(dim=0)
            vel_sq_sum += (vel_tensor ** 2).sum(dim=0)
            total_steps += lfp_tensor.shape[0]

        if total_steps == 0 or lfp_sum is None:
            raise ValueError(f"Unable to compute session statistics for {session_path}")

        lfp_mean = lfp_sum / total_steps
        lfp_var = (lfp_sq_sum / total_steps) - (lfp_mean ** 2)
        vel_mean = vel_sum / total_steps
        vel_var = (vel_sq_sum / total_steps) - (vel_mean ** 2)

        return {
            "lfp_mean": lfp_mean,
            "lfp_std": torch.sqrt(lfp_var.clamp(min=1e-8)),
            "vel_mean": vel_mean,
            "vel_std": torch.sqrt(vel_var.clamp(min=1e-8)),
            "num_steps": total_steps,
        }

    def _process_single_trial(self, session_path, session_id, trial_file, session_stats):
        mat_path = os.path.join(session_path, trial_file)
        print(f"  Processing trial: {mat_path}")

        try:
            trial_data = self._load_trial_data(mat_path)
            lfp_tensor, vel_tensor, ds_t = self._preprocess_trial_signals(trial_data)

            crop_meta = None
            if self.crop_after_filter:
                crop_record = self.crop_records.get(session_id, {}).get(trial_file)
                if crop_record is None:
                    print(f"  [Skip] No crop record for {session_id}/{trial_file}")
                    return False

                lfp_tensor, vel_tensor, ds_t, crop_meta = self._crop_processed_trial(
                    trial_data=trial_data,
                    lfp_tensor=lfp_tensor,
                    vel_tensor=vel_tensor,
                    ds_t=ds_t,
                    crop_record=crop_record,
                )

                trial_data["target"] = crop_record["target"]
                trial_data["crop_info"] = [crop_record["start_idx"], crop_record["end_idx"]]

        except Exception as exc:
            print(f"  [Skip] Failed to load/process {mat_path}: {exc}")
            return False

        if self.z_score_lfp:
            lfp_tensor = (lfp_tensor - session_stats["lfp_mean"]) / session_stats["lfp_std"].clamp(min=1e-8)
        if self.z_score_kinem:
            vel_tensor = (vel_tensor - session_stats["vel_mean"]) / session_stats["vel_std"].clamp(min=1e-8)

        num_steps_in_seg = int(self.segment_length / self.delta)
        if num_steps_in_seg <= 0:
            raise ValueError("segment_length / delta must be >= 1")

        num_discard = len(lfp_tensor) % num_steps_in_seg
        usable_steps = len(lfp_tensor) - num_discard

        if usable_steps == 0:
            print(f"  [Skip] {trial_file} has fewer than one full segment.")
            return False

        # seg_lfp = rearrange(lfp_tensor[:usable_steps], "(b t) n -> b t n", t=num_steps_in_seg)
        if lfp_tensor.ndim == 2:
            seg_lfp = rearrange(lfp_tensor[:usable_steps], "(b t) n -> b t n", t=num_steps_in_seg)
        else:
            seg_lfp = rearrange(lfp_tensor[:usable_steps], "(b t) c f -> b t c f", t=num_steps_in_seg)

        seg_vel = rearrange(vel_tensor[:usable_steps], "(b t) n -> b t n", t=num_steps_in_seg)


        # final_lfp, final_vel, dropped = remove_outliers_tukey(seg_lfp, seg_vel)
        final_lfp = seg_lfp
        final_vel = seg_vel
        dropped = 0

        if len(final_lfp) == 0:
            print(f"  [Skip] {trial_file} has no segments after outlier removal.")
            return False

        trial_name = os.path.splitext(trial_file)[0]

        session_group = session_id.split("_")[0]
        session_dir = session_id

        save_dir = os.path.join(self.output_dir, session_group, session_dir)
        os.makedirs(save_dir, exist_ok=True)

        save_name = f"MonkeyC_{session_id}_{trial_name}.pt"
        torch.save({
            "lfp": final_lfp,
            "kinem": final_vel,
            "args": vars(self),
            "meta": {
                "session_id": session_id,
                "trial_name": trial_name,
                "target": trial_data["target"],
                "crop_info": trial_data["crop_info"],
                "crop_after_filter": self.crop_after_filter,
                "crop_meta": crop_meta,
                "normalization_scope": ("session" if (self.z_score_lfp or self.z_score_kinem) else "none"),
                "harmonic_decomp": self.harmonic_decomp,
                "harmonic_bands": (
                    {
                        **({"Slow": (0.0, self.slow_cutoff)} if self.include_slow_band else {}),
                        **self.harmonic_bands,
                    }
                    if self.harmonic_decomp
                    else None
                ),
                "session_stats": {
                    "lfp_mean": session_stats["lfp_mean"],
                    "lfp_std": session_stats["lfp_std"],
                    "vel_mean": session_stats["vel_mean"],
                    "vel_std": session_stats["vel_std"],
                    "num_steps": session_stats["num_steps"],
                }
            }
        }, os.path.join(save_dir, save_name))
        print(f"  [Done] Saved {save_name} | Segments: {len(final_lfp)} (Dropped: {dropped})")
        return True


class LFPVelocityDataset(Dataset):
    
    def __init__(self, data_dir=None, label_mean_timestep=False, pt_files=None):
        self.data_dir = data_dir
        self.label_mean_timestep = label_mean_timestep

        self.segments = []
        self.labels = []

        if pt_files is None:
            pt_files = []
            for root, _, files in os.walk(data_dir):
                for f in files:
                    if f.endswith(".pt"):
                        pt_files.append(os.path.join(root, f))

        pt_files = sorted(pt_files)
        self.pt_files = pt_files

        for fpath in pt_files:
            data = torch.load(fpath, map_location='cpu', weights_only=True)

            lfp = data['lfp']       # [num_seg, T, C]
            kinem = data['kinem']   # [num_seg, T, 2]

            self.segments.append(lfp)
            self.labels.append(kinem)

        self.x = torch.cat(self.segments, dim=0)
        self.y = torch.cat(self.labels, dim=0)

        print("Loaded dataset")
        print(f"  Trial files: {len(self.pt_files)}")
        print(f"  Total segments: {len(self.x)}")
        print(f"  LFP shape: {self.x.shape}")
        print(f"  Velocity shape: {self.y.shape}")

    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        x = self.x[idx]  # [T, C]
        if x.ndim == 2:
            # [T, C] -> [1, T, C]
            x = rearrange(x, "t c -> 1 t c")
        else:
            # [T, C, F] -> [F, T, C]
            x = rearrange(x, "t c f -> f t c")
        y = self.y[idx]  # [T, 2]
        
        if self.label_mean_timestep:
            # y = y[-1]
            y = y.mean(dim=0)
        
        return x, y
    

    def compute_normalization_stats(self, normalize_x=True, normalize_y=True):
        stats = {}

        if normalize_x:
            if self.x.ndim == 3:
                # raw: [N, T, C] -> per-channel stats
                reduce_dims = (0, 1)
            elif self.x.ndim == 4:
                # harmonic: [N, T, C, F] -> per channel-band stats
                reduce_dims = (0, 1)
            else:
                raise ValueError(f"Unsupported x shape: {self.x.shape}")

            stats["x_mean"] = self.x.mean(dim=reduce_dims, keepdim=True)
            stats["x_std"] = self.x.std(dim=reduce_dims, keepdim=True).clamp(min=1e-6)

        if normalize_y:
            if self.label_mean_timestep:
                y_for_stats = self.y.mean(dim=1)  # [N, 2]
                stats["y_mean"] = y_for_stats.mean(dim=0).view(1, 1, -1)
                stats["y_std"] = y_for_stats.std(dim=0).view(1, 1, -1).clamp(min=1e-6)
            else:
                stats["y_mean"] = self.y.mean(dim=(0, 1), keepdim=True)
                stats["y_std"] = self.y.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
        
        return stats


    def apply_normalization(self, stats, normalize_x=True, normalize_y=True):
        if normalize_x:
            self.x = (self.x - stats["x_mean"]) / (stats["x_std"] + 1e-8)

        if normalize_y:
            self.y = (self.y - stats["y_mean"]) / (stats["y_std"] + 1e-8)
