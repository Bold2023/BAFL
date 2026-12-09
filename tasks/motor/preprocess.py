import argparse

from tasks.motor.dataset import FlintDatasetProcessor


def get_args():
    parser = argparse.ArgumentParser(description="LFP Wave2Vector Preprocessing Pipeline")

    parser.add_argument("--raw_dir", type=str, default="./Flint_2012_Good_Trials", help="Root directory containing session subdirectories with Trial_*.mat files")
    parser.add_argument("--output_dir", type=str, default="./processed_flint_data", help="Directory for processed .pt files")

    parser.add_argument("--delta", type=float, default=1.0, help="Target timestep in ms")
    parser.add_argument("--raw_fs", type=float, default=2000.0, help="Raw Flint sampling rate in Hz")
    parser.add_argument("--d_lfp", type=int, default=96, help="Number of LFP channels to keep")
    parser.add_argument("--segment_length", type=float, default=100.0, help="Segment length in ms")

    parser.add_argument("--harmonic_decomp", action="store_true", default=False, help="Apply frequency-band decomposition before segmenting trials into bins")
    parser.add_argument("--harmonic_filter_order", type=int, default=2, help="Butterworth filter order for harmonic/frequency-band decomposition")

    parser.add_argument("--z_score_kinem", action="store_true", default=False, help="Apply z-score to kinematics")
    parser.add_argument("--z_score_lfp", action="store_true", default=False, help="Apply z-score to LFP")
    parser.add_argument("--slow_cutoff", type=float, default=0.5, help="High-pass filter cutoff frequency for the 'Slow' band (if harmonic_decomp is enabled)")

    parser.add_argument("--include_slow_band", action="store_true", default=False, help="Add a low-frequency Slow band before harmonic bands")

    parser.add_argument("--crop_after_filter", action="store_true", default=True, help="Compute movement crop on good trials, but crop after full-trial LFP preprocessing")

    parser.add_argument("--crop_reach_radius_ratio", type=float, default=0.9, help="Scale median max reach distance to estimate target ring radius")
    parser.add_argument("--crop_target_radius_ratio", type=float, default=0.22, help="Target hit radius as a ratio of reach radius")
    parser.add_argument("--crop_start_threshold_ratio", type=float, default=0.2, help="Allowed start distance from global center as a ratio of reach radius")
    parser.add_argument("--crop_peak_prominence_ratio", type=float, default=0.15, help="Prominence ratio for finding first outward movement peak")
    parser.add_argument("--crop_drift_threshold_ratio", type=float, default=0.22)
    parser.add_argument("--min_crop_steps", type=int, default=10, help="Minimum number of original kinematic samples in a cropped movement")


    return parser.parse_args()


def main():
    args = get_args()

    print("=" * 30)
    print(" preprocessing")
    print("=" * 30)
    print(
        "Settings:\n"
        f"  raw_dir: {args.raw_dir}\n"
        f"  output_dir: {args.output_dir}\n"
        f"  delta: {args.delta}ms\n"
        f"  segment_length: {args.segment_length}ms\n"
        f"  d_lfp: {args.d_lfp}"
    )

    processor = FlintDatasetProcessor(args)
    processor.process_all_sessions()


if __name__ == "__main__":
    main()
