import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, iirnotch, resample

def notch_filter(data, fs, freq=60, quality_factor=30):

    filtered_data = data
    nyquist = fs / 2

    harmonic_freq = freq

    while harmonic_freq < nyquist:
        b, a = iirnotch(harmonic_freq, quality_factor, fs)
        filtered_data = filtfilt(b, a, filtered_data, axis=0)
        harmonic_freq += freq

    if not isinstance(filtered_data, torch.Tensor):
        filtered_data = torch.tensor(filtered_data.copy(), dtype=torch.float32)
    return filtered_data


def highpass_filter(data, fs, cutoff=1, order=2):
    b, a = butter(order, cutoff / (fs / 2), btype="highpass")
    filtered_data = filtfilt(b, a, data, axis=0)
    return torch.tensor(filtered_data.copy(), dtype=torch.float32)


def lowpass_filter(data, fs, cutoff=40, order=2):
    b, a = butter(order, cutoff / (fs / 2), btype="lowpass")
    filtered_data = filtfilt(b, a, data, axis=0)
    return torch.tensor(filtered_data.copy(), dtype=torch.float32)


def bandpass_filter_bank(data, fs, bands, order=2, flatten=True):
    """
    Split continuous LFP into band-limited components before segmentation.

    Args:
        data: [T, C] array/tensor.
        fs: Sampling rate in Hz.
        bands: dict/list of (name, low_hz, high_hz).
        order: Butterworth filter order.
        flatten: If True returns [T, C * num_bands], otherwise [T, C, num_bands].
    """
    if isinstance(data, torch.Tensor):
        data_np = data.detach().cpu().numpy()
    else:
        data_np = np.asarray(data)

    nyquist = fs / 2
    filtered_bands = []

    if isinstance(bands, dict):
        band_items = [(name, edges[0], edges[1]) for name, edges in bands.items()]
    else:
        band_items = bands

    for item in band_items:
        if len(item) == 3:
            _, low_hz, high_hz = item
        elif len(item) == 2:
            low_hz, high_hz = item
        else:
            raise ValueError(f"Band entries must be (low, high) or (name, low, high), got: {item}")

        if low_hz <= 0 or high_hz >= nyquist:
            raise ValueError(
                f"Invalid band ({low_hz}, {high_hz}) for fs={fs}. "
                f"Band edges must be inside (0, {nyquist})."
            )

        b, a = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass")
        filtered = filtfilt(b, a, data_np, axis=0)
        filtered_bands.append(filtered)

    band_data = np.stack(filtered_bands, axis=-1)  # [T, C, B]
    if flatten:
        t, c, b = band_data.shape
        band_data = band_data.reshape(t, c * b)

    return torch.tensor(band_data.copy(), dtype=torch.float32)


def common_average_reference(data):

    if isinstance(data, torch.Tensor):
        data = data.numpy()

    data_car = data - np.mean(data, axis=1, keepdims=True)
    return torch.tensor(data_car.copy(), dtype=torch.float32)


def downsample(data, original_fs=None, target_fs=None, t=None, num_samples=None):

    if num_samples is None:
        if original_fs is None or target_fs is None:
            raise ValueError("'num_samples' is None, and 'original_fs' or 'target_fs' is None, cannot do downsampling.")
        if target_fs > original_fs:
            raise ValueError("Target sampling rate must be less than or equal to the original sampling rate.")
        
        num_samples = int(len(data) * target_fs / original_fs)

    ds_data = resample(data, num_samples)

    if not isinstance(ds_data, torch.Tensor):
        ds_data = torch.tensor(ds_data.copy(), dtype=torch.float32)

    if t is not None:
        t0, tend = t[0], t[-1]
        ds_t = torch.linspace(t0, tend, ds_data.shape[0])
        return ds_data, ds_t
    else:
        return ds_data, None
    

def align_signal(data, t, align_t):

    b = None
    if len(data.shape) == 3:
        t_, c, b = data.shape
        data = data.reshape(t_, -1)
    else:
        t_, c = data.shape

    d = data.shape[-1]
    aligned_data = []

    for i in range(d):
        interpolator = interp1d(t, data[:, i], kind="linear", fill_value="extrapolate")
        aligned_data.append(interpolator(align_t))
        
    aligned_data = np.stack(aligned_data, axis=-1)
    aligned_data = torch.tensor(aligned_data.copy(), dtype=torch.float32)

    if b is not None:
        aligned_data = aligned_data.reshape(-1, c, b)
        
    return aligned_data


def remove_outliers_tukey(segmented_lfp, segmented_vel):

    vel_stds = segmented_vel.std(dim=[1, 2]).numpy()
    q75, q25 = np.percentile(vel_stds, [75, 25])
    threshold = q75 + 1.5 * (q75 - q25)

    keep_inds = vel_stds <= threshold
    return segmented_lfp[keep_inds], segmented_vel[keep_inds], sum(~keep_inds)

