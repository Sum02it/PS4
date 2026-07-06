import numpy as np
from scipy import signal
from scipy.ndimage import median_filter


def apply_hamming_window(samples, window_size=1024, overlap_pct=0.75):
    """
    Segment complex samples into overlapping Hamming-windowed frames.
    """
    if samples is None or len(samples) == 0:
        return [], []
    hop_size = max(1, int(window_size * (1.0 - overlap_pct)))
    if window_size <= 0 or hop_size <= 0 or window_size > len(samples):
        return [], []
    ham = np.hamming(window_size)
    num_segments = (len(samples) - window_size) // hop_size + 1
    segments = []
    window_times = []
    for i in range(num_segments):
        start = i * hop_size
        end = start + window_size
        if end > len(samples):
            break
        seg = samples[start:end] * ham
        segments.append(seg)
        window_times.append(start + window_size // 2)
    return segments, window_times


def compute_welch_psd(samples, fs=25e6, nperseg=1024, overlap=0.75):
    """
    Compute PSD via Welch's method for complex baseband samples.
    Returns centered frequency bins (Hz) and PSD (dBm/Hz).
    """
    if samples is None or len(samples) == 0:
        return np.array([]), np.array([])
    noverlap = int(nperseg * overlap)
    noverlap = min(noverlap, nperseg - 1) if nperseg > 1 else 0
    freqs, psd = signal.welch(
        samples,
        fs=fs,
        window='hamming',
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        return_onesided=False,
        scaling='density'
    )
    psd_dbm = 10.0 * np.log10(psd + 1e-20) + 30.0
    return np.fft.fftshift(freqs), np.fft.fftshift(psd_dbm)


def remove_noise_floor(psd, method='median', filter_width=100):
    """
    Baseline removal using wide-kernel median filtering.
    Returns baseline-subtracted PSD (>=0) and the baseline estimate.
    """
    if psd is None or len(psd) == 0:
        return np.array([]), np.array([])
    if method == 'median':
        baseline = median_filter(psd, size=max(3, int(filter_width)), mode='reflect')
    else:
        baseline = median_filter(psd, size=max(3, int(filter_width)), mode='reflect')
    psd_clean = psd - baseline
    psd_clean = np.maximum(psd_clean, 0.0)
    return psd_clean, baseline


