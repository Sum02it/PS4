"""
Waveform generation and path loss calculations for interferers.
"""
import math
import random
from typing import Tuple

import numpy as np

from config import SPECTROGRAM_FS


def path_loss_db(freq_mhz: float, dist_m: float) -> float:
    """Calculate path loss in dB for given frequency and distance."""
    if dist_m < 1.0:
        dist_m = 1.0
    fspl_1m = 20.0 * math.log10(freq_mhz) - 27.55
    n = 3.0
    pl = fspl_1m + 10.0 * n * math.log10(dist_m)
    shadow = random.gauss(0, 6.0)
    return pl + shadow


def path_loss_rssi(tx_power_dbm: float, freq_mhz: float, distance_m: float) -> float:
    """Calculate received signal strength (RSSI) in dBm."""
    if distance_m < 1.0:
        distance_m = 1.0
    fspl_1m = 20.0 * math.log10(freq_mhz) - 27.55
    n = 3.0
    pl = fspl_1m + 10.0 * n * math.log10(distance_m)
    shadow = random.gauss(0, 6.0)
    return tx_power_dbm - (pl + shadow)


def generate_band_limited_noise(center_freq_mhz: float, bandwidth_mhz: float, power_dbm: float,
                                duration_s: float, fs: float = SPECTROGRAM_FS) -> np.ndarray:
    """
    Generate band-limited noise (time-domain) centered at center_freq_mhz.
    NB: center_freq_mhz used only to tag name; we simulate a baseband-limited noise sequence
    scaled to approximate received power (linear scale).
    """
    n_samples = max(64, int(duration_s * fs))
    # base Gaussian noise
    x = np.random.normal(0, 1.0, n_samples)
    # band-pass via FFT shaping: keep central fraction proportional to bandwidth / fs
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n_samples, 1.0 / fs)
    # define passband fraction (use relative positions)
    bw_frac = min(0.45, (bandwidth_mhz * 1e6) / fs)
    # center at mid-frequency index
    center_idx = len(freqs) // 2
    half_bins = int(len(freqs) * bw_frac / 2.0)
    mask = np.zeros_like(X, dtype=bool)
    lo = max(0, center_idx - half_bins)
    hi = min(len(freqs) - 1, center_idx + half_bins)
    mask[lo:hi+1] = True
    X_filtered = X * mask
    y = np.fft.irfft(X_filtered, n=n_samples)
    # scale to approximate linear power. Convert dBm to linear (mW) then scale
    mW = 10 ** (power_dbm / 10.0)
    # normalize energy to desired power (rough)
    y = y / (np.std(y) + 1e-12)
    y = y * math.sqrt(mW)
    return y

