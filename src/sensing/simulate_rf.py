import numpy as np
from scipy import signal
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from waveforms import path_loss_db
from config import SPECTROGRAM_FS


def generate_wifi_signal(duration_s, bandwidth_mhz=20, power_dbm=-40, duty_cycle=0.7, fs=25e6):
    """
    Generate WiFi OFDM-like wideband signal (complex baseband).
    """
    num_samples = int(duration_s * fs)
    if num_samples <= 0:
        return np.zeros(0, dtype=complex)

    # Wideband complex Gaussian noise
    noise = (np.random.normal(0, 1, num_samples) + 1j * np.random.normal(0, 1, num_samples))

    # Bandlimit via Butterworth bandpass at +/- bandwidth/2 around DC
    nyquist = fs / 2.0
    bw = bandwidth_mhz * 1e6
    # Normalized cutoff: clamp to valid digital range (0 < Wn < 1)
    normalized_cutoff = (0.5 * bw) / nyquist
    normalized_cutoff = max(1e-3, min(0.99, normalized_cutoff))
    sos = signal.butter(4, normalized_cutoff, btype='low', output='sos')
    filtered = signal.sosfilt(sos, noise)

    # Duty cycle gating
    gate = (np.random.rand(num_samples) < duty_cycle).astype(float)
    wifi_signal = filtered * gate

    # Scale to target power (Watts)
    power_linear_w = (10 ** (power_dbm / 10.0)) / 1000.0
    current_power = np.mean(np.abs(wifi_signal) ** 2) + 1e-20
    wifi_signal *= np.sqrt(power_linear_w / current_power)
    return wifi_signal


def generate_zigbee_signal(duration_s, bandwidth_mhz=2, power_dbm=-50, duty_cycle=0.15,
                           center_offset_mhz=5, fs=25e6):
    """
    Generate Zigbee-like narrowband stationary signal with phase noise.
    """
    num_samples = int(duration_s * fs)
    if num_samples <= 0:
        return np.zeros(0, dtype=complex)
    t = np.arange(num_samples) / fs

    # Carrier with small phase noise
    phase_noise = np.cumsum(np.random.normal(0, 0.01, num_samples))
    carrier = np.exp(2j * np.pi * center_offset_mhz * 1e6 * t + 1j * phase_noise)

    # Bursty duty cycle (approximate)
    burst_len = max(1, int(0.15 * fs))  # 150 ms bursts
    gate = np.zeros(num_samples)
    pos = 0
    while pos < num_samples:
        if np.random.rand() < duty_cycle:
            gate[pos:pos + burst_len] = 1.0
        pos += burst_len + int(max(1, (1 - duty_cycle) / max(1e-6, duty_cycle) * burst_len))

    # Window shaping
    window = np.hanning(num_samples)
    zigbee_signal = carrier * gate * window

    # Scale to target power
    power_linear_w = (10 ** (power_dbm / 10.0)) / 1000.0
    current_power = np.mean(np.abs(zigbee_signal) ** 2) + 1e-20
    zigbee_signal *= np.sqrt(power_linear_w / current_power)
    return zigbee_signal


def generate_ble_signal(duration_s, bandwidth_mhz=1, power_dbm=-45, duty_cycle=0.05,
                        hop_interval_ms=5, fs=25e6):
    """
    Generate BLE frequency-hopping narrowband signal.
    """
    num_samples = int(duration_s * fs)
    if num_samples <= 0:
        return np.zeros(0, dtype=complex)
    samples_per_hop = max(1, int(hop_interval_ms * 1e-3 * fs))
    num_hops = max(1, num_samples // samples_per_hop)

    # Advertising channels across +/-10 MHz
    hop_freqs_mhz = np.linspace(-10, 10, 37)
    ble_signal = np.zeros(num_samples, dtype=complex)

    for hop_idx in range(num_hops):
        start_idx = hop_idx * samples_per_hop
        end_idx = min(start_idx + samples_per_hop, num_samples)
        hop_samples = end_idx - start_idx
        if hop_samples <= 0:
            continue

        freq_offset = np.random.choice(hop_freqs_mhz) * 1e6
        t = np.arange(hop_samples) / fs
        carrier = np.exp(2j * np.pi * freq_offset * t)
        # Gaussian pulse shaping within hop
        sigma = hop_interval_ms * 1e-3 / 6.0
        pulse = np.exp(-((t - t[-1] / 2.0) ** 2) / (2 * sigma * sigma + 1e-20))
        segment = carrier * pulse
        ble_signal[start_idx:end_idx] = segment

    # Apply sparse duty cycle
    gate = (np.random.rand(num_samples) < duty_cycle).astype(float)
    ble_signal *= gate

    # Scale to target power
    power_linear_w = (10 ** (power_dbm / 10.0)) / 1000.0
    current_power = np.mean(np.abs(ble_signal) ** 2) + 1e-20
    ble_signal *= np.sqrt(power_linear_w / current_power)
    return ble_signal


def generate_noise_floor(duration_s, power_dbm=-90, fs=25e6):
    """
    Generate complex Gaussian noise at specified power.
    """
    num_samples = int(duration_s * fs)
    if num_samples <= 0:
        return np.zeros(0, dtype=complex)
    noise = (np.random.normal(0, 1, num_samples) + 1j * np.random.normal(0, 1, num_samples))
    power_linear_w = (10 ** (power_dbm / 10.0)) / 1000.0
    noise *= np.sqrt(power_linear_w / (np.mean(np.abs(noise) ** 2) + 1e-20))
    return noise


def generate_mixed_scenario(duration_s, active_interferers, receiver_pos, fs=25e6):
    """
    Mix multiple signals with realistic path loss.
    """
    num_samples = int(duration_s * fs)
    if num_samples <= 0:
        return np.zeros(0, dtype=complex), {'duration_s': duration_s, 'fs': fs, 'num_interferers': 0, 'signals': []}

    mixed_signal = generate_noise_floor(duration_s, -90, fs)
    ground_truth = {
        'duration_s': duration_s,
        'fs': fs,
        'num_interferers': len(active_interferers),
        'signals': []
    }

    for interferer in active_interferers or []:
        dx = interferer.pos[0] - receiver_pos[0]
        dy = interferer.pos[1] - receiver_pos[1]
        distance_m = float(np.hypot(dx, dy))

        pl_db = path_loss_db(interferer.center_freq, distance_m)
        recv_dbm = interferer.power_dbm - pl_db

        name = str(interferer.name)
        if 'BLE' in name or 'ble' in name.lower():
            component = generate_ble_signal(duration_s, 1, recv_dbm, interferer.duty_cycle, 5, fs)
            sig_type = 'BLE'
        elif 'Zigbee' in name or 'zigbee' in name.lower():
            component = generate_zigbee_signal(duration_s, 2, recv_dbm, interferer.duty_cycle, 5, fs)
            sig_type = 'Zigbee'
        elif 'Microwave' in name or 'microwave' in name.lower():
            component = generate_wifi_signal(duration_s, 100, recv_dbm, interferer.duty_cycle, fs)
            sig_type = 'Microwave'
        else:
            component = generate_wifi_signal(duration_s, 20, recv_dbm, 0.7, fs)
            sig_type = 'WiFi'

        mixed_signal = mixed_signal + component
        ground_truth['signals'].append({
            'type': sig_type,
            'name': name,
            'distance_m': distance_m,
            'path_loss_db': pl_db,
            'received_power_dbm': recv_dbm
        })

    return mixed_signal, ground_truth


