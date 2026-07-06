"""
Additional radio model for spectrum sensing with MAB-based dwell scheduling.
"""
import random
import math
from typing import List, Dict, Tuple, Optional

import numpy as np
import simpy

from utils import euclid
from waveforms import path_loss_db
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.sensing.simulate_rf import generate_mixed_scenario
from src.sensing.signal_processing import compute_welch_psd, remove_noise_floor
from src.sensing.feature_extraction import SpectralFeatureExtractor
from src.sensing.airtime_monitor import AirtimeMonitor
from config import (
    SPECTROGRAM_FS,
    SPECTROGRAM_SAVE_THRESHOLD,
    MAX_SPECTROGRAMS_PER_AP,
    AIRTIME_WINDOW_SIZE_S,
    SENSING_AIRTIME_BUDGET_PCT,
    FFT_WINDOW_SIZE,
    FFT_OVERLAP_PCT,
    BASELINE_FILTER_WIDTH
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class AdditionalRadio:
    """Additional radio for spectrum sensing with Multi-Armed Bandit (MAB) dwell scheduler."""
    
    def __init__(self, env: simpy.Environment, owner: 'AccessPoint',
                 dwell_options: Optional[List[float]] = None,
                 channels: Optional[List[int]] = None, epsilon: float = 0.1,
                 interferer_list: Optional[List] = None):
        self.env = env
        self.owner = owner
        self.dwell_options = dwell_options if dwell_options is not None else [0.02, 0.05, 0.1]
        self.epsilon = epsilon
        self.channels = channels if channels is not None else [owner.channel]
        self.interferer_list = interferer_list or []
        self.arm_rewards = {(ch, d): 0.0 for ch in self.channels for d in self.dwell_options}
        self.arm_counts = {(ch, d): 1 for ch in self.channels for d in self.dwell_options}
        self.total_sensing_time = 0.0
        self.total_time = 0.0
        self.last_measurement: Optional[Dict] = None
        # NEW: Feature extractor and airtime monitor
        self.feature_extractor = SpectralFeatureExtractor(history_length=10)
        self.airtime_monitor = AirtimeMonitor(
            budget_pct=SENSING_AIRTIME_BUDGET_PCT,
            window_size_s=AIRTIME_WINDOW_SIZE_S
        )
        # Spectrogram control
        self.spectrogram_count = 0
        self.max_spectrograms = MAX_SPECTROGRAMS_PER_AP
        # Epsilon bounds
        self.epsilon_min = 0.05
        self.epsilon_max = 0.3
        env.process(self._sensing_loop())

    def _choose_arm(self) -> Tuple[int, float]:
        """Choose channel and dwell time using epsilon-greedy MAB strategy."""
        if random.random() < self.epsilon:
            return random.choice(list(self.arm_rewards.keys()))
        avg = {arm: (self.arm_rewards[arm] / self.arm_counts[arm]) for arm in self.arm_rewards}
        return max(avg.items(), key=lambda kv: kv[1])[0]

    def _sensing_loop(self):
        """Airtime-aware sensing loop with budget enforcement."""
        while True:
            # Check airtime budget
            if self.airtime_monitor.is_over_budget(self.env.now):
                backoff = self.airtime_monitor.suggest_backoff(self.env.now)
                self.airtime_monitor.total_blocked_time += backoff
                yield self.env.timeout(backoff)
                continue
            # Choose arm
            ch, dwell = self._choose_arm()
            start_time = float(self.env.now)
            # Perform dwell during measurement
            yield self.env.timeout(dwell)
            self.total_sensing_time += dwell
            self.total_time += dwell
            measurement = self._measure_psd(ch, dwell)
            # Update MAB reward
            reward = (measurement.get("detection_score", 0.0) +
                      0.05 * measurement.get("features", {}).get("kurtosis", 0.0))
            self.arm_rewards[(ch, dwell)] = self.arm_rewards.get((ch, dwell), 0.0) + reward
            self.arm_counts[(ch, dwell)] = self.arm_counts.get((ch, dwell), 0) + 1
            self.last_measurement = measurement
            # Record airtime interval
            end_time = float(self.env.now)
            self.airtime_monitor.record_sensing(start_time, end_time)
            # Adaptive epsilon based on utilization
            util = self.airtime_monitor.get_current_utilization(end_time)
            if util > SENSING_AIRTIME_BUDGET_PCT * 0.9:
                self.epsilon = min(self.epsilon_max, self.epsilon * 1.1)
            elif util < SENSING_AIRTIME_BUDGET_PCT * 0.5:
                self.epsilon = max(self.epsilon_min, self.epsilon * 0.9)
            # Small pause equal to dwell to avoid tight loop
            yield self.env.timeout(dwell)

    def _measure_psd(self, channel: int, dwell: float) -> Dict:
        """
        Enhanced: Generate realistic RF samples and process with full pipeline.
        """
        # Determine active interferers within range
        active = []
        for intr in self.interferer_list:
            if not getattr(intr, "active", True):
                continue
            if euclid(self.owner.pos, intr.pos) <= 200.0:
                active.append(intr)
        # Generate signal mix
        samples, gt = generate_mixed_scenario(
            duration_s=float(dwell),
            active_interferers=active,
            receiver_pos=self.owner.pos,
            fs=SPECTROGRAM_FS
        )
        # Compute PSD via Welch
        freqs, psd_raw = compute_welch_psd(
            samples,
            fs=SPECTROGRAM_FS,
            nperseg=FFT_WINDOW_SIZE,
            overlap=FFT_OVERLAP_PCT
        )
        # Remove baseline
        psd_clean, baseline = remove_noise_floor(
            psd_raw,
            method='median',
            filter_width=BASELINE_FILTER_WIDTH
        )
        # Extract features
        try:
            features = self.feature_extractor.extract_features(psd_clean, freqs, psd_raw)
        except Exception as e:
            print(f"Feature extraction failed: {e}")
            features = {k: 0.0 for k in self.feature_extractor.feature_names}
        # Heuristic detection/classification
        detection_score = self._compute_heuristic_score(features)
        predicted_class = self._heuristic_classifier(features)
        # Optionally save spectrogram
        spectrogram_saved = False
        spectrogram_file = ''
        if (detection_score > SPECTROGRAM_SAVE_THRESHOLD and
                self.spectrogram_count < self.max_spectrograms):
            spectrogram_file = self._save_selective_spectrogram(samples, channel, detection_score, predicted_class)
            spectrogram_saved = True
        return {
            "ap_id": self.owner.ap_id,
            "timestamp": float(self.env.now),
            "psd_mean": float(np.mean(psd_clean)) if len(psd_clean) else 0.0,
            "psd_var": float(np.var(psd_clean)) if len(psd_clean) else 0.0,
            "psd_baseline_mean": float(np.mean(baseline)) if len(baseline) else 0.0,
            "psd_clean_mean": float(np.mean(psd_clean)) if len(psd_clean) else 0.0,
            "detection_score": float(detection_score),
            "features": features,
            "predicted_class": predicted_class,
            "confidence": float(detection_score),
            "channel": channel,
            "dwell_time": float(dwell),
            "spectrogram_saved": spectrogram_saved,
            "spectrogram_file": spectrogram_file
        }

    def _compute_heuristic_score(self, features: Dict) -> float:
        score = 0.0
        if features.get('fwhm_mhz', 0.0) < 5.0:
            score += 0.3
        if features.get('kurtosis', 0.0) > 5.0:
            score += 0.3
        if features.get('centroid_variance', 0.0) > 1.0:
            score += 0.4
        if features.get('snr_db', 0.0) > 10.0:
            score += 0.2
        return float(min(1.0, score))

    def _heuristic_classifier(self, features: Dict) -> str:
        if features.get('centroid_variance', 0.0) > 5.0:
            return 'BLE'
        if (features.get('fwhm_mhz', 0.0) < 3.0 and
                features.get('centroid_variance', 0.0) < 0.5):
            return 'Zigbee'
        if features.get('bw_90_mhz', 0.0) > 15.0:
            return 'WiFi'
        return 'Unknown'

    def _save_selective_spectrogram(self, samples, channel, detection_score, predicted_class) -> str:
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            spec, freqs, times, im = ax.specgram(
                samples,
                Fs=SPECTROGRAM_FS,
                NFFT=256,
                noverlap=192,
                cmap='viridis',
                vmin=-100,
                vmax=-40
            )
            plt.colorbar(im, ax=ax, label='Power (dB)')
            ax.set_xlabel('Time (samples)')
            ax.set_ylabel('Frequency (Hz)')
            ax.set_title(f'AP {self.owner.ap_id} | Ch {channel} | {predicted_class} ({detection_score:.2f})')
            filename = f'ap{self.owner.ap_id}_ch{channel}_t{self.env.now:.2f}_{predicted_class}_{detection_score:.2f}.png'
            out_path = Path('data/spectrograms') / filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            self.spectrogram_count += 1
            return filename
        except Exception as e:
            print(f"Warning: Spectrogram save failed: {e}")
            return ""

