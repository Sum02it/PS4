import numpy as np
from scipy import stats
from collections import deque


class SpectralFeatureExtractor:
    """
    Extract 17 frequency-domain features from PSD arrays.
    """
    def __init__(self, history_length=10):
        self.history = deque(maxlen=history_length)
        self.feature_names = self._define_feature_names()

    def extract_features(self, psd_clean, freqs, psd_raw=None):
        if psd_clean is None or len(psd_clean) == 0 or freqs is None or len(freqs) == 0:
            return {k: 0.0 for k in self.feature_names}

        features = {}
        features.update(self._extract_bandwidth_features(psd_clean, freqs))
        features.update(self._extract_power_features(psd_clean, psd_raw))
        features.update(self._extract_shape_features(psd_clean, freqs))

        if len(self.history) >= 3:
            features.update(self._extract_temporal_features())
        else:
            features.update(self._get_temporal_feature_defaults())

        features.update(self._extract_peak_features(psd_clean, freqs))
        self._update_history(features)
        return features

    def _extract_bandwidth_features(self, psd, freqs):
        features = {}
        psd_sum = float(np.sum(psd))
        if psd_sum <= 0:
            return {'bw_90_mhz': 0.0, 'bw_50_mhz': 0.0, 'fwhm_mhz': 0.0}
        psd_prob = psd / psd_sum
        cumsum = np.cumsum(psd_prob)
        try:
            idx_5 = int(np.argmax(cumsum >= 0.05))
            idx_95 = int(np.argmax(cumsum >= 0.95))
            features['bw_90_mhz'] = abs(freqs[idx_95] - freqs[idx_5]) / 1e6
        except Exception:
            features['bw_90_mhz'] = 0.0
        try:
            idx_25 = int(np.argmax(cumsum >= 0.25))
            idx_75 = int(np.argmax(cumsum >= 0.75))
            features['bw_50_mhz'] = abs(freqs[idx_75] - freqs[idx_25]) / 1e6
        except Exception:
            features['bw_50_mhz'] = 0.0

        max_power = float(np.max(psd))
        half_max = max_power / 2.0
        above = psd >= half_max
        if np.any(above):
            idxs = np.where(above)[0]
            if len(idxs) > 1:
                width_samples = idxs[-1] - idxs[0]
                df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
                features['fwhm_mhz'] = abs(width_samples * df) / 1e6
            else:
                features['fwhm_mhz'] = 0.0
        else:
            features['fwhm_mhz'] = 0.0
        return features

    def _extract_power_features(self, psd_clean, psd_raw):
        features = {}
        peak_power = float(np.max(psd_clean)) if len(psd_clean) else 0.0
        median_power = float(np.median(psd_clean)) if len(psd_clean) else 0.0
        if median_power > 0:
            features['snr_db'] = 10.0 * np.log10((peak_power + 1e-20) / (median_power + 1e-20))
        else:
            features['snr_db'] = 0.0
        features['energy_normalized'] = float(np.sum(psd_clean ** 2) / max(1, len(psd_clean)))
        features['peak_to_median'] = float(peak_power / (median_power + 1e-20))
        if psd_raw is not None and len(psd_raw):
            features['noise_floor_dbm'] = float(np.percentile(psd_raw, 10))
        else:
            features['noise_floor_dbm'] = float(median_power)
        return features

    def _extract_shape_features(self, psd, freqs):
        features = {}
        s = float(np.sum(psd))
        if s <= 0:
            return {
                'entropy': 0.0,
                'kurtosis': 0.0,
                'skewness': 0.0,
                'spectral_slope': 0.0,
                'spectral_rolloff_mhz': 0.0
            }
        prob = psd / s
        prob_safe = prob + 1e-20
        features['entropy'] = float(-np.sum(prob * np.log(prob_safe)))
        features['kurtosis'] = float(stats.kurtosis(psd))
        features['skewness'] = float(stats.skew(psd))
        mid = len(psd) // 2
        low = float(np.mean(psd[:mid])) if mid > 0 else 0.0
        high = float(np.mean(psd[mid:])) if mid < len(psd) else 0.0
        if high > 0:
            features['spectral_slope'] = 10.0 * np.log10((low + 1e-20) / (high + 1e-20))
        else:
            features['spectral_slope'] = 0.0
        cumsum = np.cumsum(prob)
        try:
            idx = int(np.argmax(cumsum >= 0.85))
            features['spectral_rolloff_mhz'] = float(freqs[idx]) / 1e6
        except Exception:
            features['spectral_rolloff_mhz'] = 0.0
        return features

    def _extract_temporal_features(self):
        features = {}
        centroids = [h['centroid_mhz'] for h in self.history]
        fwhms = [h['fwhm_mhz'] for h in self.history]
        energies = [h['energy_normalized'] for h in self.history]
        features['centroid_variance'] = float(np.var(centroids)) if len(centroids) else 0.0
        mean_fwhm = float(np.mean(fwhms)) if len(fwhms) else 0.0
        if mean_fwhm > 0:
            features['fwhm_stability_cv'] = float(np.std(fwhms) / (mean_fwhm + 1e-20))
        else:
            features['fwhm_stability_cv'] = 0.0
        features['energy_variance'] = float(np.var(energies)) if len(energies) else 0.0
        return features

    def _get_temporal_feature_defaults(self):
        return {
            'centroid_variance': 0.0,
            'fwhm_stability_cv': 0.0,
            'energy_variance': 0.0
        }

    def _extract_peak_features(self, psd, freqs):
        features = {}
        if len(psd) == 0:
            features['peak_frequency_mhz'] = 0.0
            features['centroid_frequency_mhz'] = 0.0
            return features
        peak_idx = int(np.argmax(psd))
        features['peak_frequency_mhz'] = float(freqs[peak_idx]) / 1e6 if len(freqs) > peak_idx else 0.0
        s = float(np.sum(psd))
        if s > 0 and len(freqs) == len(psd):
            features['centroid_frequency_mhz'] = float(np.sum(freqs * psd) / s) / 1e6
        else:
            features['centroid_frequency_mhz'] = 0.0
        return features

    def _update_history(self, features):
        entry = {
            'centroid_mhz': features.get('centroid_frequency_mhz', 0.0),
            'fwhm_mhz': features.get('fwhm_mhz', 0.0),
            'energy_normalized': features.get('energy_normalized', 0.0)
        }
        self.history.append(entry)

    def _define_feature_names(self):
        return [
            'bw_90_mhz',
            'bw_50_mhz',
            'fwhm_mhz',
            'snr_db',
            'energy_normalized',
            'peak_to_median',
            'noise_floor_dbm',
            'entropy',
            'kurtosis',
            'skewness',
            'spectral_slope',
            'spectral_rolloff_mhz',
            'centroid_variance',
            'fwhm_stability_cv',
            'energy_variance',
            'peak_frequency_mhz',
            'centroid_frequency_mhz'
        ]


