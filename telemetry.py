"""
Telemetry logging module with fixed data types
"""

import csv
from pathlib import Path
from typing import Dict


class TelemetryLogger:
    """
    Logs telemetry data to CSV file with consistent data types
    """
    
    def __init__(self, filename: str):
        """
        Initialize telemetry logger
        
        Args:
            filename: Path to output CSV file
        """
        self.filename = filename
        
        # Ensure directory exists
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        
        # Define all possible columns with their default values
        self.columns = [
            'timestamp_s',
            'type',
            'ap_id',
            'channel',
            'channel_width_MHz',
            'num_associated_clients',
            'psd_mean_dBm',
            'psd_var_dB2',
            'psd_baseline_mean_dBm',
            'psd_clean_mean_dBm',
            'detected_nonwifi_conf',
            'channel_util_pct',
            'sensing_airtime_frac',
            'sensing_airtime_current_60s',
            'sensing_airtime_budget',
            'sensing_over_budget',
            'noise_floor_dBm',
            'hashed_client_id',
            'rssi_dBm',
            'snr_dB',
            'mcs',
            'per',
            'retries',
            'throughput_Mbps',
            'mpdus_sent_1min',
            'neighbor_ranked_list',
            'uplink_downlink_asymmetry_dB',
            # Spectral features (17 total)
            'feature_bw_90_mhz',
            'feature_bw_50_mhz',
            'feature_fwhm_mhz',
            'feature_snr_db',
            'feature_energy_normalized',
            'feature_peak_to_median',
            'feature_noise_floor_dbm',
            'feature_entropy',
            'feature_kurtosis',
            'feature_skewness',
            'feature_spectral_slope',
            'feature_spectral_rolloff_mhz',
            'feature_centroid_variance',
            'feature_fwhm_stability_cv',
            'feature_energy_variance',
            'feature_peak_frequency_mhz',
            'feature_centroid_frequency_mhz',
            # Classification
            'predicted_class',
            'prediction_confidence',
            # MAB state
            'mab_epsilon',
            'mab_arm_channel',
            'mab_arm_dwell_ms',
            # Spectrogram metadata
            'spectrogram_saved',
            'spectrogram_filename'
        ]
        
        # Create CSV with header
        with open(self.filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writeheader()
    
    def _sanitize_value(self, value):
        """
        Convert value to appropriate type for CSV
        
        Args:
            value: Input value (can be any type)
            
        Returns:
            Sanitized value (str, int, float, or empty string)
        """
        # Handle None
        if value is None:
            return ''
        
        # Handle numpy types
        if hasattr(value, 'item'):  # numpy scalar
            return value.item()
        
        # Handle lists (for neighbor_ranked_list)
        if isinstance(value, (list, tuple)):
            return ','.join(str(v) for v in value)
        
        # Handle boolean
        if isinstance(value, bool):
            return int(value)
        
        # Return as-is for primitives
        return value
    
    def log(self, row: Dict):
        """
        Write a telemetry row to CSV with type consistency
        
        Args:
            row: Dictionary with telemetry data
        """
        # Create sanitized row with all columns
        sanitized_row = {}
        
        for col in self.columns:
            value = row.get(col)
            sanitized_row[col] = self._sanitize_value(value)
        
        # Write to CSV
        with open(self.filename, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writerow(sanitized_row)

