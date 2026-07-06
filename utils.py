"""
Utility helper functions.
"""
import hashlib
import math
from typing import Tuple


def hash_mac(mac: str) -> str:
    """Hash a MAC address to a shorter hexadecimal string."""
    return hashlib.sha256(mac.encode()).hexdigest()[:16]


def euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two 2D points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def load_telemetry_csv(filepath, suppress_warnings=True):
    """
    Load telemetry CSV with proper data type specifications
    
    Args:
        filepath: Path to telemetry CSV file
        suppress_warnings: If True, suppress mixed type warnings
        
    Returns:
        DataFrame with proper data types
    """
    import pandas as pd
    import warnings
    
    # Define explicit data types for each column
    dtype_spec = {
        'type': str,
        'ap_id': str,
        'channel': 'Int64',  # Nullable integer
        'channel_width_MHz': 'Int64',
        'num_associated_clients': 'Int64',
        'hashed_client_id': str,
        'mcs': 'Int64',
        'retries': 'Int64',
        'neighbor_ranked_list': str,
        'predicted_class': str,
        'spectrogram_filename': str,
    }
    
    # Columns that should be float (including features)
    float_cols = [
        'timestamp_s',
        'psd_mean_dBm',
        'psd_var_dB2',
        'psd_baseline_mean_dBm',
        'psd_clean_mean_dBm',
        'detected_nonwifi_conf',
        'channel_util_pct',
        'sensing_airtime_frac',
        'sensing_airtime_current_60s',
        'sensing_airtime_budget',
        'noise_floor_dBm',
        'rssi_dBm',
        'snr_dB',
        'per',
        'throughput_Mbps',
        'mpdus_sent_1min',
        'uplink_downlink_asymmetry_dB',
        # All 17 features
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
        'prediction_confidence',
        'mab_epsilon',
        'mab_arm_dwell_ms',
    ]
    
    # Add float columns to dtype spec
    for col in float_cols:
        dtype_spec[col] = float
    
    # Don't specify bool columns in dtype - convert after loading
    # This avoids casting errors when CSV has numeric values (0.0/1.0) or empty strings
    
    # Load CSV with explicit types (excluding bool columns)
    if suppress_warnings:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pd.read_csv(filepath, dtype=dtype_spec, low_memory=False)
    else:
        df = pd.read_csv(filepath, dtype=dtype_spec, low_memory=False)
    
    # Convert empty strings to NaN for numeric columns
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Convert boolean columns after loading (handle numeric values and empty strings)
    bool_cols = ['sensing_over_budget', 'spectrogram_saved']
    for col in bool_cols:
        if col in df.columns:
            # Convert numeric values (0.0/1.0) or strings to boolean
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(bool)
    
    return df