"""
RRM-Plus Spectrum Sensing Module

Provides realistic RF signal simulation, signal processing,
feature extraction, and airtime monitoring.
"""

from .simulate_rf import (
    generate_wifi_signal,
    generate_zigbee_signal,
    generate_ble_signal,
    generate_noise_floor,
    generate_mixed_scenario
)

from .signal_processing import (
    apply_hamming_window,
    compute_welch_psd,
    remove_noise_floor
)

from .feature_extraction import SpectralFeatureExtractor
from .airtime_monitor import AirtimeMonitor

__all__ = [
    'generate_wifi_signal',
    'generate_zigbee_signal',
    'generate_ble_signal',
    'generate_noise_floor',
    'generate_mixed_scenario',
    'apply_hamming_window',
    'compute_welch_psd',
    'remove_noise_floor',
    'SpectralFeatureExtractor',
    'AirtimeMonitor'
]


