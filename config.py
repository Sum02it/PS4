"""
Configuration constants for RRM-Plus simulator.
"""
import os

# ===== SIMULATION DURATION =====
DEFAULT_SIM_DURATION_S = 60.0     # Default 60 seconds for validation
QUICK_TEST_DURATION_S = 10.0      # Quick testing (10 seconds)
DEMO_DURATION_S = 300.0           # Full demo (5 minutes)
DEFAULT_SAMPLE_INTERVAL_S = 0.1   # 100 ms sampling
INITIAL_TELEMETRY_DELAY_S = 0.5   # Initial delay before first telemetry collection

# ===== SAMPLING CONFIGURATION =====
SPECTROGRAM_FS = 25e6             # 25 MHz sampling rate (captures 20 MHz WiFi)
SPECTROGRAM_NPERSEG = 256
SPECTROGRAM_SAVE_THRESHOLD = 0.25  # save spectrogram if detection_score >= this
SPECTROGRAM_DIR = "data/spectrograms"
TELEMETRY_CSV = "data/telemetry.csv"
MAX_SPECTROGRAMS_PER_AP = 3        # limit saved spectrograms per AP per run

# ===== SIGNAL PROCESSING =====
FFT_WINDOW_SIZE = 1024
FFT_OVERLAP_PCT = 0.75
BASELINE_FILTER_WIDTH = 100

# Progress indicator settings
PROGRESS_UPDATE_INTERVAL_S = 60.0  # Update progress every 60 seconds

# ===== AIRTIME BUDGET =====
SENSING_AIRTIME_BUDGET_PCT = 0.02
AIRTIME_WINDOW_SIZE_S = 60.0

# Create directories
os.makedirs(SPECTROGRAM_DIR, exist_ok=True)
os.makedirs(os.path.dirname(TELEMETRY_CSV), exist_ok=True)

