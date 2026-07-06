"""
PHY/MAC approximate models for WiFi simulation.
"""
import math
import random
from typing import Dict


# Simplified 11ax-like MCS table (Mbps for a single spatial stream, 20 MHz)
MCS_TABLE_11AX = {
    0: {"snr_min": 0,  "Mbps": 8.6},
    1: {"snr_min": 4,  "Mbps": 17.2},
    2: {"snr_min": 7,  "Mbps": 25.8},
    3: {"snr_min": 10, "Mbps": 34.4},
    4: {"snr_min": 13, "Mbps": 51.6},
    5: {"snr_min": 16, "Mbps": 68.8},
    6: {"snr_min": 19, "Mbps": 77.4},
    7: {"snr_min": 22, "Mbps": 86.0},
    8: {"snr_min": 25, "Mbps": 103.2},
    9: {"snr_min": 28, "Mbps": 114.7},
}


def sigmoid(x: float) -> float:
    """Sigmoid function."""
    return 1.0 / (1.0 + math.exp(-x))


def map_snr_to_mcs(snr: float) -> int:
    """Return highest MCS with snr_min <= snr."""
    mcs = 0
    for idx, info in MCS_TABLE_11AX.items():
        if snr >= info["snr_min"]:
            mcs = idx
    return mcs


def compute_throughput_mbps(snr: float, load_pct: float, ru_count: int = 1, nss: int = 1) -> float:
    """
    Compute approximate throughput (Mbps) for given SNR, load percent and RU count.
    nss = number of spatial streams (use 1 by default)
    """
    mcs = map_snr_to_mcs(snr)
    base_rate = MCS_TABLE_11AX[mcs]["Mbps"]
    # scale by number of spatial streams and RU share (simple abstraction)
    eff_rate = base_rate * nss * ru_count * (1 - min(0.95, load_pct/100.0))
    return max(0.0, eff_rate)


def per_from_snr(snr: float, center_thr: float = 12.0) -> float:
    """
    Returns approximate PER in [0,0.9] as a function of SNR.
    Lower SNR -> higher PER.
    """
    # center_thr controls steepness
    val = sigmoid((center_thr - snr) / 3.0)
    return float(min(0.9, val))


def retries_from_per(per: float, load_pct: float) -> int:
    """Calculate number of retries based on PER and network load."""
    # retries grows with per and network load
    base = per * 8.0
    extra = (load_pct / 100.0) * 4.0
    return int(min(16, round(base * (1.0 + extra))))


def backoff_delay_seconds(load_pct: float) -> float:
    """Calculate approximate backoff delay based on congestion."""
    # approximate backoff based on congestion (affects delay)
    cw_min = 15
    cw = cw_min * (1 + load_pct / 50.0)
    slot_time = 9e-6  # 9 microseconds typical
    return random.uniform(0, cw) * slot_time

