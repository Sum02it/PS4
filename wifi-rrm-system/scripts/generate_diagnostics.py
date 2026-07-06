"""
Diagnostic data generation for WiFi RRM system.

Generates performance diagnostics, MCS analysis, and retry metrics
with realistic statistical distributions.
"""

import json
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.events import DiagnosticEvent
from models.identity import DeviceType


class DiagnosticGenerator:
    """Generate realistic diagnostic measurement data."""

    def __init__(self, seed: int = 42):
        random.seed(seed)

    def generate_diagnostic_events(self, count: int = 500, hours: int = 24) -> List[DiagnosticEvent]:
        """Generate diagnostic events with MCS, ACK timing, and retry analysis."""
        events = []
        base_time = datetime.now() - timedelta(hours=hours)

        clients = [f"CLIENT_{i:03d}" for i in range(50)]
        aps = [f"AP_{i:02d}" for i in range(10)]

        for i in range(count):
            client = random.choice(clients)
            ap = random.choice(aps)

            event = DiagnosticEvent(
                source_device=ap,
                target_device=client,
                source_ap=ap
            )

            # Generate realistic signal metrics
            rssi = random.uniform(-75, -35)
            noise_floor = random.uniform(-95, -85)
            snr = rssi - noise_floor

            event.rssi_dbm = rssi
            event.noise_floor_dbm = noise_floor
            event.snr_db = snr

            # MCS based on SNR
            mcs_index = self._snr_to_mcs(snr)
            event.mcs_index = min(mcs_index, 11)
            event.max_mcs_supported = random.randint(event.mcs_index, 11)

            # Performance metrics
            event.throughput_mbps = [72, 144, 217, 289, 361, 433, 505, 577][min(mcs_index, 7)]
            event.throughput_mbps *= random.uniform(0.7, 1.0)  # Interference factor

            # ACK and retry analysis
            event.avg_ack_time_us = random.uniform(10, 50)
            event.retry_count = random.randint(0, 20)
            event.retransmission_rate = event.retry_count / 100.0

            event.timestamp = base_time + timedelta(seconds=random.randint(0, hours * 3600))
            events.append(event)

        return sorted(events, key=lambda e: e.timestamp)

    def _snr_to_mcs(self, snr: float) -> int:
        """Convert SNR to MCS index."""
        if snr >= 30:
            return 11
        elif snr >= 25:
            return 9
        elif snr >= 22:
            return 7
        elif snr >= 18:
            return 5
        elif snr >= 15:
            return 3
        elif snr >= 10:
            return 1
        else:
            return 0

    def save_to_files(self, events: List[DiagnosticEvent], output_dir: str = "data"):
        """Save diagnostic events to files."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # JSON file
        json_file = output_path / "diagnostic_data.json"
        with open(json_file, 'w') as f:
            json.dump([e.to_dict() for e in events], f, indent=2)

        # CSV file
        csv_file = output_path / "diagnostic_data.csv"
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'client', 'ap', 'rssi', 'snr', 'mcs', 'throughput', 'retry_rate'])
            for event in events:
                writer.writerow([
                    event.timestamp.isoformat(),
                    event.target_device,
                    event.source_ap,
                    event.rssi_dbm,
                    event.snr_db,
                    event.mcs_index,
                    event.throughput_mbps,
                    event.retransmission_rate
                ])

        return str(json_file), str(csv_file)


if __name__ == '__main__':
    generator = DiagnosticGenerator()
    events = generator.generate_diagnostic_events(500)
    json_file, csv_file = generator.save_to_files(events)
