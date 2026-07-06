"""
Event generation and simulation scripts for WiFi RRM monitoring system.

Creates realistic event data for acceptance tracking, neighbor reports, and diagnostics
with proper statistical properties and IEEE 802.11 compliance.
"""
import json
import csv
import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.events import (
    AcceptanceEvent, NeighborReportEvent, DiagnosticEvent,
    AcceptanceStatus, RejectionReason, EventType
)
from models.neighbor import (
    NeighborReport, APNeighbor, OperatingBand,
    APNeighborCapability
)
from models.identity import ClientIdentity, WiFiCapabilities, DeviceType, WiFiStandard
from utils.physics import WiFiPhysics


class EventGenerator:
    """Realistic event generation for WiFi RRM system testing."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

        self.physics = WiFiPhysics()

        # Pre-defined device pools
        self.client_pool = self._generate_client_pool(50)
        self.ap_pool = self._generate_ap_pool(10)

    def generate_dataset(self, num_events: int = 1000,
                        time_range_hours: int = 24,
                        output_dir: str = "data") -> Dict[str, str]:
        """Generate complete dataset with realistic WiFi RRM events."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        print(f"Generating {num_events} events across {time_range_hours} hours...")

        # Generate acceptance events
        acceptance_events = self._generate_acceptance_events(num_events, time_range_hours)

        # Save as JSON
        json_file = output_path / "events_dataset.json"
        with open(json_file, 'w') as f:
            json.dump([event.to_dict() for event in acceptance_events], f, indent=2)

        # Save as CSV
        csv_file = output_path / "events_dataset.csv"
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'event_type', 'client', 'ap', 'status', 'rssi'])
            for event in acceptance_events:
                writer.writerow([
                    event.timestamp.isoformat(),
                    event.event_type.value,
                    event.client_device,
                    event.target_ap,
                    event.status.value if event.status else '',
                    event.signal_strength_dbm
                ])

        return {'json_file': str(json_file), 'csv_file': str(csv_file)}

    def _generate_acceptance_events(self, count: int, hours: int) -> List[AcceptanceEvent]:
        """Generate acceptance events with realistic patterns."""
        events = []
        base_time = datetime.now() - timedelta(hours=hours)

        for i in range(count):
            client = random.choice(self.client_pool)
            ap_data = random.choice(self.ap_pool)

            event = AcceptanceEvent(
                source_device=client.device_id,
                client_device=client.device_id,
                target_ap=ap_data['bssid']
            )

            event.timestamp = base_time + timedelta(seconds=random.randint(0, hours * 3600))
            event.signal_strength_dbm = random.uniform(-70, -30)

            if random.random() < 0.85:  # 85% acceptance rate
                event.mark_accepted()
            else:
                event.mark_rejected(random.choice(list(RejectionReason)), "Policy violation")

            events.append(event)

        return sorted(events, key=lambda e: e.timestamp)

    def _generate_client_pool(self, count: int) -> List[ClientIdentity]:
        """Generate pool of client devices."""
        clients = []
        for i in range(count):
            client = ClientIdentity(
                device_id=f"CLIENT_{i:03d}",
                device_type=DeviceType.CLIENT_STATION,
                mac_address=f"00:11:22:{i:02x}:33:44"
            )
            clients.append(client)
        return clients

    def _generate_ap_pool(self, count: int) -> List[Dict[str, Any]]:
        """Generate pool of access points."""
        aps = []
        for i in range(count):
            ap_data = {
                'bssid': f"AA:BB:CC:{i:02x}:DD:EE",
                'ssid': f"WiFi-Network-{i+1}"
            }
            aps.append(ap_data)
        return aps


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(description="Generate WiFi RRM event data")
    parser.add_argument('--events', type=int, default=1000)
    parser.add_argument('--hours', type=int, default=24)
    parser.add_argument('--output-dir', type=str, default='data')
    args = parser.parse_args()

    generator = EventGenerator()
    result = generator.generate_dataset(args.events, args.hours, args.output_dir)
    print(f"Generated dataset: {result}")


if __name__ == '__main__':
