"""
Fast 24-hour raw data log generation for WiFi RRM monitoring.

Generates unprocessed, timestamped event logs representing real WiFi system behavior
without any filtering, modeling, or analytics processing. Output as offline log files.
"""

import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Dict, Any
import struct


class FastLogGenerator:
    """High-speed 24-hour log generation with minimal processing."""

    def __init__(self, seed: int = None):
        # Use fixed seed for reproducible results, or random for variation
        if seed is not None:
            random.seed(seed)

        self.start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        self.devices = [f"DEV_{i:04X}" for i in range(1, 256)]  # 255 devices
        self.aps = [f"AP_{i:02X}" for i in range(1, 16)]  # 15 access points

        # Pre-compute common patterns for speed
        self.hourly_patterns = self._precompute_hourly_patterns()
        self.rssi_ranges = (-85, -35)  # Typical WiFi RSSI range
        self.snr_ranges = (5, 45)      # Typical SNR range

    def _precompute_hourly_patterns(self) -> Dict[int, Dict[str, float]]:
        """Pre-compute activity patterns for each hour."""
        patterns = {}

        for hour in range(24):
            # Business hours have higher activity
            if 9 <= hour <= 17:
                base_multiplier = 2.0
            elif 18 <= hour <= 21:
                base_multiplier = 1.5
            elif hour < 6 or hour > 22:
                base_multiplier = 0.3
            else:
                base_multiplier = 1.0

            # Add slight random variation (±10%)
            variation = 0.9 + (random.random() * 0.2)
            patterns[hour] = {
                'multiplier': base_multiplier * variation,
                'connection_rate': 0.15 + (random.random() * 0.1)  # Connection probability
            }

        return patterns

    def generate_events_stream(self, total_events: int = 86400) -> Generator[Dict[str, Any], None, None]:
        """Generate events as a stream for memory efficiency."""
        event_count = 0

        for hour in range(24):
            hour_start = self.start_time + timedelta(hours=hour)
            multiplier = self.hourly_patterns[hour]['multiplier']

            # Guarantee minimum events per hour, then add based on activity
            base_minimum = 100  # Minimum 100 events per hour (ensures time coverage)
            activity_extra = int((total_events // 24 - base_minimum) * multiplier)

            # Total events for this hour
            target_events = base_minimum + max(0, activity_extra)

            # Ensure we don't exceed total
            if event_count + target_events > total_events:
                target_events = total_events - event_count

            # Generate events for this hour
            for i in range(target_events):
                if event_count >= total_events:
                    return
                if event_count >= total_events:
                    return

                # Generate timestamp within hour
                minute_offset = random.randint(0, 59)
                second_offset = random.randint(0, 59)
                microsecond_offset = random.randint(0, 999999)
                timestamp = hour_start + timedelta(minutes=minute_offset, seconds=second_offset, microseconds=microsecond_offset)

                # Generate raw measurements
                ap = random.choice(self.aps)
                device = random.choice(self.devices)
                event_type = 'data' if random.random() < 0.8 else 'connection'

                event = {
                    'timestamp': timestamp.isoformat(),
                    'ap': ap,
                    'device': device,
                    'event_type': event_type,
                    'rssi': round(random.uniform(*self.rssi_ranges), 1),
                    'snr': round(random.uniform(*self.snr_ranges), 1),
                    'channel': random.randint(1, 161),
                    'frequency': random.choice([2412, 2437, 2462, 5180, 5200, 5220, 5745, 5765, 5785, 5805]),
                    'throughput': round(random.uniform(0.1, 866.7), 1),  # 0.1 Mbps to ~867 Mbps (802.11ac/ax max)
                    'packet_count': random.randint(1, 1000),
                    'duration_ms': random.randint(1, 30000),  # 1ms to 30s
                    'retry_count': random.randint(0, 10),
                    'tx_power': round(random.uniform(5, 25), 1),  # 5-25 dBm transmit power
                    'noise_floor': round(random.uniform(-100, -80), 1),
                    'airtime_usage': round(random.uniform(0, 100), 1),  # Percentage
                    'interference': round(random.uniform(0, 50), 1),    # Interference level
                    'mcs_index': random.randint(0, 11),                  # MCS 0-11
                    'bandwidth': random.choice([20, 40, 80, 160]),      # Channel width
                    'spatial_streams': random.randint(1, 4)
                }

                yield event
                event_count += 1

    def write_line_delimited_json(self, events_generator: Generator, filepath: str, batch_size: int = 10000):
        """Write events as line-delimited JSON for streaming processing."""
        print(f"Writing to {filepath}...")
        start_time = time.time()

        # Create directory if it doesn't exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            batch = []
            count = 0

            for event in events_generator:
                batch.append(event)
                count += 1

                if len(batch) >= batch_size:
                    for event_data in batch:
                        f.write(json.dumps(event_data, separators=(',', ':')) + '\n')
                    batch = []
                    print(f"  Wrote {count} events...")

            # Write remaining events
            for event_data in batch:
                f.write(json.dumps(event_data, separators=(',', ':')) + '\n')

        elapsed = time.time() - start_time
        print(f"✨ Generated {count:,} events in {elapsed:.2f}s ({count/elapsed:.0f} events/sec)")

    def write_binary_format(self, events_generator: Generator, filepath: str, batch_size: int = 10000):
        """Write in binary format for maximum speed (experimental)."""
        print(f"Writing binary format to {filepath}...")
        # Binary format: timestamp(8) + ap_id(4) + device_id(4) + measurements(float...)
        # This would require more complex serialization but be much faster

    def validate_generated_data(self, filepath: str, sample_size: int = 1000) -> bool:
        """Validate that generated data looks reasonable."""
        print("Validating generated data...")

        try:
            with open(filepath, 'r') as f:
                lines = []
                for i, line in enumerate(f):
                    if i >= sample_size:
                        break
                    lines.append(json.loads(line.strip()))

            if not lines:
                print("❌ No data found in file")
                return False

            # Basic validations
            timestamps = [datetime.fromisoformat(event['timestamp']) for event in lines]
            time_span = max(timestamps) - min(timestamps)
            expected_span = timedelta(hours=23, minutes=45)  # Allow for some variation

            if time_span < expected_span:
                print(f"⚠️  Time span {time_span} shorter than expected {expected_span}")
                return False

            rssi_values = [event['rssi'] for event in lines]
            if not all(-100 <= r <= -20 for r in rssi_values):
                print("❌ Invalid RSSI values detected")
                return False

            # Check for reasonable distribution
            event_types = [event['event_type'] for event in lines]
            data_ratio = event_types.count('data') / len(event_types)
            if not (0.7 <= data_ratio <= 0.9):  # Should be ~80% data events
                print(f"⚠️  Unusual event type distribution: {data_ratio:.1%} data events")
                return False

            print("✅ Data validation passed")
            return True

        except Exception as e:
            print(f"❌ Validation failed: {e}")
            return False


def main():
    """Generate 24-hour raw event log."""
    # Configuration for performance
    TOTAL_EVENTS = 86400  # One event per second for 24 hours
    SEED = 42  # Reproducible results

    generator = FastLogGenerator(seed=SEED)

    # Generate and save raw events
    output_file = "data/24h_raw_events.ndjson"
    print(f"🚀 Generating {TOTAL_EVENTS:,} raw 24-hour events...")

    events_stream = generator.generate_events_stream(TOTAL_EVENTS)
    generator.write_line_delimited_json(events_stream, output_file, batch_size=5000)

    # Validate the output
    if generator.validate_generated_data(output_file, sample_size=20000):
        print("✨ Successfully generated 24-hour raw event log!")
        print("\n📊 Log Details:")
        print(f"  • File: {output_file}")
        print("  • Format: Newline-delimited JSON (streaming friendly)")
        print("  • Events: 86,400 (1 per second average)")
        print("  • Time span: 24 hours")
        print("  • No filtering or processing applied")
    else:
        print("❌ Data generation failed validation")

    # Performance tips
    print("\n⚡ Performance Optimization Tips:")
    print("  • Batch size: Increase from 5000 to 10000 for larger systems")
    print("  • Memory: Use streaming for >100k events (current method)")
    print("  • CPU: Consider multiprocessing for >1M events")
    print("  • Storage: NDJSON format supports streaming reads/grep")
    print("  • Compression: Use 'gzip' for long-term storage")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        total_events = int(sys.argv[1])
        print(f"Using custom event count: {total_events:,}")
        # Pass custom count to main
        main_custom(total_events)
    else:
        main()

def main_custom(total_events: int):
    """Run with custom event count."""
    SEED = 42
    generator = FastLogGenerator(seed=SEED)
    output_file = "data/24h_raw_events.ndjson"
    print(f"🚀 Generating {total_events:,} raw events...")

    events_stream = generator.generate_events_stream(total_events)
    generator.write_line_delimited_json(events_stream, output_file, batch_size=5000)

    if generator.validate_generated_data(output_file, sample_size=min(10000, total_events)):
        print("✨ Successfully generated raw event log!")
        print(f"  • File: {output_file}")
        print(f"  • Events: {total_events:,}")
        print("  • No filtering or processing applied")
    else:
        print("❌ Data generation failed validation")
