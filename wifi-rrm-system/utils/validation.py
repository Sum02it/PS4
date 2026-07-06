"""
Data validation utilities for WiFi RRM monitoring system.

Provides comprehensive validation of WiFi data with IEEE 802.11 compliance,
statistical validation, and schema enforcement.
"""

import re
import math
from typing import Dict, List, Optional, Any, Union, Tuple, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from pathlib import Path
import json
import logging

from ..config.settings import Settings, ValidationRanges


@dataclass
class ValidationResult:
    """Result of a validation operation."""

    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    corrections: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_errors(self) -> bool:
        """Check if there are validation errors."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Check if there are validation warnings."""
        return len(self.warnings) > 0

    def add_error(self, message: str) -> None:
        """Add a validation error."""
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Add a validation warning."""
        self.warnings.append(message)

    def add_correction(self, field_name: str, corrected_value: Any) -> None:
        """Add a field correction."""
        self.corrections[field_name] = corrected_value

    def merge(self, other: 'ValidationResult') -> None:
        """Merge another validation result into this one."""
        if not other.is_valid:
            self.is_valid = False
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.corrections.update(other.corrections)


class DataValidator:
    """
    Comprehensive WiFi data validator.

    Validates WiFi measurements, configurations, and events against
    IEEE 802.11 standards and statistical bounds.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.logger = logging.getLogger(__name__)

        # IEEE 802.11 standard compliance ranges
        self.ieee_ranges = {
            'rssi': {'min': -90.0, 'max': -20.0, 'unit': 'dBm'},
            'snr': {'min': 0.0, 'max': 50.0, 'unit': 'dB'},
            'noise_floor': {'min': -110.0, 'max': -80.0, 'unit': 'dBm'},
            'channel_utilization': {'min': 0.0, 'max': 100.0, 'unit': '%'},
            'throughput': {'min': 0.0, 'max': 10000.0, 'unit': 'Mbps'},  # 10Gbps max for Wi-Fi 7
            'mcs_index': {'min': 0, 'max': 16, 'unit': 'index'},  # 16 for Wi-Fi 7
            'ack_timeout': {'min': 1, 'max': 1000, 'unit': 'μs'},
            'retry_rate': {'min': 0.0, 'max': 1.0, 'unit': '%'},
            'packet_loss': {'min': 0.0, 'max': 1.0, 'unit': '%'}
        }

    def validate_signal_measurements(self, rssi: Optional[float] = None,
                                   snr: Optional[float] = None,
                                   noise_floor: Optional[float] = None) -> ValidationResult:
        """
        Validate signal strength measurements.

        Performs IEEE 802.11 compliance checks and physical plausibility tests.
        """
        result = ValidationResult()

        # RSSI validation
        if rssi is not None:
            if not isinstance(rssi, (int, float)):
                result.add_error("RSSI must be a numeric value")
            elif not (-90 <= rssi <= -20):
                result.add_error(f"RSSI {rssi}dBm is outside IEEE 802.11 range [-90, -20]dBm")
            elif rssi > -30:
                result.add_warning(f"RSSI {rssi}dBm unusually high, may indicate direct antenna connection")

        # SNR validation
        if snr is not None:
            if not isinstance(snr, (int, float)):
                result.add_error("SNR must be a numeric value")
            elif snr < 0:
                result.add_error(f"SNR {snr}dB cannot be negative")
            elif snr > 50:
                result.add_error(f"SNR {snr}dB exceeds IEEE 802.11 maximum 50dB")
            elif snr < 6:
                result.add_warning(f"SNR {snr}dB very low, may cause connectivity issues")
            elif snr > 40:
                result.add_warning(f"SNR {snr}dB unusually high, may indicate measurement error")

        # Noise floor validation
        if noise_floor is not None:
            if not isinstance(noise_floor, (int, float)):
                result.add_error("Noise floor must be a numeric value")
            elif not (-110 <= noise_floor <= -80):
                result.add_error(f"Noise floor {noise_floor}dBm outside typical range [-110, -80]dBm")
            elif noise_floor > -85:
                result.add_warning(f"Noise floor {noise_floor}dBm relatively high")

        # Cross-validation: SNR should be RSSI - noise_floor
        if rssi is not None and noise_floor is not None and snr is not None:
            expected_snr = rssi - noise_floor
            if abs(snr - expected_snr) > 2:  # Allow 2dB tolerance
                result.add_warning(f"SNR mismatch: measured {snr}dB, expected {expected_snr}dB from RSSI-noise")

        return result

    def validate_channel_parameters(self, channel: int, band: str = '2.4GHz') -> ValidationResult:
        """Validate WiFi channel parameters."""
        result = ValidationResult()

        if not isinstance(channel, int):
            result.add_error("Channel must be an integer")
            return result

        # Channel validation by band
        if band == '2.4GHz':
            if not (1 <= channel <= 14):
                result.add_error(f"2.4GHz channel {channel} not in valid range [1-14]")
        elif band == '5GHz':
            valid_5ghz_channels = [36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 149, 153, 157, 161]
            if channel not in valid_5ghz_channels:
                result.add_error(f"5GHz channel {channel} not in valid channels: {valid_5ghz_channels}")
        elif band == '6GHz':
            valid_6ghz_channels = list(range(1, 233, 4))  # 6GHz channels every 4
            if channel not in valid_6ghz_channels:
                result.add_error(f"6GHz channel {channel} not in valid range")
        else:
            result.add_warning(f"Unknown frequency band: {band}")

        # DFS channels warning (5GHz)
        dfs_channels = {52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144}
        if channel in dfs_channels:
            result.add_warning("Channel requires DFS (Dynamic Frequency Selection)")

        return result

    def validate_mcs_parameters(self, mcs_index: int,
                              protocol: str = '802.11ac') -> ValidationResult:
        """Validate MCS (Modulation Coding Scheme) parameters."""
        result = ValidationResult()

        if not isinstance(mcs_index, int):
            result.add_error("MCS index must be an integer")
            return result

        # MCS range validation by protocol
        mcs_ranges = {
            '802.11a': (0, 7),
            '802.11g': (0, 7),
            '802.11n': (0, 31),  # HT MCS 0-31
            '802.11ac': (0, 9),   # VHT MCS 0-9
            '802.11ax': (0, 11),  # HE MCS 0-11
            '802.11be': (0, 16)   # EHT MCS 0-16
        }

        if protocol not in mcs_ranges:
            result.add_warning(f"Unknown protocol: {protocol}, assuming 802.11ac range")
            min_mcs, max_mcs = 0, 9
        else:
            min_mcs, max_mcs = mcs_ranges[protocol]

        if not (min_mcs <= mcs_index <= max_mcs):
            result.add_error(f"MCS index {mcs_index} outside valid range [{min_mcs}-{max_mcs}] for {protocol}")

        # Efficiency check
        if mcs_index == 0:
            result.add_warning("MCS 0 indicates very poor link conditions")
        elif mcs_index >= max_mcs - 2:
            result.add_warning(f"MCS {mcs_index} is close to protocol maximum, link conditions excellent")

        return result

    def validate_performance_metrics(self, throughput: Optional[float] = None,
                                   packet_loss: Optional[float] = None,
                                   latency: Optional[float] = None,
                                   jitter: Optional[float] = None) -> ValidationResult:
        """Validate performance metrics."""
        result = ValidationResult()

        # Throughput validation
        if throughput is not None:
            if not isinstance(throughput, (int, float)):
                result.add_error("Throughput must be a numeric value")
            elif throughput < 0:
                result.add_error("Throughput cannot be negative")
            elif throughput == 0:
                result.add_warning("Zero throughput indicates connection failure")
            elif throughput > 10000:  # 10Gbps
                result.add_error("Throughput exceeds Wi-Fi 7 maximum (10Gbps)")

        # Packet loss validation
        if packet_loss is not None:
            if not isinstance(packet_loss, (int, float)):
                result.add_error("Packet loss must be a numeric value")
            elif not (0 <= packet_loss <= 1):
                result.add_error("Packet loss must be between 0 and 1")
            elif packet_loss > 0.5:
                result.add_error("Packet loss >50% indicates severe connectivity issues")
            elif packet_loss > 0.1:
                result.add_warning("Packet loss >10% indicates network problems")

        # Latency validation
        if latency is not None:
            if not isinstance(latency, (int, float)):
                result.add_error("Latency must be a numeric value")
            elif latency < 0:
                result.add_error("Latency cannot be negative")
            elif latency > 100000:  # 100ms
                result.add_error("Latency >100ms is unusable for real-time applications")
            elif latency > 50000:  # 50ms
                result.add_warning("Latency >50ms may cause application issues")

        # Jitter validation
        if jitter is not None:
            if not isinstance(jitter, (int, float)):
                result.add_error("Jitter must be a numeric value")
            elif jitter < 0:
                result.add_error("Jitter cannot be negative")
            elif jitter > latency:
                result.add_warning("Jitter higher than latency is unusual")

            if jitter > 20000:  # 20ms
                result.add_warning("Jitter >20ms may cause audio/video quality issues")

        return result

    def validate_bssid_mac(self, mac_address: str) -> ValidationResult:
        """Validate WiFi BSSID/MAC address format."""
        result = ValidationResult()

        if not isinstance(mac_address, str):
            result.add_error("MAC address must be a string")
            return result

        # Remove colons/hyphens for validation
        clean_mac = mac_address.replace(':', '').replace('-', '')

        # Check format
        if len(clean_mac) != 12:
            result.add_error(f"MAC address must be 12 hex digits, got {len(clean_mac)}")
            return result

        # Check hexadecimal
        try:
            int(clean_mac, 16)
        except ValueError:
            result.add_error("MAC address contains invalid hexadecimal characters")
            return result

        # Check for broadcast/multicast (IEEE bit)
        if clean_mac.startswith(('01', '03', '07', '0B', '0F', '33', '37')):
            result.add_warning("MAC address appears to be multicast/broadcast")

        # Check for locally administered address
        second_byte = int(clean_mac[1], 16)
        if second_byte & 0x02:
            result.add_warning("MAC address is locally administered (not globally unique)")

        return result

    def validate_timestamp_sequence(self, timestamps: List[datetime],
                                  max_time_gap: timedelta = timedelta(seconds=300)) -> ValidationResult:
        """Validate timestamp sequence for temporal consistency."""
        result = ValidationResult()

        if len(timestamps) < 2:
            return result

        # Sort timestamps
        sorted_ts = sorted(timestamps)
        gaps = []

        # Check for gaps and order
        for i in range(1, len(sorted_ts)):
            gap = sorted_ts[i] - sorted_ts[i-1]
            gaps.append(gap)

            if gap > max_time_gap:
                result.add_warning(f"Large time gap of {gap} detected between consecutive measurements")

            if gap.total_seconds() < 0:
                result.add_error("Timestamps are not in chronological order")

        # Check for duplicate timestamps
        unique_ts = set(str(ts) for ts in timestamps)
        if len(unique_ts) != len(timestamps):
            result.add_warning("Duplicate timestamps detected")

        # Statistical analysis of gaps
        gap_seconds = [gap.total_seconds() for gap in gaps]
        avg_gap = sum(gap_seconds) / len(gap_seconds)
        std_gap = math.sqrt(sum((g - avg_gap) ** 2 for g in gap_seconds) / len(gap_seconds))

        if std_gap / avg_gap > 0.5:  # High variability
            result.add_warning("Inconsistent measurement intervals detected")

        return result


class SchemaValidator:
    """
    JSON schema validator for structured data.

    Provides schema validation for events, metrics, and configuration data.
    """

    def __init__(self, schema_dir: str = "schemas"):
        self.schema_dir = Path(schema_dir)
        self.schemas = {}
        self.logger = logging.getLogger(__name__)

        # Load built-in schemas
        self._load_schemas()

    def _load_schemas(self):
        """Load JSON schemas from schema directory."""
        if not self.schema_dir.exists():
            # Create default schemas
            self._create_default_schemas()
            return

        schema_files = self.schema_dir.glob("*.json")
        for schema_file in schema_files:
            try:
                with open(schema_file, 'r') as f:
                    schema = json.load(f)
                schema_name = schema_file.stem
                self.schemas[schema_name] = schema
            except Exception as e:
                self.logger.error(f"Failed to load schema {schema_file}: {e}")

    def _create_default_schemas(self):
        """Create default validation schemas."""
        # Event schema
        event_schema = {
            "type": "object",
            "required": ["event_id", "event_type", "timestamp", "source_device"],
            "properties": {
                "event_id": {"type": "string", "pattern": "^[a-f0-9-]+$"},
                "event_type": {
                    "type": "string",
                    "enum": ["acceptance", "diagnostic", "neighbor_report", "system"]
                },
                "timestamp": {"type": "string", "format": "date-time"},
                "source_device": {"type": "string", "minLength": 1},
                "tags": {"type": "object"},
                "payload": {"type": "object"}
            }
        }

        # Acceptance event schema
        acceptance_schema = {
            **event_schema,
            "properties": {
                **event_schema["properties"],
                "event_type": {"const": "acceptance"},
                "payload": {
                    "type": "object",
                    "properties": {
                        "client_device": {"type": "string"},
                        "target_ap": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["accepted", "rejected", "blocked", "pending"]
                        }
                    },
                    "required": ["client_device", "target_ap"]
                }
            }
        }

        self.schemas = {
            'event': event_schema,
            'acceptance_event': acceptance_schema
        }

    def validate_data(self, data: Dict[str, Any], schema_name: str) -> ValidationResult:
        """
        Validate data against named schema.

        This is a simplified JSON schema validator. In production,
        consider using a full JSON Schema library like jsonschema.
        """
        result = ValidationResult()

        if schema_name not in self.schemas:
            result.add_error(f"Unknown schema: {schema_name}")
            return result

        schema = self.schemas[schema_name]

        # Validate required fields
        required_fields = schema.get('required', [])
        for field in required_fields:
            if field not in data:
                result.add_error(f"Required field '{field}' is missing")

        # Validate properties
        properties = schema.get('properties', {})
        for prop_name, prop_schema in properties.items():
            if prop_name in data:
                prop_value = data[prop_name]

                # Type validation
                expected_type = prop_schema.get('type')
                if expected_type and not self._validate_type(prop_value, expected_type):
                    result.add_error(f"Field '{prop_name}' must be of type {expected_type}")

                # Enum validation
                enum_values = prop_schema.get('enum')
                if enum_values and prop_value not in enum_values:
                    result.add_error(f"Field '{prop_name}' must be one of: {enum_values}")

                # Pattern validation
                pattern = prop_schema.get('pattern')
                if pattern and isinstance(prop_value, str):
                    if not re.match(pattern, prop_value):
                        result.add_error(f"Field '{prop_name}' does not match pattern: {pattern}")

                # Minimum length validation
                min_len = prop_schema.get('minLength')
                if min_len and isinstance(prop_value, (str, list)):
                    if len(prop_value) < min_len:
                        result.add_error(f"Field '{prop_name}' length must be at least {min_len}")

                # Constant validation
                const_value = prop_schema.get('const')
                if const_value is not None and prop_value != const_value:
                    result.add_error(f"Field '{prop_name}' must equal {const_value}")

        return result

    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """Validate value type."""
        type_map = {
            'string': str,
            'number': (int, float),
            'integer': int,
            'boolean': bool,
            'object': dict,
            'array': list
        }

        expected_python_type = type_map.get(expected_type)
        if expected_python_type:
            if isinstance(expected_python_type, tuple):
                return isinstance(value, expected_python_type)
            else:
                return isinstance(value, expected_python_type)

        return False


class RangeValidator:
    """
    Statistical range validator for outlier detection.

    Uses statistical methods to detect outliers and validate
    measurement ranges based on historical data.
    """

    def __init__(self, config_ranges: ValidationRanges):
        self.config_ranges = config_ranges
        self.historical_data = {}
        self.logger = logging.getLogger(__name__)

    def validate_measurement(self, metric: str, value: float,
                           context: Dict[str, Any] = None) -> ValidationResult:
        """
        Validate a measurement using statistical methods.

        Combines configuration ranges with statistical outlier detection.
        """
        result = ValidationResult()

        # Configuration range check
        if metric in self.config_ranges:
            range_config = self.config_ranges[metric]
            min_val = range_config['min']
            max_val = range_config['max']

            if not (min_val <= value <= max_val):
                result.add_error(f"Value {value} for {metric} outside configured range [{min_val}, {max_val}]")

        # Statistical outlier detection
        if metric in self.historical_data:
            historical = self.historical_data[metric]

            if len(historical) >= 10:  # Need minimum data points
                mean_val = sum(historical) / len(historical)
                std_val = math.sqrt(sum((x - mean_val) ** 2 for x in historical) / len(historical))

                # 3-sigma rule for outlier detection
                lower_bound = mean_val - 3 * std_val
                upper_bound = mean_val + 3 * std_val

                if not (lower_bound <= value <= upper_bound):
                    result.add_warning(f"Value {value} for {metric} is statistical outlier (±3σ range: [{lower_bound:.2f}, {upper_bound:.2f}])")

                # Chauvenet criterion for extreme outliers (more sensitive)
                if len(historical) >= 3:
                    deviation = abs(value - mean_val) / std_val if std_val > 0 else 0
                    if self._chauvenet_criterion(deviation, len(historical)):
                        result.add_error(f"Value {value} for {metric} fails Chauvenet criterion (extreme outlier)")

        # Update historical data
        if metric not in self.historical_data:
            self.historical_data[metric] = []
        self.historical_data[metric].append(value)

        # Limit historical data size
        if len(self.historical_data[metric]) > 1000:
            self.historical_data[metric] = self.historical_data[metric][-500:]  # Keep last 500

        return result

    def _chauvenet_criterion(self, deviation_score: float, sample_size: int) -> bool:
        """
        Apply Chauvenet criterion for outlier detection.

        Returns True if the value should be considered an outlier.
        """
        if sample_size < 3:
            return False

        # Chauvenet probability threshold for 0.5 probability (two-sided)
        prob_threshold = 0.5 / sample_size

        # Simplified approximation for normal distribution tail probability
        # For deviation_score > 3, this is highly conservative
        if deviation_score <= 2:
            return False
        elif deviation_score <= 3:
            return prob_threshold < 0.05  # 5% significance
        else:
            return True  # Extreme outliers

    def update_reference_ranges(self, metric: str, values: List[float]) -> None:
        """
        Update reference ranges for a metric based on new measurements.

        This is useful for adaptive validation as conditions change.
        """
        if not values:
            return

        mean_val = sum(values) / len(values)
        std_val = math.sqrt(sum((x - mean_val) ** 2 for x in values) / len(values))

        # Set conservative 4-sigma range for configuration
        min_val = max(self.config_ranges.get(metric, {}).get('min', -float('inf')),
                     mean_val - 4 * std_val)
        max_val = min(self.config_ranges.get(metric, {}).get('max', float('inf')),
                     mean_val + 4 * std_val)

        if metric not in self.config_ranges:
            self.config_ranges[metric] = {}

        self.config_ranges[metric]['min'] = min_val
        self.config_ranges[metric]['max'] = max_val

        self.logger.info(f"Updated reference range for {metric}: [{min_val:.2f}, {max_val:.2f}]")

    def get_distribution_stats(self, metric: str) -> Optional[Dict[str, float]]:
        """Get distribution statistics for a metric."""
        if metric not in self.historical_data:
            return None

        values = self.historical_data[metric]
        if len(values) < 2:
            return None

        return {
            'count': len(values),
            'mean': sum(values) / len(values),
            'median': sorted(values)[len(values) // 2],
            'std_dev': math.sqrt(sum((x - sum(values)/len(values))**2 for x in values) / len(values)),
            'min': min(values),
            'max': max(values),
            'q25': sorted(values)[int(len(values) * 0.25)],
            'q75': sorted(values)[int(len(values) * 0.75)]
        }
