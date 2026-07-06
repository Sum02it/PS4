"""
Event models for WiFi RRM monitoring system.

Provides structured events for device acceptance, neighbor reports, and diagnostics
with proper IEEE 802.11 compliance and statistical tracking.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Optional, Any, Union
from datetime import datetime
import uuid


class EventType(Enum):
    """Types of events in the WiFi RRM monitoring system."""
    ACCEPTANCE = "acceptance"
    NEIGHBOR_REPORT = "neighbor_report"
    DIAGNOSTIC = "diagnostic"
    SYSTEM = "system"


class AcceptanceStatus(Enum):
    """Device acceptance outcomes."""
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    BLOCKED = "blocked"
    PENDING = "pending"


class RejectionReason(Enum):
    """Reasons for device rejection."""
    AUTHENTICATION_FAILED = "authentication_failed"
    CAPABILITY_MISMATCH = "capability_mismatch"
    POLICY_VIOLATION = "policy_violation"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    SECURITY_VIOLATION = "security_violation"
    BLACKLISTED = "blacklisted"
    UNKNOWN = "unknown"


@dataclass
class Event:
    """
    Base event class for all RRM monitoring events.

    All events share common metadata and payload structure.
    """
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType = EventType.SYSTEM
    timestamp: datetime = field(default_factory=datetime.now)
    source_device: str = ""  # Device that generated the event

    # Event metadata
    version: str = "1.0"
    priority: str = "normal"  # low, normal, high, critical
    tags: Dict[str, str] = field(default_factory=dict)

    # Event payload (to be defined by subclasses)
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate event structure."""
        if not self.source_device.strip():
            raise ValueError("source_device cannot be empty")

        valid_priorities = ["low", "normal", "high", "critical"]
        if self.priority not in valid_priorities:
            raise ValueError(f"Invalid priority: {self.priority}. Must be one of {valid_priorities}")

    @property
    def is_expired(self) -> bool:
        """Check if event has expired (5 minutes old by default)."""
        return (datetime.now() - self.timestamp).total_seconds() > 300

    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary for serialization."""
        return {
            'event_id': self.event_id,
            'event_type': self.event_type.value,
            'timestamp': self.timestamp.isoformat(),
            'source_device': self.source_device,
            'version': self.version,
            'priority': self.priority,
            'tags': self.tags,
            'payload': self.payload
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Event':
        """Create event from dictionary."""
        # Convert string timestamp back to datetime
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        data['event_type'] = EventType(data['event_type'])
        return cls(**data)


@dataclass
class AcceptanceEvent(Event):
    """
    Device acceptance/rejection event.

    Tracks device onboarding attempts, acceptance rates, and rejection reasons
    for WiFi network access control and monitoring.
    """
    event_type: EventType = EventType.ACCEPTANCE

    # Acceptance-specific fields
    client_device: str = ""  # Device attempting to join
    target_ap: str = ""       # Access point being joined
    status: AcceptanceStatus = AcceptanceStatus.PENDING

    # Detailed rejection information
    rejection_reason: Optional[RejectionReason] = None
    rejection_details: Optional[str] = None

    # Connection parameters
    requested_channel: Optional[int] = None
    requested_ssid: Optional[str] = None
    authentication_method: Optional[str] = None

    # Security details
    security_enabled: bool = True
    encryption_type: Optional[str] = None
    psk_length: Optional[int] = None

    # Performance metrics at acceptance
    signal_strength_dbm: Optional[float] = None
    noise_floor_dbm: Optional[float] = None
    snr_db: Optional[float] = None

    # Policy and QoS information
    access_policy: Optional[str] = None
    qos_profile: Optional[str] = None
    bandwidth_limit_mbps: Optional[float] = None

    def __post_init__(self):
        """Validate acceptance event."""
        super().__post_init__()

        if self.status == AcceptanceStatus.REJECTED and not self.rejection_reason:
            raise ValueError("Rejection reason required when status is REJECTED")

        if self.client_device and not self.target_ap:
            raise ValueError("target_ap required when client_device is specified")

        # Validate signal measurements
        if self.signal_strength_dbm and not (-100 <= self.signal_strength_dbm <= -20):
            raise ValueError(f"Invalid RSSI: {self.signal_strength_dbm}")

        if self.snr_db and self.snr_db < 0:
            raise ValueError(f"SNR cannot be negative: {self.snr_db}")

    @property
    def was_successful(self) -> bool:
        """Check if acceptance was successful."""
        return self.status == AcceptanceStatus.ACCEPTED

    @property
    def requires_action(self) -> bool:
        """Check if event requires administrative action."""
        return (self.status == AcceptanceStatus.REJECTED and
                self.rejection_reason in [RejectionReason.SECURITY_VIOLATION,
                                         RejectionReason.POLICY_VIOLATION])

    @property
    def connection_quality_rating(self) -> str:
        """Rate connection quality at acceptance."""
        if self.snr_db is None:
            return "unknown"

        if self.snr_db >= 30:
            return "excellent"
        elif self.snr_db >= 25:
            return "good"
        elif self.snr_db >= 15:
            return "fair"
        else:
            return "poor"

    def mark_accepted(self, **kwargs):
        """Mark event as accepted with optional metadata."""
        self.status = AcceptanceStatus.ACCEPTED
        self.rejection_reason = None
        self.rejection_details = None
        for key, value in kwargs.items():
            setattr(self, key, value)

    def mark_rejected(self, reason: RejectionReason, details: str = None):
        """Mark event as rejected."""
        self.status = AcceptanceStatus.REJECTED
        self.rejection_reason = reason
        self.rejection_details = details

    def to_dict(self) -> Dict[str, Any]:
        """Convert acceptance event to dictionary."""
        base_dict = super().to_dict()
        acceptance_dict = {
            'client_device': self.client_device,
            'target_ap': self.target_ap,
            'status': self.status.value,
            'rejection_reason': self.rejection_reason.value if self.rejection_reason else None,
            'rejection_details': self.rejection_details,
            'requested_channel': self.requested_channel,
            'requested_ssid': self.requested_ssid,
            'authentication_method': self.authentication_method,
            'security_enabled': self.security_enabled,
            'encryption_type': self.encryption_type,
            'psk_length': self.psk_length,
            'signal_strength_dbm': self.signal_strength_dbm,
            'noise_floor_dbm': self.noise_floor_dbm,
            'snr_db': self.snr_db,
            'access_policy': self.access_policy,
            'qos_profile': self.qos_profile,
            'bandwidth_limit_mbps': self.bandwidth_limit_mbps,
            'was_successful': self.was_successful,
            'requires_action': self.requires_action,
            'connection_quality_rating': self.connection_quality_rating
        }
        return {**base_dict, **acceptance_dict}


@dataclass
class NeighborReportEvent(Event):
    """
    802.11k neighbor report event.

    Contains neighbor report data with signal metrics, capability information,
    and ranking calculations for radio resource management.
    """
    event_type: EventType = EventType.NEIGHBOR_REPORT

    # Target device and reporting AP
    target_device: str = ""
    reporting_ap: str = ""

    # Neighbor list from 802.11k report
    neighbors: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Report metadata
    report_mode: str = "active"  # active, passive, beacon_table
    measurement_duration_ms: Optional[int] = None
    channel_list: List[int] = field(default_factory=list)

    # Global report parameters
    operating_class: Optional[int] = None
    measurement_token: Optional[int] = None

    def __post_init__(self):
        """Validate neighbor report event."""
        super().__post_init__()

        if not self.target_device.strip():
            raise ValueError("target_device cannot be empty")
        if not self.reporting_ap.strip():
            raise ValueError("reporting_ap cannot be empty")

        valid_modes = ["active", "passive", "beacon_table"]
        if self.report_mode not in valid_modes:
            raise ValueError(f"Invalid report mode: {self.report_mode}")

        if self.measurement_duration_ms and self.measurement_duration_ms < 0:
            raise ValueError("Measurement duration cannot be negative")

    @property
    def neighbor_count(self) -> int:
        """Get number of neighbors in report."""
        return len(self.neighbors)

    @property
    def best_neighbor_bssid(self) -> Optional[str]:
        """Get BSSID of neighbor with best RSSI."""
        if not self.neighbors:
            return None

        best_bssid = None
        best_rssi = -100

        for bssid, info in self.neighbors.items():
            rssi = info.get('rssi', -100)
            if rssi > best_rssi:
                best_rssi = rssi
                best_bssid = bssid

        return best_bssid

    @property
    def avg_neighbor_rssi(self) -> Optional[float]:
        """Calculate average RSSI across all neighbors."""
        if not self.neighbors:
            return None

        rssis = [info.get('rssi', -100) for info in self.neighbors.values() if 'rssi' in info]
        return sum(rssis) / len(rssis) if rssis else None

    def add_neighbor(self, bssid: str, **kwargs):
        """Add a neighbor to the report."""
        if bssid not in self.neighbors:
            self.neighbors[bssid] = {}

        self.neighbors[bssid].update(kwargs)
        self.neighbors[bssid]['last_updated'] = datetime.now().isoformat()

    def get_neighbor_info(self, bssid: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific neighbor."""
        return self.neighbors.get(bssid)

    def to_dict(self) -> Dict[str, Any]:
        """Convert neighbor report event to dictionary."""
        base_dict = super().to_dict()
        neighbor_dict = {
            'target_device': self.target_device,
            'reporting_ap': self.reporting_ap,
            'neighbors': self.neighbors,
            'report_mode': self.report_mode,
            'measurement_duration_ms': self.measurement_duration_ms,
            'channel_list': self.channel_list,
            'operating_class': self.operating_class,
            'measurement_token': self.measurement_token,
            'neighbor_count': self.neighbor_count,
            'best_neighbor_bssid': self.best_neighbor_bssid,
            'avg_neighbor_rssi': self.avg_neighbor_rssi
        }
        return {**base_dict, **neighbor_dict}


@dataclass
class DiagnosticEvent(Event):
    """
    Diagnostic event for multi-metric analysis.

    Contains MCS analysis, ACK timing measurements, retry asymmetry detection,
    and other performance diagnostics for WiFi troubleshooting.
    """
    event_type: EventType = EventType.DIAGNOSTIC

    # Target device for diagnostics
    target_device: str = ""
    source_ap: str = ""

    # MCS (Modulation Coding Scheme) analysis
    mcs_index: Optional[int] = None
    mcs_modulation: Optional[str] = None
    mcs_coding_rate: Optional[str] = None
    max_mcs_supported: Optional[int] = None

    # ACK timing and retry analysis
    avg_ack_time_us: Optional[float] = None
    ack_timeout_count: int = 0
    retry_count: int = 0
    max_retries_exceeded_count: int = 0

    # Signal quality metrics
    rssi_dbm: Optional[float] = None
    noise_floor_dbm: Optional[float] = None
    snr_db: Optional[float] = None
    interference_level: Optional[float] = None

    # Throughput and performance
    throughput_mbps: Optional[float] = None
    packet_loss_rate: Optional[float] = None  # 0.0 to 1.0
    retransmission_rate: Optional[float] = None  # 0.0 to 1.0

    # Channel and airtime
    channel_utilization_percent: Optional[float] = None
    airtime_percentage: Optional[float] = None
    co_channel_interference: Optional[float] = None

    # QoS metrics
    priority_queue_usage: Dict[str, float] = field(default_factory=dict)  # Voice, Video, etc.
    jitter_us: Optional[float] = None
    latency_us: Optional[float] = None

    def __post_init__(self):
        """Validate diagnostic event."""
        super().__post_init__()

        if not self.target_device.strip():
            raise ValueError("target_device cannot be empty")

        # Validate ranges
        if self.packet_loss_rate and not (0.0 <= self.packet_loss_rate <= 1.0):
            raise ValueError("Packet loss rate must be between 0.0 and 1.0")

        if self.retransmission_rate and not (0.0 <= self.retransmission_rate <= 1.0):
            raise ValueError("Retransmission rate must be between 0.0 and 1.0")

        if self.channel_utilization_percent and not (0.0 <= self.channel_utilization_percent <= 100.0):
            raise ValueError("Channel utilization must be between 0.0 and 100.0")

        if self.airtime_percentage and not (0.0 <= self.airtime_percentage <= 100.0):
            raise ValueError("Airtime percentage must be between 0.0 and 100.0")

    @property
    def connection_quality_score(self) -> float:
        """Calculate overall connection quality score (0.0 to 1.0)."""
        scores = []

        # RSSI score (weight: 0.25)
        if self.rssi_dbm is not None:
            rssi_score = max(0.0, min(1.0, (self.rssi_dbm + 100) / 50))  # -100dBm = 0, -50dBm = 1
            scores.append(rssi_score)

        # SNR score (weight: 0.25)
        if self.snr_db is not None:
            snr_score = max(0.0, min(1.0, self.snr_db / 40))  # 0dB = 0, 40dB = 1
            scores.append(snr_score)

        # Packet loss score (weight: 0.2)
        if self.packet_loss_rate is not None:
            loss_score = max(0.0, 1.0 - self.packet_loss_rate * 2)  # 0% loss = 1, 50% loss = 0
            scores.append(loss_score)

        # Retransmission score (weight: 0.15)
        if self.retransmission_rate is not None:
            retry_score = max(0.0, 1.0 - self.retransmission_rate * 5)  # 0% retry = 1, 20% retry = 0
            scores.append(retry_score)

        # Channel utilization score (weight: 0.15)
        if self.channel_utilization_percent is not None:
            util_score = max(0.0, (100 - self.channel_utilization_percent) / 100)  # 0% util = 1, 100% util = 0
            scores.append(util_score)

        return sum(scores) / len(scores) if scores else 0.5

    @property
    def has_retry_asymmetry(self) -> bool:
        """Check for retry asymmetry (common WiFi issue)."""
        if self.retransmission_rate is None or self.avg_ack_time_us is None:
            return False

        # High retransmission with short ACK times suggests client-side issues
        return (self.retransmission_rate > 0.1 and
                self.avg_ack_time_us < 50 and
                self.max_retries_exceeded_count > 5)

    @property
    def mcs_efficiency(self) -> Optional[float]:
        """Calculate MCS efficiency compared to theoretical maximum."""
        if self.mcs_index is None or self.max_mcs_supported is None:
            return None

        return self.mcs_index / self.max_mcs_supported

    @property
    def needs_optimization(self) -> bool:
        """Check if connection needs optimization."""
        return (self.connection_quality_score < 0.7 or
                self.has_retry_asymmetry or
                self.channel_utilization_percent and self.channel_utilization_percent > 80)

    def update_mcs_info(self, index: int, modulation: str, coding_rate: str):
        """Update MCS information."""
        self.mcs_index = index
        self.mcs_modulation = modulation
        self.mcs_coding_rate = coding_rate

    def update_performance_metrics(self, rssi: float, throughput: float, packet_loss: float):
        """Update performance metrics."""
        self.rssi_dbm = rssi
        self.throughput_mbps = throughput
        self.packet_loss_rate = packet_loss

    def to_dict(self) -> Dict[str, Any]:
        """Convert diagnostic event to dictionary."""
        base_dict = super().to_dict()
        diagnostic_dict = {
            'target_device': self.target_device,
            'source_ap': self.source_ap,
            'mcs_index': self.mcs_index,
            'mcs_modulation': self.mcs_modulation,
            'mcs_coding_rate': self.mcs_coding_rate,
            'max_mcs_supported': self.max_mcs_supported,
            'avg_ack_time_us': self.avg_ack_time_us,
            'ack_timeout_count': self.ack_timeout_count,
            'retry_count': self.retry_count,
            'max_retries_exceeded_count': self.max_retries_exceeded_count,
            'rssi_dbm': self.rssi_dbm,
            'noise_floor_dbm': self.noise_floor_dbm,
            'snr_db': self.snr_db,
            'interference_level': self.interference_level,
            'throughput_mbps': self.throughput_mbps,
            'packet_loss_rate': self.packet_loss_rate,
            'retransmission_rate': self.retransmission_rate,
            'channel_utilization_percent': self.channel_utilization_percent,
            'airtime_percentage': self.airtime_percentage,
            'co_channel_interference': self.co_channel_interference,
            'priority_queue_usage': self.priority_queue_usage,
            'jitter_us': self.jitter_us,
            'latency_us': self.latency_us,
            'connection_quality_score': self.connection_quality_score,
            'has_retry_asymmetry': self.has_retry_asymmetry,
            'mcs_efficiency': self.mcs_efficiency,
            'needs_optimization': self.needs_optimization
        }
        return {**base_dict, **diagnostic_dict}
