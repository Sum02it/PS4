"""
Device identity and client management models.

Defines client identity tracking, device profiling, and WiFi capability
management with historical state tracking.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from datetime import datetime


class DeviceType(Enum):
    """Types of WiFi devices."""
    CLIENT_STATION = "client_station"
    ACCESS_POINT = "access_point"
    MESH_NODE = "mesh_node"
    EXTENDER = "extender"
    BRIDGE = "bridge"


class WiFiStandard(Enum):
    """WiFi standards supported."""
    B = "802.11b"
    G = "802.11g"
    N = "802.11n"
    AC = "802.11ac"
    AX = "802.11ax"
    BE = "802.11be"


class SecurityProtocol(Enum):
    """WiFi security protocols."""
    WEP = "WEP"
    WPA = "WPA"
    WPA2 = "WPA2"
    WPA3 = "WPA3"
    OPEN = "OPEN"


@dataclass
class WiFiCapabilities:
    """WiFi capabilities and supported features."""

    standards_supported: Set[WiFiStandard] = field(default_factory=set)
    max_mcs_supported: int = 7  # Default 802.11n
    ht_capabilities: bool = False  # High Throughput
    vht_capabilities: bool = False  # Very High Throughput
    he_capabilities: bool = False  # High Efficiency (WiFi 6)
    eht_capabilities: bool = False  # Extremely High Throughput (WiFi 7)

    # MIMO and antenna info
    mimo_streams_supported: int = 1
    max_tx_streams: int = 1
    max_rx_streams: int = 1

    # Other capabilities
    beamforming_supported: bool = False
    mu_mimo_supported: bool = False
    ofdma_supported: bool = False

    # Operating bands
    bands_2_4ghz: bool = True
    bands_5ghz: bool = False
    bands_6ghz: bool = False
    bands_60ghz: bool = False

    # Channel widths supported (MHz)
    channel_widths: Set[int] = field(default_factory=lambda: {20, 40})

    # STBC and LDPC support
    stbc_supported: bool = False
    ldpc_supported: bool = False

    def __post_init__(self):
        """Initialize capabilities based on standards."""
        self._infer_capabilities_from_standards()

    def _infer_capabilities_from_standards(self):
        """Infer capabilities from supported WiFi standards."""
        if WiFiStandard.AC in self.standards_supported:
            self.vht_capabilities = True
            self.mimo_streams_supported = max(self.mimo_streams_supported, 4)
            self.bands_5ghz = True
            self.channel_widths.add(80)

        if WiFiStandard.AX in self.standards_supported:
            self.he_capabilities = True
            self.mu_mimo_supported = True
            self.ofdma_supported = True
            self.bands_6ghz = True
            self.channel_widths.update([160, 320])

        if WiFiStandard.BE in self.standards_supported:
            self.eht_capabilities = True
            self.mimo_streams_supported = max(self.mimo_streams_supported, 16)

        # Update channel widths based on MIMO
        if self.mimo_streams_supported >= 2:
            self.ht_capabilities = True
            self.beamforming_supported = True
            self.stbc_supported = True
            self.ldpc_supported = True

    def is_capable_of_standard(self, standard: WiFiStandard) -> bool:
        """Check if device supports specific WiFi standard."""
        return standard in self.standards_supported

    def supports_channel_width(self, width_mhz: int) -> bool:
        """Check if device supports specific channel width."""
        return width_mhz in self.channel_widths

    def get_max_channel_width(self, band: str) -> int:
        """Get maximum supported channel width for given band."""
        widths = list(self.channel_widths)
        if band == "2.4":
            return 40  # 2.4GHz typically limited to 40MHz
        elif band == "5":
            if 160 in widths:
                return 160
            elif 80 in widths:
                return 80
        elif band == "6":
            return 320 if 320 in widths else 160
        return max(widths) if widths else 20


@dataclass
class DeviceIdentity:
    """Base device identity information."""

    device_id: str
    device_type: DeviceType
    mac_address: str

    # Basic identification
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    firmware_version: Optional[str] = None
    hardware_version: Optional[str] = None

    # Operational data
    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: Optional[datetime] = None
    online_status: bool = False

    # Location and hierarchy
    associated_ap: Optional[str] = None  # BSSID of associated AP
    bssid: Optional[str] = None  # For APs and infrastructure devices
    ssid: Optional[str] = None
    channel: Optional[int] = None

    # QoS and policy
    qos_profile: Optional[str] = None
    bandwidth_limit_mbps: Optional[float] = None
    priority_queue: str = "default"

    # Historical tracking
    connection_history: List[Dict[str, Any]] = field(default_factory=list)
    roaming_events: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        """Validate device identity."""
        if not self.mac_address:
            raise ValueError("MAC address is required")

        # Normalize MAC address format
        self.mac_address = self.mac_address.upper().replace('-', ':')

        if self.device_type == DeviceType.ACCESS_POINT and not self.bssid:
            self.bssid = self.mac_address

    @property
    def is_ap(self) -> bool:
        """Check if device is an access point."""
        return self.device_type == DeviceType.ACCESS_POINT

    @property
    def is_client(self) -> bool:
        """Check if device is a client station."""
        return self.device_type == DeviceType.CLIENT_STATION

    @property
    def uptime_seconds(self) -> Optional[float]:
        """Calculate device uptime in seconds."""
        if not self.last_seen or not self.online_status:
            return None
        return (self.last_seen - self.first_seen).total_seconds()

    @property
    def connection_count(self) -> int:
        """Get total number of connections."""
        return len(self.connection_history)

    def update_online_status(self, online: bool):
        """Update online status and last seen timestamp."""
        self.online_status = online
        if online:
            self.last_seen = datetime.now()

    def record_connection(self, connection_data: Dict[str, Any]):
        """Record a connection event."""
        connection_entry = {
            'timestamp': datetime.now(),
            'type': 'connection'
        }
        connection_entry.update(connection_data)

        self.connection_history.append(connection_entry)

        # Keep only last 1000 entries
        if len(self.connection_history) > 1000:
            self.connection_history = self.connection_history[-1000:]

    def record_roaming(self, from_ap: str, to_ap: str,
                      roaming_reason: str = "unknown"):
        """Record a roaming event."""
        roaming_entry = {
            'timestamp': datetime.now(),
            'from_ap': from_ap,
            'to_ap': to_ap,
            'reason': roaming_reason
        }

        self.roaming_events.append(roaming_entry)

        # Keep only last 500 entries
        if len(self.roaming_events) > 500:
            self.roaming_events = self.roaming_events[-500:]

    @property
    def roaming_count(self) -> int:
        """Get total number of roaming events."""
        return len(self.roaming_events)

    @property
    def avg_connection_duration_minutes(self) -> Optional[float]:
        """Calculate average connection duration."""
        if not self.connection_history:
            return None

        durations = []
        prev_connect_time = None

        for event in self.connection_history:
            if event['type'] == 'connection':
                if prev_connect_time:
                    # Calculate duration from previous connection
                    duration = (event['timestamp'] - prev_connect_time).total_seconds() / 60
                    if duration > 0 and duration < 1440:  # Cap at 24 hours
                        durations.append(duration)
                prev_connect_time = event['timestamp']

        return sum(durations) / len(durations) if durations else None


@dataclass
class ClientIdentity(DeviceIdentity):
    """Specific identity for client stations."""

    device_type: DeviceType = DeviceType.CLIENT_STATION

    # Client-specific capabilities
    wifi_capabilities: WiFiCapabilities = field(default_factory=WiFiCapabilities)

    # Connection state
    ip_address: Optional[str] = None
    ipv6_address: Optional[str] = None

    # Authentication
    username: Optional[str] = None
    security_protocol: SecurityProtocol = SecurityProtocol.WPA2

    # Performance tracking
    avg_throughput_mbps: float = 0.0
    avg_latency_ms: float = 0.0

    # Mobility patterns
    roaming_count: int = 0
    preferred_channels: List[int] = field(default_factory=list)

    # Device capabilities
    supports_11r: bool = False  # Fast roaming
    supports_11v: bool = False  # BSS Transition Management
    supports_11k: bool = False  # Neighbor reports
    supports_11w: bool = False  # Protected Management Frames

    # Application usage
    application_profiles: List[str] = field(default_factory=list)

    def __post_init__(self):
        """Initialize client-specific attributes."""
        super().__post_init__()

        # Update capabilities based on standard support
        if self.supports_11r:
            self.wifi_capabilities.standards_supported.add(WiFiStandard.N)
        if self.supports_11k:
            self.wifi_capabilities.standards_supported.add(WiFiStandard.N)
        if self.supports_11v:
            self.wifi_capabilities.standards_supported.add(WiFiStandard.N)

    @property
    def is_enterprise_client(self) -> bool:
        """Check if client uses enterprise authentication."""
        return self.username is not None

    @property
    def is_high_performance(self) -> bool:
        """Check if client is classified as high performance."""
        return (self.avg_throughput_mbps > 100 and
                self.wifi_capabilities.mimo_streams_supported >= 2 and
                WiFiStandard.AC in self.wifi_capabilities.standards_supported)

    @property
    def roaming_frequency(self) -> float:
        """Calculate roaming frequency per hour."""
        if not self.roaming_count or not self.uptime_seconds:
            return 0.0
        uptime_hours = self.uptime_seconds / 3600
        return self.roaming_count / uptime_hours if uptime_hours > 0 else 0.0

    def update_performance_metrics(self, throughput: float, latency: float):
        """Update performance tracking."""
        # Exponential moving average update
        alpha = 0.1  # Smoothing factor

        if self.avg_throughput_mbps == 0:
            self.avg_throughput_mbps = throughput
        else:
            self.avg_throughput_mbps = (1 - alpha) * self.avg_throughput_mbps + alpha * throughput

        if self.avg_latency_ms == 0:
            self.avg_latency_ms = latency
        else:
            self.avg_latency_ms = (1 - alpha) * self.avg_latency_ms + alpha * latency

    def add_application_profile(self, app_profile: str):
        """Add application usage profile."""
        if app_profile not in self.application_profiles:
            self.application_profiles.append(app_profile)

        # Keep only last 10 profiles
        if len(self.application_profiles) > 10:
            self.application_profiles = self.application_profiles[-10:]
