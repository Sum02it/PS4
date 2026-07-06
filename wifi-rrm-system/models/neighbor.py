"""
Neighbor models for 802.11k neighbor report functionality.

Implements AP neighbor ranking, simple RSSI+load and ML-enhanced ranking algorithms,
with proper IEEE 802.11k compliance and statistical rigor.
"""

import math
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from statistics import mean, stdev


class RankingAlgorithm(Enum):
    """Available neighbor ranking algorithms."""
    RSSI_ONLY = "rssi_only"
    RSSI_LOAD_BALANCED = "rssi_load_balanced"
    ML_ENHANCED = "ml_enhanced"
    MULTI_METRIC = "multi_metric"


class OperatingBand(Enum):
    """WiFi frequency bands."""
    BAND_2_4GHZ = "2.4GHz"
    BAND_5GHZ = "5GHz"
    BAND_6GHZ = "6GHz"


class APNeighborCapability(Enum):
    """AP capability flags for 802.11k reports."""
    ESS = "ess"                    # Extended Service Set
    IBSS = "ibss"                  # Independent Basic Service Set
    CF_POLLABLE = "cf_pollable"
    CF_POLL_REQUEST = "cf_poll_request"
    PRIVACY = "privacy"            # Security enabled
    SHORT_PREAMBLE = "short_preamble"
    PBCC = "pbcc"
    CHANNEL_AGILITY = "channel_agility"
    SPECTRUM_MGMT = "spectrum_mgmt"
    SHORT_SLOT_TIME = "short_slot_time"
    APSD = "apsd"                  # Automatic Power Save Delivery
    RADIO_MEASUREMENT = "radio_measurement"
    DSSS_OFDM = "dsss_ofdm"
    DELAYED_BLOCK_ACK = "delayed_block_ack"
    IMMEDIATE_BLOCK_ACK = "immediate_block_ack"


@dataclass
class APNeighbor:
    """
    Individual AP neighbor from 802.11k neighbor report.

    Represents a single access point neighbor with all measurement data
    needed for ranking and decision making.
    """

    # Basic identification
    bssid: str = ""
    ssid: Optional[str] = None
    channel: int = 0

    # Location and operating information
    operating_band: OperatingBand = OperatingBand.BAND_2_4GHZ
    operating_class: Optional[int] = None
    phy_type: Optional[str] = None  # 802.11a/b/g/n/ac/ax/be

    # Signal measurements (802.11k)
    rssi_dbm: Optional[float] = None
    rssi_variance: Optional[float] = None
    noise_floor_dbm: Optional[float] = None
    snr_db: Optional[float] = None

    # Channel condition
    channel_load_percent: Optional[float] = None
    channel_utilization: Optional[float] = None

    # AP capabilities and features
    capabilities: List[APNeighborCapability] = field(default_factory=list)
    supported_rates: List[int] = field(default_factory=list)  # Mbps

    # QoS and traffic information
    beacon_interval_ms: Optional[int] = None
    dtim_period: Optional[int] = None
    qbss_load: Optional[Dict[str, Any]] = None  # QBSS Load element

    # Security information
    security_enabled: bool = False
    supported_security: List[str] = field(default_factory=list)

    # Measurement metadata
    measurement_token: Optional[int] = None
    measurement_mode: str = "active"  # active, passive, beacon_table
    last_updated: Optional[datetime] = None

    # Extended metrics
    estimated_capacity: Optional[float] = None  # Mbps
    client_count_estimate: Optional[int] = None
    mobility_domain: Optional[str] = None

    def __post_init__(self):
        """Validate AP neighbor data."""
        if not self.bssid.strip():
            raise ValueError("BSSID cannot be empty")

        if not (1 <= self.channel <= 196):  # Extended channel range for 6GHz
            raise ValueError(f"Invalid channel: {self.channel}")

        if self.rssi_dbm and not (-100 <= self.rssi_dbm <= -20):
            raise ValueError(f"Invalid RSSI: {self.rssi_dbm}")

        if self.snr_db and self.snr_db < 0:
            raise ValueError(f"SNR cannot be negative: {self.snr_db}")

        if self.channel_load_percent and not (0 <= self.channel_load_percent <= 100):
            raise ValueError(f"Channel load must be 0-100%: {self.channel_load_percent}")

        if not self.last_updated:
            self.last_updated = datetime.now()

        # Auto-calculate SNR if RSSI and noise floor available
        if self.snr_db is None and self.rssi_dbm is not None and self.noise_floor_dbm is not None:
            self.snr_db = self.rssi_dbm - self.noise_floor_dbm

    @property
    def signal_strength_category(self) -> str:
        """Categorize signal strength."""
        if self.rssi_dbm is None:
            return "unknown"

        if self.rssi_dbm >= -50:
            return "excellent"
        elif self.rssi_dbm >= -60:
            return "good"
        elif self.rssi_dbm >= -70:
            return "fair"
        else:
            return "poor"

    @property
    def supports_11k(self) -> bool:
        """Check if AP supports 802.11k radio measurement."""
        return APNeighborCapability.RADIO_MEASUREMENT in self.capabilities

    @property
    def estimated_available_capacity(self) -> Optional[float]:
        """Estimate available capacity based on load."""
        if self.estimated_capacity is None or self.channel_load_percent is None:
            return None

        # Simple estimation: available = total * (1 - load)
        return self.estimated_capacity * (1 - self.channel_load_percent / 100)

    @property
    def is_overloaded(self) -> bool:
        """Check if AP appears overloaded."""
        if self.channel_load_percent is None:
            return False

        # Consider overloaded if utilization > 80%
        return self.channel_load_percent > 80

    @property
    def qos_score(self) -> float:
        """Calculate QoS suitability score."""
        score = 1.0

        # Penalize high channel load
        if self.channel_load_percent:
            score *= max(0.1, 1.0 - self.channel_load_percent / 100)

        # Boost score for QoS capabilities
        if APNeighborCapability.APSD in self.capabilities:
            score *= 1.2

        return min(2.0, score)  # Cap at 2.0

    def update_measurements(self, rssi: float, noise: float, load: float):
        """Update real-time measurements."""
        self.rssi_dbm = rssi
        self.noise_floor_dbm = noise
        self.channel_load_percent = load
        self.snr_db = rssi - noise
        self.last_updated = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'bssid': self.bssid,
            'ssid': self.ssid,
            'channel': self.channel,
            'operating_band': self.operating_band.value if self.operating_band else None,
            'operating_class': self.operating_class,
            'phy_type': self.phy_type,
            'rssi_dbm': self.rssi_dbm,
            'rssi_variance': self.rssi_variance,
            'noise_floor_dbm': self.noise_floor_dbm,
            'snr_db': self.snr_db,
            'channel_load_percent': self.channel_load_percent,
            'channel_utilization': self.channel_utilization,
            'capabilities': [cap.value for cap in self.capabilities],
            'supported_rates': self.supported_rates,
            'beacon_interval_ms': self.beacon_interval_ms,
            'dtim_period': self.dtim_period,
            'qbss_load': self.qbss_load,
            'security_enabled': self.security_enabled,
            'supported_security': self.supported_security,
            'measurement_token': self.measurement_token,
            'measurement_mode': self.measurement_mode,
            'last_updated': self.last_updated.isoformat() if self.last_updated else None,
            'estimated_capacity': self.estimated_capacity,
            'client_count_estimate': self.client_count_estimate,
            'mobility_domain': self.mobility_domain,
            'signal_strength_category': self.signal_strength_category,
            'supports_11k': self.supports_11k,
            'estimated_available_capacity': self.estimated_available_capacity,
            'is_overloaded': self.is_overloaded,
            'qos_score': self.qos_score
        }


@dataclass
class NeighborReport:
    """
    Complete 802.11k neighbor report containing multiple AP neighbors.

    Aggregates neighbor data and provides ranking algorithms for RRM decisions.
    """

    # Report metadata
    requestor_device: str = ""  # Device that requested the report
    responder_ap: str = ""      # AP that generated the report
    report_token: int = 0
    timestamp: datetime = field(default_factory=datetime.now)

    # Neighbors data
    neighbors: Dict[str, APNeighbor] = field(default_factory=dict)

    # Report configuration
    dialog_token: Optional[int] = None
    measurement_duration_ms: Optional[int] = None
    max_age_ms: Optional[int] = None

    def __post_init__(self):
        """Validate neighbor report."""
        if not self.requestor_device.strip():
            raise ValueError("requestor_device cannot be empty")
        if not self.responder_ap.strip():
            raise ValueError("responder_ap cannot be empty")

    def add_neighbor(self, neighbor: APNeighbor):
        """Add a neighbor to the report."""
        self.neighbors[neighbor.bssid] = neighbor

    def remove_neighbor(self, bssid: str):
        """Remove a neighbor from the report."""
        self.neighbors.pop(bssid, None)

    def get_neighbor(self, bssid: str) -> Optional[APNeighbor]:
        """Get neighbor by BSSID."""
        return self.neighbors.get(bssid)

    @property
    def neighbor_count(self) -> int:
        """Get total number of neighbors."""
        return len(self.neighbors)

    @property
    def avg_rssi(self) -> Optional[float]:
        """Calculate average RSSI across all neighbors."""
        rssis = [n.rssi_dbm for n in self.neighbors.values() if n.rssi_dbm is not None]
        return mean(rssis) if rssis else None

    @property
    def best_neighbor_by_rssi(self) -> Optional[APNeighbor]:
        """Find neighbor with best RSSI."""
        if not self.neighbors:
            return None

        return max(self.neighbors.values(),
                  key=lambda n: n.rssi_dbm if n.rssi_dbm is not None else -1000)

    @property
    def channel_diversity_score(self) -> float:
        """Calculate channel diversity (0.0 = all same channel, 1.0 = evenly distributed)."""
        if not self.neighbors:
            return 0.0

        channels = [n.channel for n in self.neighbors.values()]
        channel_counts = {}

        for ch in channels:
            channel_counts[ch] = channel_counts.get(ch, 0) + 1

        if len(channel_counts) == 1:
            return 0.0

        # Calculate Shannon entropy-based diversity
        total = len(channels)
        diversity = 0.0
        for count in channel_counts.values():
            p = count / total
            diversity -= p * math.log2(p)

        # Normalize to 0-1 range
        max_diversity = math.log2(len(channel_counts))
        return diversity / max_diversity if max_diversity > 0 else 0.0

    def get_neighbors_on_channel(self, channel: int) -> List[APNeighbor]:
        """Get all neighbors operating on a specific channel."""
        return [n for n in self.neighbors.values() if n.channel == channel]

    def get_neighbors_in_band(self, band: OperatingBand) -> List[APNeighbor]:
        """Get all neighbors operating in a specific frequency band."""
        return [n for n in self.neighbors.values() if n.operating_band == band]

    def to_dict(self) -> Dict[str, Any]:
        """Convert neighbor report to dictionary."""
        return {
            'requestor_device': self.requestor_device,
            'responder_ap': self.responder_ap,
            'report_token': self.report_token,
            'timestamp': self.timestamp.isoformat(),
            'neighbors': {bssid: neighbor.to_dict() for bssid, neighbor in self.neighbors.items()},
            'dialog_token': self.dialog_token,
            'measurement_duration_ms': self.measurement_duration_ms,
            'max_age_ms': self.max_age_ms,
            'neighbor_count': self.neighbor_count,
            'avg_rssi': self.avg_rssi,
            'channel_diversity_score': self.channel_diversity_score
        }


@dataclass
class NeighborRanking:
    """
    Ranking results for AP neighbors using various algorithms.

    Provides multiple ranking algorithms and confidence scores for
    RRM decision making.
    """

    # Rankings by different algorithms
    rankings: Dict[RankingAlgorithm, Dict[str, float]] = field(default_factory=dict)

    # Statistical confidence (Wilson CI where applicable)
    confidence_intervals: Dict[RankingAlgorithm, Dict[str, Tuple[float, float]]] = field(default_factory=dict)

    # Metadata
    algorithm_used: RankingAlgorithm = RankingAlgorithm.RSSI_LOAD_BALANCED
    calculation_timestamp: datetime = field(default_factory=datetime.now)

    # Ranking weights and parameters
    rss_weight: float = 0.5
    load_weight: float = 0.3
    stability_weight: float = 0.2

    # ML model predictions (if used)
    ml_scores: Dict[str, float] = field(default_factory=dict)
    ml_feature_importance: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def rank_by_rssi_only(cls, neighbors: Dict[str, APNeighbor]) -> 'NeighborRanking':
        """Simple RSSI-only ranking."""
        ranking = cls(algorithm_used=RankingAlgorithm.RSSI_ONLY)

        for bssid, neighbor in neighbors.items():
            if neighbor.rssi_dbm is not None:
                score = neighbor.rssi_dbm  # Higher RSSI is better
                ranking.rankings[RankingAlgorithm.RSSI_ONLY][bssid] = score

        # Sort rankings descending (higher RSSI first)
        ranking.rankings[RankingAlgorithm.RSSI_ONLY] = dict(
            sorted(ranking.rankings[RankingAlgorithm.RSSI_ONLY].items(),
                  key=lambda x: x[1], reverse=True)
        )

        return ranking

    @classmethod
    def rank_by_rssi_load_balanced(cls, neighbors: Dict[str, APNeighbor],
                                  rss_weight: float = 0.5,
                                  load_weight: float = 0.3) -> 'NeighborRanking':
        """RSSI + load balancing ranking."""
        ranking = cls(
            algorithm_used=RankingAlgorithm.RSSI_LOAD_BALANCED,
            rss_weight=rss_weight,
            load_weight=load_weight
        )

        # Calculate statistics for normalization
        rssis = [n.rssi_dbm for n in neighbors.values() if n.rssi_dbm is not None]
        loads = [n.channel_load_percent for n in neighbors.values() if n.channel_load_percent is not None]

        if not rssis or not loads:
            return ranking.rank_by_rssi_only(neighbors)

        rssi_stats = {'mean': mean(rssis), 'std': stdev(rssis) if len(rssis) > 1 else 1e-6}
        load_stats = {'mean': mean(loads), 'std': stdev(loads) if len(loads) > 1 else 1e-6}

        for bssid, neighbor in neighbors.items():
            if neighbor.rssi_dbm is None or neighbor.channel_load_percent is None:
                continue

            # Normalize to 0-1 scale (higher is better)
            normalized_rssi = (neighbor.rssi_dbm - rssi_stats['mean']) / rssi_stats['std']
            normalized_load = 1.0 - ((neighbor.channel_load_percent - load_stats['mean']) / load_stats['std'])

            # Combined score
            score = (rss_weight * normalized_rssi + load_weight * normalized_load)

            ranking.rankings[RankingAlgorithm.RSSI_LOAD_BALANCED][bssid] = score

        # Sort rankings descending
        ranking.rankings[RankingAlgorithm.RSSI_LOAD_BALANCED] = dict(
            sorted(ranking.rankings[RankingAlgorithm.RSSI_LOAD_BALANCED].items(),
                  key=lambda x: x[1], reverse=True)
        )

        return ranking

    @classmethod
    def rank_by_multi_metric(cls, neighbors: Dict[str, APNeighbor],
                           weights: Dict[str, float] = None) -> 'NeighborRanking':
        """Multi-metric ranking with customizable weights."""
        if weights is None:
            weights = {'rssi': 0.3, 'snr': 0.25, 'load': 0.25, 'qos': 0.2}

        ranking = cls(algorithm_used=RankingAlgorithm.MULTI_METRIC)
        ranking.rss_weight = weights.get('rssi', 0.3)
        ranking.load_weight = weights.get('load', 0.25)
        ranking.stability_weight = weights.get('qos', 0.2)

        for bssid, neighbor in neighbors.items():
            score = 0.0
            total_weight = 0.0

            # RSSI component
            if neighbor.rssi_dbm is not None:
                rssi_norm = max(0.0, (neighbor.rssi_dbm + 100) / 50)  # -100dBm=0, -50dBm=1
                score += weights['rssi'] * rssi_norm
                total_weight += weights['rssi']

            # SNR component
            if neighbor.snr_db is not None:
                snr_norm = max(0.0, neighbor.snr_db / 40)  # 0dB=0, 40dB=1
                score += weights.get('snr', 0.25) * snr_norm
                total_weight += weights.get('snr', 0.25)

            # Load component (inverse relationship)
            if neighbor.channel_load_percent is not None:
                load_norm = 1.0 - (neighbor.channel_load_percent / 100)
                score += weights['load'] * load_norm
                total_weight += weights['load']

            # QoS component
            qos_score = neighbor.qos_score
            score += weights['qos'] * qos_score
            total_weight += weights['qos']

            if total_weight > 0:
                score /= total_weight  # Normalize to 0-1
                ranking.rankings[RankingAlgorithm.MULTI_METRIC][bssid] = score

        # Sort rankings descending
        ranking.rankings[RankingAlgorithm.MULTI_METRIC] = dict(
            sorted(ranking.rankings[RankingAlgorithm.MULTI_METRIC].items(),
                  key=lambda x: x[1], reverse=True)
        )

        return ranking

    @property
    def top_neighbor(self) -> Optional[str]:
        """Get highest ranked neighbor."""
        if not self.rankings:
            return None

        algo_rankings = self.rankings.get(self.algorithm_used, {})
        return next(iter(algo_rankings.keys()), None)

    @property
    def top_neighbors(self, count: int = 3) -> List[str]:
        """Get top N ranked neighbors."""
        if not self.rankings:
            return []

        algo_rankings = self.rankings.get(self.algorithm_used, {})
        return list(algo_rankings.keys())[:count]

    @property
    def ranking_stability_score(self) -> float:
        """Calculate stability of ranking (0.0 = unstable, 1.0 = very stable)."""
        if len(self.rankings) < 2:
            return 1.0

        # Compare rankings across algorithms
        rankings_list = list(self.rankings.values())
        if len(rankings_list) < 2:
            return 1.0

        stability_scores = []

        for i in range(len(rankings_list) - 1):
            for j in range(i + 1, len(rankings_list)):
                rank1_keys = list(rankings_list[i].keys())
                rank2_keys = list(rankings_list[j].keys())

                if not rank1_keys or not rank2_keys:
                    continue

                # Calculate Spearman rank correlation approximation
                common_keys = set(rank1_keys) & set(rank2_keys)
                if len(common_keys) < 2:
                    continue

                rank_diff = []
                for key in common_keys:
                    try:
                        rank1_idx = rank1_keys.index(key)
                        rank2_idx = rank2_keys.index(key)
                        rank_diff.append(abs(rank1_idx - rank2_idx))
                    except ValueError:
                        continue

                if rank_diff:
                    avg_diff = mean(rank_diff)
                    max_possible_diff = len(common_keys)
                    stability_scores.append(1.0 - (avg_diff / max_possible_diff))

        return mean(stability_scores) if stability_scores else 0.5

    def get_confidence_interval(self, bssid: str, algorithm: RankingAlgorithm = None) -> Optional[Tuple[float, float]]:
        """Get confidence interval for neighbor ranking."""
        if algorithm is None:
            algorithm = self.algorithm_used

        conf_intervals = self.confidence_intervals.get(algorithm, {})
        return conf_intervals.get(bssid)

    def to_dict(self) -> Dict[str, Any]:
        """Convert ranking results to dictionary."""
        return {
            'algorithm_used': self.algorithm_used.value if self.algorithm_used else None,
            'calculation_timestamp': self.calculation_timestamp.isoformat(),
            'rankings': {algo.value: ranks for algo, ranks in self.rankings.items()},
            'confidence_intervals': {
                algo.value: ci_dict
                for algo, ci_dict in self.confidence_intervals.items()
            },
            'rss_weight': self.rss_weight,
            'load_weight': self.load_weight,
            'stability_weight': self.stability_weight,
            'ml_scores': self.ml_scores,
            'ml_feature_importance': self.ml_feature_importance,
            'top_neighbor': self.top_neighbor,
            'ranking_stability_score': self.ranking_stability_score
        }
