"""
Metrics computation engine with statistical rigor.

Provides Wilson confidence intervals, proper statistical measures, and
comprehensive analytics for WiFi RRM monitoring data.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from statistics import mean, stdev, median, variance
import numpy as np

from ..models.events import AcceptanceEvent, DiagnosticEvent, AcceptanceStatus
from ..models.identity import ClientIdentity


@dataclass
class StatisticalMetrics:
    """Statistical measures with confidence intervals."""

    count: int = 0
    mean: Optional[float] = None
    median: Optional[float] = None
    std_dev: Optional[float] = None
    variance: Optional[float] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    quartiles: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # Q0, Q1, Q2, Q3, Q4
    wilson_ci_95: Optional[Tuple[float, float]] = None
    wilson_ci_99: Optional[Tuple[float, float]] = None


@dataclass
class AcceptanceMetrics:
    """Acceptance tracking statistics with detailed breakdown."""

    # Overall acceptance metrics
    total_attempts: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    blocked_count: int = 0
    pending_count: int = 0

    # Acceptance rate with confidence intervals
    acceptance_rate_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # Rejection breakdown
    rejection_reasons: Dict[str, int] = field(default_factory=dict)

    # Temporal trends (sliding windows)
    hourly_acceptance_rates: Dict[str, float] = field(default_factory=dict)  # hour -> rate
    daily_acceptance_rates: Dict[str, float] = field(default_factory=dict)   # date -> rate

    # By category
    by_channel: Dict[int, StatisticalMetrics] = field(default_factory=dict)
    by_ssid: Dict[str, StatisticalMetrics] = field(default_factory=dict)
    by_auth_method: Dict[str, StatisticalMetrics] = field(default_factory=dict)

    # Connection quality metrics
    avg_signal_strength: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    avg_signal_to_noise: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # Performance indicators
    avg_processing_time: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    def __post_init__(self):
        """Initialize metrics."""
        self._calculate_derived_metrics()

    def _calculate_derived_metrics(self):
        """Calculate derived statistical measures."""
        if self.total_attempts > 0:
            acceptance_rate = self.accepted_count / self.total_attempts

            # Wilson confidence intervals (95% and 99%)
            self.acceptance_rate_stats.wilson_ci_95 = self._wilson_confidence_interval(
                self.accepted_count, self.total_attempts, 0.05
            )
            self.acceptance_rate_stats.wilson_ci_99 = self._wilson_confidence_interval(
                self.accepted_count, self.total_attempts, 0.01
            )

    @staticmethod
    def _wilson_confidence_interval(successes: int, total: int, alpha: float = 0.05) -> Tuple[float, float]:
        """
        Calculate Wilson confidence interval for proportion.

        Returns (lower_bound, upper_bound) for the true acceptance rate.
        """
        if total == 0:
            return (0.0, 0.0)

        p_hat = successes / total
        z = 1.96 if alpha == 0.05 else 2.576  # z-score for 95% vs 99% confidence

        # Wilson score interval formula
        denominator = 1 + z**2 / total
        center = (p_hat + z**2 / (2 * total)) / denominator
        spread = z * math.sqrt(p_hat * (1 - p_hat) / total + z**2 / (4 * total**2)) / denominator

        return (max(0.0, center - spread), min(1.0, center + spread))

    def add_acceptance_event(self, event: AcceptanceEvent):
        """Process an acceptance event."""
        self.total_attempts += 1

        if event.status == AcceptanceStatus.ACCEPTED:
            self.accepted_count += 1
        elif event.status == AcceptanceStatus.REJECTED:
            self.rejected_count += 1
            if event.rejection_reason:
                reason_key = event.rejection_reason.value
                self.rejection_reasons[reason_key] = self.rejection_reasons.get(reason_key, 0) + 1
        elif event.status == AcceptanceStatus.BLOCKED:
            self.blocked_count += 1
        else:
            self.pending_count += 1

        # Update channel metrics
        if event.requested_channel:
            if event.requested_channel not in self.by_channel:
                self.by_channel[event.requested_channel] = StatisticalMetrics()
            ch_metrics = self.by_channel[event.requested_channel]
            ch_metrics.count += 1
            if event.was_successful:
                ch_metrics.mean = ch_metrics.count / (ch_metrics.count + 1) if ch_metrics.mean else 1.0

        # Update SSID metrics
        if event.requested_ssid:
            if event.requested_ssid not in self.by_ssid:
                self.by_ssid[event.requested_ssid] = StatisticalMetrics()
            ssid_metrics = self.by_ssid[event.requested_ssid]
            ssid_metrics.count += 1
            if event.was_successful:
                ssid_metrics.mean = ssid_metrics.count / (ssid_metrics.count + 1) if ssid_metrics.mean else 1.0

        # Update auth method metrics
        if event.authentication_method:
            if event.authentication_method not in self.by_auth_method:
                self.by_auth_method[event.authentication_method] = StatisticalMetrics()
            auth_metrics = self.by_auth_method[event.authentication_method]
            auth_metrics.count += 1
            if event.was_successful:
                auth_metrics.mean = auth_metrics.count / (auth_metrics.count + 1) if auth_metrics.mean else 1.0

        self._calculate_derived_metrics()

    @property
    def acceptance_rate(self) -> float:
        """Calculate current acceptance rate."""
        return self.accepted_count / max(1, self.total_attempts)

    @property
    def rejection_rate(self) -> float:
        """Calculate current rejection rate."""
        return self.rejected_count / max(1, self.total_attempts)

    @property
    def top_rejection_reason(self) -> Optional[str]:
        """Get most common rejection reason."""
        if not self.rejection_reasons:
            return None
        return max(self.rejection_reasons.keys(), key=lambda k: self.rejection_reasons[k])

    @property
    def best_performing_channel(self) -> Optional[int]:
        """Get channel with highest acceptance rate."""
        if not self.by_channel:
            return None

        return max(
            self.by_channel.keys(),
            key=lambda ch: self.by_channel[ch].mean or 0.0
        )

    @property
    def connection_quality_score(self) -> float:
        """Calculate overall connection quality score for accepted connections."""
        if not hasattr(self, '_rssi_values') or not self._rssi_values:
            return 0.5

        # Weighted score based on signal strength
        avg_rssi = mean(self._rssi_values)
        return max(0.0, min(1.0, (avg_rssi + 100) / 50))  # -100dBm = 0, -50dBm = 1


@dataclass
class DiagnosticMetrics:
    """Multi-metric diagnostics with statistical analysis."""

    # MCS analysis
    mcs_distribution: Dict[int, int] = field(default_factory=dict)  # mcs_index -> count
    mcs_efficiency_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # ACK timing analysis
    ack_timing_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    retry_analysis: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    ack_timeout_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # Signal quality metrics
    rssi_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    snr_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    noise_floor_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # Throughput and performance
    throughput_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    packet_loss_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    retransmission_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # Channel utilization
    channel_utilization_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    airtime_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)

    # QoS metrics
    jitter_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    latency_stats: StatisticalMetrics = field(default_factory=StatisticalMetrics)
    priority_queue_stats: Dict[str, StatisticalMetrics] = field(default_factory=dict)

    # Derived metrics
    connection_quality_scores: List[float] = field(default_factory=list)
    retry_asymmetry_count: int = 0
    performance_issues_detected: int = 0

    def add_diagnostic_event(self, event: DiagnosticEvent):
        """Process a diagnostic event."""
        # MCS analysis
        if event.mcs_index is not None:
            self.mcs_distribution[event.mcs_index] = self.mcs_distribution.get(event.mcs_index, 0) + 1

        # ACK timing analysis
        if event.avg_ack_time_us is not None:
            self._update_statistical_metric(self.ack_timing_stats, event.avg_ack_time_us)

        if event.retry_count > 0:
            self._update_statistical_metric(self.retry_analysis, event.retry_count)

        if event.ack_timeout_count > 0:
            self._update_statistical_metric(self.ack_timeout_stats, event.ack_timeout_count)

        # Signal quality
        if event.rssi_dbm is not None:
            self._update_statistical_metric(self.rssi_stats, event.rssi_dbm)

        if event.snr_db is not None:
            self._update_statistical_metric(self.snr_stats, event.snr_db)

        if event.noise_floor_dbm is not None:
            self._update_statistical_metric(self.noise_floor_stats, event.noise_floor_dbm)

        # Performance metrics
        if event.throughput_mbps is not None:
            self._update_statistical_metric(self.throughput_stats, event.throughput_mbps)

        if event.packet_loss_rate is not None:
            self._update_statistical_metric(self.packet_loss_stats, event.packet_loss_rate)

        if event.retransmission_rate is not None:
            self._update_statistical_metric(self.retransmission_stats, event.retransmission_rate)

        # Channel metrics
        if event.channel_utilization_percent is not None:
            self._update_statistical_metric(self.channel_utilization_stats, event.channel_utilization_percent)

        if event.airtime_percentage is not None:
            self._update_statistical_metric(self.airtime_stats, event.airtime_percentage)

        # QoS metrics
        if event.jitter_us is not None:
            self._update_statistical_metric(self.jitter_stats, event.jitter_us)

        if event.latency_us is not None:
            self._update_statistical_metric(self.latency_stats, event.latency_us)

        if event.priority_queue_usage:
            for queue, percentage in event.priority_queue_usage.items():
                if queue not in self.priority_queue_stats:
                    self.priority_queue_stats[queue] = StatisticalMetrics()
                self._update_statistical_metric(self.priority_queue_stats[queue], percentage)

        # Derived metrics
        self.connection_quality_scores.append(event.connection_quality_score)

        if event.has_retry_asymmetry:
            self.retry_asymmetry_count += 1

        if event.needs_optimization:
            self.performance_issues_detected += 1

        # Recalculate aggregate statistics
        self._calculate_derived_statistics()

    def _update_statistical_metric(self, metric: StatisticalMetrics, value: float):
        """Update a statistical metric with a new value."""
        metric.count += 1

        # Update running statistics
        if metric.count == 1:
            metric.min_value = metric.max_value = metric.mean = value
            metric.variance = 0.0
        else:
            # Online variance calculation
            old_mean = metric.mean
            metric.mean = old_mean + (value - old_mean) / metric.count
            metric.variance = ((metric.count - 2) * metric.variance +
                             (value - old_mean) * (value - metric.mean)) / (metric.count - 1)

            metric.min_value = min(metric.min_value, value)
            metric.max_value = max(metric.max_value, value)

        metric.std_dev = math.sqrt(metric.variance) if metric.variance > 0 else 0.0

    def _calculate_derived_statistics(self):
        """Calculate derived statistical measures."""
        # Update MCS efficiency statistics
        if self.mcs_distribution:
            total_count = sum(self.mcs_distribution.values())
            if total_count > 0:
                self.mcs_efficiency_stats.mean = sum(
                    idx * count / total_count for idx, count in self.mcs_distribution.items()
                )

        # Update connection quality statistics
        if self.connection_quality_scores:
            quality_values = np.array(self.connection_quality_scores)
            self.mcs_efficiency_stats.median = float(np.median(quality_values))
            self.mcs_efficiency_stats.std_dev = float(np.std(quality_values))

    @property
    def most_common_mcs(self) -> Optional[int]:
        """Get most commonly used MCS index."""
        if not self.mcs_distribution:
            return None
        return max(self.mcs_distribution.keys(), key=lambda k: self.mcs_distribution[k])

    @property
    def retry_asymmetry_rate(self) -> float:
        """Calculate rate of retry asymmetry detection."""
        total_diagnostics = len(self.connection_quality_scores)
        return self.retry_asymmetry_count / max(1, total_diagnostics)

    @property
    def performance_issue_rate(self) -> float:
        """Calculate rate of performance issues detected."""
        total_diagnostics = len(self.connection_quality_scores)
        return self.performance_issues_detected / max(1, total_diagnostics)

    @property
    def average_connection_quality(self) -> float:
        """Calculate average connection quality score."""
        if not self.connection_quality_scores:
            return 0.5
        return mean(self.connection_quality_scores)


@dataclass
class SuccessMatrix:
    """Success matrix analysis for device acceptance patterns."""

    # Matrix data: [current_ap][target_ap] = success_data
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)

    # Statistical summaries
    overall_success_rate: float = 0.0
    best_source_ap: Optional[str] = None
    best_target_ap: Optional[str] = None
    total_transitions: int = 0

    # Pattern analysis
    channel_preference_patterns: Dict[Tuple[int, int], float] = field(default_factory=dict)
    ssid_loyalty_patterns: Dict[str, float] = field(default_factory=dict)  # ssid -> retention rate

    def add_success_entry(self, source_ap: str, target_ap: str,
                         success: bool, **metadata):
        """Add an entry to the success matrix."""
        if source_ap not in self.matrix:
            self.matrix[source_ap] = {}

        if target_ap not in self.matrix[source_ap]:
            self.matrix[source_ap][target_ap] = {
                'attempts': 0,
                'successes': 0,
                'success_rate': 0.0,
                'avg_quality': 0.0,
                'quality_measurements': [],
                'metadata': []
            }

        entry = self.matrix[source_ap][target_ap]
        entry['attempts'] += 1
        if success:
            entry['successes'] += 1

        entry['success_rate'] = entry['successes'] / entry['attempts']

        # Store metadata
        entry['metadata'].append(metadata)

        self.total_transitions += 1
        self._update_overall_statistics()

    def get_success_rate(self, source_ap: str, target_ap: str) -> Optional[float]:
        """Get success rate for a specific AP transition."""
        if source_ap in self.matrix and target_ap in self.matrix[source_ap]:
            return self.matrix[source_ap][target_ap]['success_rate']
        return None

    def get_best_target_ap(self, source_ap: str) -> Optional[Tuple[str, float]]:
        """Get best target AP for a given source AP."""
        if source_ap not in self.matrix:
            return None

        targets = self.matrix[source_ap]
        if not targets:
            return None

        best_target = max(targets.keys(),
                         key=lambda t: targets[t]['success_rate'])
        return best_target, targets[best_target]['success_rate']

    def _update_overall_statistics(self):
        """Update overall statistical summaries."""
        total_successes = 0
        total_attempts = 0

        for source_ap in self.matrix.values():
            for target_data in source_ap.values():
                total_successes += target_data['successes']
                total_attempts += target_data['attempts']

        self.overall_success_rate = total_successes / max(1, total_attempts)

        # Find best APs
        if self.matrix:
            self.best_source_ap = max(
                self.matrix.keys(),
                key=lambda ap: max(
                    (targets[t]['success_rate'] for t in targets),
                    default=0.0
                ) if self.matrix[ap] else 0.0
            )

            # Collect all target AP performance
            target_performance = {}
            for source_data in self.matrix.values():
                for target_ap, data in source_data.items():
                    if target_ap not in target_performance:
                        target_performance[target_ap] = []
                    target_performance[target_ap].append(data['success_rate'])

            if target_performance:
                self.best_target_ap = max(
                    target_performance.keys(),
                    key=lambda ap: mean(target_performance[ap])
                )


class MetricsEngine:
    """Main metrics computation engine with comprehensive analytics."""

    def __init__(self):
        self.acceptance_metrics = AcceptanceMetrics()
        self.diagnostic_metrics = DiagnosticMetrics()
        self.success_matrix = SuccessMatrix()

        # Time-series data for trending
        self.acceptance_time_series: Dict[datetime, float] = {}
        self.diagnostic_time_series: Dict[datetime, Dict[str, float]] = {}

    def process_acceptance_event(self, event: AcceptanceEvent):
        """Process an acceptance event for metrics computation."""
        self.acceptance_metrics.add_acceptance_event(event)

        # Update time series
        hour_key = event.timestamp.replace(minute=0, second=0, microsecond=0)
        if hour_key not in self.acceptance_time_series:
            self.acceptance_time_series[hour_key] = 0.0

        # Update running hourly acceptance rate (simplified)
        total_prev = int(self.acceptance_time_series[hour_key] * 10)  # Assume previous count
        self.acceptance_time_series[hour_key] = (total_prev + (1 if event.was_successful else 0)) / (total_prev + 1)

    def process_diagnostic_event(self, event: DiagnosticEvent):
        """Process a diagnostic event for metrics computation."""
        self.diagnostic_metrics.add_diagnostic_event(event)

        # Update time series
        hour_key = event.timestamp.replace(minute=0, second=0, microsecond=0)
        if hour_key not in self.diagnostic_time_series:
            self.diagnostic_time_series[hour_key] = {}

        metrics = self.diagnostic_time_series[hour_key]
        metrics.update({
            'avg_quality': event.connection_quality_score,
            'has_retry_asymmetry': event.has_retry_asymmetry,
            'needs_optimization': event.needs_optimization
        })

    def process_neighbor_transition(self, client: ClientIdentity,
                                  old_ap: str, new_ap: str, success: bool):
        """Process a neighbor transition for success matrix analysis."""
        self.success_matrix.add_success_entry(
            old_ap, new_ap, success,
            client_id=client.device_id,
            qos_profile=getattr(client, 'qos_profile', None)
        )

    def get_acceptance_report(self) -> Dict[str, Any]:
        """Generate comprehensive acceptance metrics report."""
        return {
            'overall_metrics': {
                'total_attempts': self.acceptance_metrics.total_attempts,
                'acceptance_rate': self.acceptance_metrics.acceptance_rate,
                'rejection_rate': self.acceptance_metrics.rejection_rate,
                'wilson_ci_95': self.acceptance_metrics.acceptance_rate_stats.wilson_ci_95,
                'wilson_ci_99': self.acceptance_metrics.acceptance_rate_stats.wilson_ci_99,
            },
            'rejection_breakdown': self.acceptance_metrics.rejection_reasons,
            'top_rejection_reason': self.acceptance_metrics.top_rejection_reason,
            'performance_by_channel': self.acceptance_metrics.by_channel,
            'performance_by_ssid': self.acceptance_metrics.by_ssid,
            'best_performing_channel': self.acceptance_metrics.best_performing_channel,
            'connection_quality_score': self.acceptance_metrics.connection_quality_score
        }

    def get_diagnostic_report(self) -> Dict[str, Any]:
        """Generate comprehensive diagnostic metrics report."""
        return {
            'mcs_analysis': {
                'distribution': self.diagnostic_metrics.mcs_distribution,
                'most_common_mcs': self.diagnostic_metrics.most_common_mcs,
                'mcs_efficiency_stats': self.diagnostic_metrics.mcs_efficiency_stats
            },
            'performance_metrics': {
                'throughput_stats': self.diagnostic_metrics.throughput_stats,
                'packet_loss_stats': self.diagnostic_metrics.packet_loss_stats,
                'retransmission_stats': self.diagnostic_metrics.retransmission_stats,
                'average_connection_quality': self.diagnostic_metrics.average_connection_quality
            },
            'issue_detection': {
                'retry_asymmetry_rate': self.diagnostic_metrics.retry_asymmetry_rate,
                'performance_issue_rate': self.diagnostic_metrics.performance_issue_rate,
                'total_retry_asymmetries': self.diagnostic_metrics.retry_asymmetry_count,
                'total_performance_issues': self.diagnostic_metrics.performance_issues_detected
            },
            'signal_quality': {
                'rssi_stats': self.diagnostic_metrics.rssi_stats,
                'snr_stats': self.diagnostic_metrics.snr_stats,
                'noise_floor_stats': self.diagnostic_metrics.noise_floor_stats
            }
        }

    def get_success_matrix_report(self) -> Dict[str, Any]:
        """Generate success matrix analysis report."""
        return {
            'matrix_data': self.success_matrix.matrix,
            'overall_statistics': {
                'overall_success_rate': self.success_matrix.overall_success_rate,
                'best_source_ap': self.success_matrix.best_source_ap,
                'best_target_ap': self.success_matrix.best_target_ap,
                'total_transitions': self.success_matrix.total_transitions
            },
            'transition_recommendations': self._generate_transition_recommendations()
        }

    def _generate_transition_recommendations(self) -> List[Dict[str, Any]]:
        """Generate transition recommendations based on success matrix."""
        recommendations = []

        # Find successful transitions
        for source_ap, targets in self.success_matrix.matrix.items():
            for target_ap, data in targets.items():
                if data['success_rate'] >= 0.8 and data['attempts'] >= 5:
                    recommendations.append({
                        'source_ap': source_ap,
                        'target_ap': target_ap,
                        'success_rate': data['success_rate'],
                        'attempts': data['attempts'],
                        'recommendation_type': 'high_success_rate'
                    })

        return sorted(recommendations,
                     key=lambda x: x['success_rate'],
                     reverse=True)

    def get_health_score(self) -> float:
        """
        Calculate overall system health score (0.0 to 1.0).

        Combines acceptance rates, diagnostic performance, and success matrix
        into a comprehensive health metric.
        """
        components = []

        # Acceptance rate component (30% weight)
        if self.acceptance_metrics.total_attempts > 0:
            acceptance_score = self.acceptance_metrics.acceptance_rate
            components.append((acceptance_score, 0.3))

        # Diagnostic quality component (40% weight)
        if self.diagnostic_metrics.connection_quality_scores:
            avg_quality = self.diagnostic_metrics.average_connection_quality
            components.append((avg_quality, 0.4))

        # Success matrix component (30% weight)
        if self.success_matrix.total_transitions > 0:
            transition_score = self.success_matrix.overall_success_rate
            components.append((transition_score, 0.3))

        if not components:
            return 0.5

        # Weighted average
        total_weighted = sum(score * weight for score, weight in components)
        total_weight = sum(weight for _, weight in components)

        return total_weighted / total_weight if total_weight > 0 else 0.5

    def get_alerts(self) -> List[Dict[str, Any]]:
        """Generate system alerts based on metrics thresholds."""
        alerts = []

        # Acceptance rate alerts
        if self.acceptance_metrics.acceptance_rate < 0.7:
            alerts.append({
                'type': 'acceptance_rate_low',
                'severity': 'high' if self.acceptance_metrics.acceptance_rate < 0.5 else 'medium',
                'message': f'Acceptance rate is {self.acceptance_metrics.acceptance_rate:.2%}',
                'current_value': self.acceptance_metrics.acceptance_rate,
                'threshold': 0.7
            })

        # Diagnostic alerts
        if self.diagnostic_metrics.retry_asymmetry_rate > 0.3:
            alerts.append({
                'type': 'retry_asymmetry_high',
                'severity': 'medium',
                'message': f'Retry asymmetry rate is {self.diagnostic_metrics.retry_asymmetry_rate:.2%}',
                'current_value': self.diagnostic_metrics.retry_asymmetry_rate,
                'threshold': 0.3
            })

        if self.diagnostic_metrics.performance_issue_rate > 0.4:
            alerts.append({
                'type': 'performance_issues_high',
                'severity': 'high',
                'message': f'Performance issue rate is {self.diagnostic_metrics.performance_issue_rate:.2%}',
                'current_value': self.diagnostic_metrics.performance_issue_rate,
                'threshold': 0.4
            })

        # Success matrix alerts
        if self.success_matrix.overall_success_rate < 0.6:
            alerts.append({
                'type': 'transition_success_low',
                'severity': 'medium',
                'message': f'Transition success rate is {self.success_matrix.overall_success_rate:.2%}',
                'current_value': self.success_matrix.overall_success_rate,
                'threshold': 0.6
            })

        return alerts
