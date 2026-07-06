"""
Monitoring Windows and KPI Tracking

Implements multi-horizon monitoring (15min, 1hr, 24hr) with client-cohort analysis.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import numpy as np


class MonitoringWindow(Enum):
    """Monitoring time windows"""
    SHORT = "SHORT"  # 15 minutes - rollback alarms
    MEDIUM = "MEDIUM"  # 1 hour - A/B decisions
    LONG = "LONG"  # 24 hours - churn detection, model drift, SLO stability


class ClientCohort(Enum):
    """Client cohorts based on RSSI"""
    EDGE = "EDGE"  # RSSI -80 to -65 dBm
    MID = "MID"  # RSSI -65 to -50 dBm
    NEAR = "NEAR"  # RSSI > -50 dBm


@dataclass
class ClientMetrics:
    """Client-level metrics"""
    client_id: str
    ap_id: str
    rssi_dBm: float
    snr_dB: float
    throughput_Mbps: float
    retries: float
    per: float
    mcs: int
    timestamp: datetime


@dataclass
class APMetricsSnapshot:
    """AP metrics snapshot"""
    ap_id: str
    timestamp: datetime
    p50_throughput_Mbps: float
    p95_throughput_Mbps: float
    p50_retries: float
    p95_retries: float
    p95_per: float
    channel_util_pct: float
    num_clients: int
    client_metrics: List[ClientMetrics]
    detected_nonwifi_conf: float
    psd_mean_dBm: float


@dataclass
class CohortKPIs:
    """KPI metrics by client cohort"""
    cohort: ClientCohort
    p50_throughput_Mbps: float
    p95_throughput_Mbps: float
    p50_retries: float
    p95_retries: float
    p95_per: float
    num_clients: int
    clients_with_harm: int  # Throughput drop >30%


class MonitoringSystem:
    """
    Multi-horizon monitoring system with client-cohort analysis.
    
    Tracks KPIs across three time windows:
    - Short (15min): Rollback alarms
    - Medium (1hr): A/B decisions
    - Long (24hr): Churn detection, model drift, SLO stability
    """
    
    def __init__(self):
        """Initialize monitoring system"""
        self.metrics_history: Dict[str, List[APMetricsSnapshot]] = {}  # ap_id -> snapshots
        self.client_history: Dict[str, List[ClientMetrics]] = {}  # client_id -> metrics
        
        # Window sizes
        self.window_sizes = {
            MonitoringWindow.SHORT: timedelta(minutes=15),
            MonitoringWindow.MEDIUM: timedelta(hours=1),
            MonitoringWindow.LONG: timedelta(hours=24)
        }
        
        # Cohort RSSI thresholds
        self.cohort_thresholds = {
            ClientCohort.EDGE: (-80.0, -65.0),
            ClientCohort.MID: (-65.0, -50.0),
            ClientCohort.NEAR: (-50.0, 0.0)
        }
    
    def record_snapshot(self, snapshot: APMetricsSnapshot):
        """
        Record AP metrics snapshot
        
        Args:
            snapshot: AP metrics snapshot
        """
        ap_id = snapshot.ap_id
        
        if ap_id not in self.metrics_history:
            self.metrics_history[ap_id] = []
        
        self.metrics_history[ap_id].append(snapshot)
        
        # Also record individual client metrics
        for client_metric in snapshot.client_metrics:
            client_id = client_metric.client_id
            if client_id not in self.client_history:
                self.client_history[client_id] = []
            self.client_history[client_id].append(client_metric)
        
        # Clean old history (keep last 48 hours)
        cutoff = snapshot.timestamp - timedelta(hours=48)
        self.metrics_history[ap_id] = [
            s for s in self.metrics_history[ap_id] if s.timestamp > cutoff
        ]
    
    def get_window_metrics(self,
                          ap_id: str,
                          window: MonitoringWindow,
                          current_time: Optional[datetime] = None) -> Optional[APMetricsSnapshot]:
        """
        Get aggregated metrics for time window
        
        Args:
            ap_id: Access point ID
            window: Monitoring window
            current_time: Current time (defaults to now)
            
        Returns:
            Aggregated metrics snapshot or None
        """
        if current_time is None:
            current_time = datetime.now()
        
        if ap_id not in self.metrics_history:
            return None
        
        window_size = self.window_sizes[window]
        cutoff = current_time - window_size
        
        snapshots = [
            s for s in self.metrics_history[ap_id]
            if s.timestamp > cutoff
        ]
        
        if len(snapshots) == 0:
            return None
        
        # Aggregate metrics
        all_throughputs = []
        all_retries = []
        all_per = []
        all_clients = []
        
        for snapshot in snapshots:
            all_throughputs.extend([c.throughput_Mbps for c in snapshot.client_metrics])
            all_retries.extend([c.retries for c in snapshot.client_metrics])
            all_per.extend([c.per for c in snapshot.client_metrics])
            all_clients.extend(snapshot.client_metrics)
        
        if len(all_throughputs) == 0:
            return None
        
        # Create aggregated snapshot
        aggregated = APMetricsSnapshot(
            ap_id=ap_id,
            timestamp=current_time,
            p50_throughput_Mbps=np.percentile(all_throughputs, 50),
            p95_throughput_Mbps=np.percentile(all_throughputs, 95),
            p50_retries=np.percentile(all_retries, 50),
            p95_retries=np.percentile(all_retries, 95),
            p95_per=np.percentile(all_per, 95),
            channel_util_pct=snapshots[-1].channel_util_pct,
            num_clients=len(set(c.client_id for c in all_clients)),
            client_metrics=all_clients,
            detected_nonwifi_conf=snapshots[-1].detected_nonwifi_conf,
            psd_mean_dBm=snapshots[-1].psd_mean_dBm
        )
        
        return aggregated
    
    def get_cohort_kpis(self,
                       ap_id: str,
                       window: MonitoringWindow,
                       current_time: Optional[datetime] = None) -> Dict[ClientCohort, CohortKPIs]:
        """
        Get KPIs by client cohort
        
        Args:
            ap_id: Access point ID
            window: Monitoring window
            current_time: Current time
            
        Returns:
            Dictionary of cohort -> KPIs
        """
        snapshot = self.get_window_metrics(ap_id, window, current_time)
        if snapshot is None:
            return {}
        
        # Group clients by cohort
        cohorts: Dict[ClientCohort, List[ClientMetrics]] = {
            ClientCohort.EDGE: [],
            ClientCohort.MID: [],
            ClientCohort.NEAR: []
        }
        
        for client_metric in snapshot.client_metrics:
            rssi = client_metric.rssi_dBm
            
            if self.cohort_thresholds[ClientCohort.EDGE][0] <= rssi < self.cohort_thresholds[ClientCohort.EDGE][1]:
                cohorts[ClientCohort.EDGE].append(client_metric)
            elif self.cohort_thresholds[ClientCohort.MID][0] <= rssi < self.cohort_thresholds[ClientCohort.MID][1]:
                cohorts[ClientCohort.MID].append(client_metric)
            elif rssi >= self.cohort_thresholds[ClientCohort.NEAR][0]:
                cohorts[ClientCohort.NEAR].append(client_metric)
        
        # Calculate KPIs for each cohort
        cohort_kpis = {}
        
        for cohort, clients in cohorts.items():
            if len(clients) == 0:
                continue
            
            throughputs = [c.throughput_Mbps for c in clients]
            retries = [c.retries for c in clients]
            per = [c.per for c in clients]
            
            # Count clients with harm (would compare to baseline in real system)
            clients_with_harm = 0  # Simplified
            
            kpis = CohortKPIs(
                cohort=cohort,
                p50_throughput_Mbps=np.percentile(throughputs, 50) if throughputs else 0.0,
                p95_throughput_Mbps=np.percentile(throughputs, 95) if throughputs else 0.0,
                p50_retries=np.percentile(retries, 50) if retries else 0.0,
                p95_retries=np.percentile(retries, 95) if retries else 0.0,
                p95_per=np.percentile(per, 95) if per else 0.0,
                num_clients=len(clients),
                clients_with_harm=clients_with_harm
            )
            
            cohort_kpis[cohort] = kpis
        
        return cohort_kpis
    
    def check_rollback_alarms(self,
                             ap_id: str,
                             current_time: Optional[datetime] = None) -> List[str]:
        """
        Check for rollback alarms in short window
        
        Args:
            ap_id: Access point ID
            current_time: Current time
            
        Returns:
            List of alarm reasons
        """
        snapshot = self.get_window_metrics(ap_id, MonitoringWindow.SHORT, current_time)
        if snapshot is None:
            return []
        
        alarms = []
        
        # Check P95 retries
        if snapshot.p95_retries > 0.08:  # 8%
            alarms.append(f"P95 retries {snapshot.p95_retries:.3f} > 8%")
        
        # Check P95 PER
        if snapshot.p95_per > 0.10:  # 10%
            alarms.append(f"P95 PER {snapshot.p95_per:.3f} > 10%")
        
        # Check interference
        if snapshot.detected_nonwifi_conf > 0.1:
            alarms.append(f"Non-WiFi interference {snapshot.detected_nonwifi_conf:.3f} > 0.1")
        
        return alarms
    
    def get_slo_stability(self,
                         ap_id: str,
                         current_time: Optional[datetime] = None) -> Dict[str, float]:
        """
        Get SLO stability metrics for long window
        
        Args:
            ap_id: Access point ID
            current_time: Current time
            
        Returns:
            Dictionary of stability metrics
        """
        snapshot = self.get_window_metrics(ap_id, MonitoringWindow.LONG, current_time)
        if snapshot is None:
            return {}
        
        return {
            'p95_retries': snapshot.p95_retries,
            'p95_per': snapshot.p95_per,
            'p50_throughput_Mbps': snapshot.p50_throughput_Mbps,
            'num_clients': snapshot.num_clients,
            'channel_util_pct': snapshot.channel_util_pct
        }


def create_monitoring_system() -> MonitoringSystem:
    """Factory function to create monitoring system"""
    return MonitoringSystem()

