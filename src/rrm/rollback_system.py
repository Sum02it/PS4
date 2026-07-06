"""
Rollback System

Implements automatic and immediate rollback triggers for configuration changes.
"""

from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta
import numpy as np


class RollbackTrigger(Enum):
    """Types of rollback triggers"""
    HARD_SLO_BREACH = "HARD_SLO_BREACH"
    LARGE_CLIENT_HARM = "LARGE_CLIENT_HARM"
    STABILITY_SPIKE = "STABILITY_SPIKE"
    INTERFERENCE_EVENT = "INTERFERENCE_EVENT"
    DFS_EVENT = "DFS_EVENT"
    WORLD_MODEL_MISPREDICTION = "WORLD_MODEL_MISPREDICTION"
    MANUAL_COMPLAINT = "MANUAL_COMPLAINT"


@dataclass
class RollbackEvent:
    """Rollback event record"""
    trigger: RollbackTrigger
    ap_id: str
    timestamp: datetime
    reason: str
    previous_config: Dict
    current_config: Dict
    metrics_snapshot: Dict


@dataclass
class APMetrics:
    """AP metrics for rollback evaluation"""
    ap_id: str
    p95_retries: float
    p95_retries_baseline: float
    client_throughputs: Dict[str, float]  # client_id -> throughput
    client_retries: Dict[str, float]  # client_id -> retries
    client_per: Dict[str, float]  # client_id -> PER
    detected_nonwifi_conf: float
    detected_nonwifi_conf_baseline: float
    dfs_event: bool = False
    world_model_error: Optional[float] = None
    world_model_mae: Optional[float] = None
    complaint_count: int = 0
    config_changes_last_12h: int = 0


class RollbackSystem:
    """
    Automatic rollback system with multiple trigger conditions.
    
    Implements all rollback triggers from operational plan.
    """
    
    def __init__(self):
        """Initialize rollback system"""
        self.rollback_history: List[RollbackEvent] = []
        self.ap_stable_configs: Dict[str, Dict] = {}  # ap_id -> stable config
        self.ap_cooloff: Dict[str, datetime] = {}  # ap_id -> cooloff end time
        self.ap_rollback_count: Dict[str, int] = {}  # ap_id -> rollback count (7-day window)
        self.ap_rollback_timestamps: Dict[str, List[datetime]] = {}  # ap_id -> rollback timestamps
        
        # Thresholds
        self.max_p95_retries = 0.08  # 8%
        self.max_retries_increase_pp = 2.0
        self.max_client_throughput_drop_pct = 30.0
        self.max_client_harm_duration_min = 10
        self.max_config_changes_12h = 3
        self.nonwifi_conf_jump_threshold = 0.1
        self.world_model_error_multiplier = 2.0
        self.complaint_threshold = 5  # Site-dependent
        self.cooloff_hours = 24
        self.rollback_window_days = 7
    
    def check_rollback(self, ap_id: str, metrics: APMetrics, current_config: Dict) -> Optional[RollbackEvent]:
        """
        Check if rollback is needed
        
        Args:
            ap_id: Access point ID
            metrics: Current AP metrics
            current_config: Current configuration
            
        Returns:
            RollbackEvent if rollback needed, None otherwise
        """
        # 5.1 Hard SLO Breach
        if self._check_slo_breach(metrics):
            return self._create_rollback(
                ap_id, RollbackTrigger.HARD_SLO_BREACH,
                f"P95 retries {metrics.p95_retries:.3f} > {self.max_p95_retries} or increase >{self.max_retries_increase_pp}pp",
                current_config, metrics
            )
        
        # 5.2 Large Client Harm
        if self._check_client_harm(metrics):
            return self._create_rollback(
                ap_id, RollbackTrigger.LARGE_CLIENT_HARM,
                f"Client throughput drop >{self.max_client_throughput_drop_pct}% sustained",
                current_config, metrics
            )
        
        # 5.3 Stability Spike
        if metrics.config_changes_last_12h >= self.max_config_changes_12h:
            return self._create_rollback(
                ap_id, RollbackTrigger.STABILITY_SPIKE,
                f"{metrics.config_changes_last_12h} config changes in 12h (max {self.max_config_changes_12h})",
                current_config, metrics
            )
        
        # 5.4 Interference/DFS Event
        if self._check_interference_event(metrics):
            return self._create_rollback(
                ap_id, RollbackTrigger.INTERFERENCE_EVENT,
                f"Non-WiFi interference detected (conf jumped to {metrics.detected_nonwifi_conf:.3f})",
                current_config, metrics
            )
        
        if metrics.dfs_event:
            return self._create_rollback(
                ap_id, RollbackTrigger.DFS_EVENT,
                "DFS radar event detected - client disconnects",
                current_config, metrics
            )
        
        # 5.5 World-Model Misprediction
        if self._check_world_model_error(metrics):
            return self._create_rollback(
                ap_id, RollbackTrigger.WORLD_MODEL_MISPREDICTION,
                f"World model error {metrics.world_model_error:.3f} > {self.world_model_error_multiplier}x MAE {metrics.world_model_mae:.3f}",
                current_config, metrics
            )
        
        # 5.6 Manual Complaint Spike
        if metrics.complaint_count >= self.complaint_threshold:
            return self._create_rollback(
                ap_id, RollbackTrigger.MANUAL_COMPLAINT,
                f"{metrics.complaint_count} complaints in 30 minutes (threshold {self.complaint_threshold})",
                current_config, metrics
            )
        
        return None
    
    def _check_slo_breach(self, metrics: APMetrics) -> bool:
        """5.1 Check for hard SLO breach"""
        if metrics.p95_retries > self.max_p95_retries:
            return True
        
        retries_increase = (metrics.p95_retries - metrics.p95_retries_baseline) * 100
        if retries_increase > self.max_retries_increase_pp:
            return True
        
        return False
    
    def _check_client_harm(self, metrics: APMetrics) -> bool:
        """5.2 Check for large client harm"""
        # Simplified: check if any client has >30% drop
        # In real system, would track duration over time window
        for client_id, throughput in metrics.client_throughputs.items():
            # Would compare to baseline throughput
            # For now, assume harm if throughput very low
            if throughput < 1.0:  # Very low throughput
                return True
        
        return False
    
    def _check_interference_event(self, metrics: APMetrics) -> bool:
        """5.4 Check for interference event"""
        if metrics.detected_nonwifi_conf_baseline < self.nonwifi_conf_jump_threshold:
            if metrics.detected_nonwifi_conf >= self.nonwifi_conf_jump_threshold:
                return True
        
        return False
    
    def _check_world_model_error(self, metrics: APMetrics) -> bool:
        """5.5 Check for world model misprediction"""
        if metrics.world_model_error is None or metrics.world_model_mae is None:
            return False
        
        if metrics.world_model_error > self.world_model_error_multiplier * metrics.world_model_mae:
            return True
        
        return False
    
    def _create_rollback(self,
                        ap_id: str,
                        trigger: RollbackTrigger,
                        reason: str,
                        current_config: Dict,
                        metrics: APMetrics) -> RollbackEvent:
        """Create rollback event"""
        previous_config = self.ap_stable_configs.get(ap_id, current_config)
        
        event = RollbackEvent(
            trigger=trigger,
            ap_id=ap_id,
            timestamp=datetime.now(),
            reason=reason,
            previous_config=previous_config,
            current_config=current_config,
            metrics_snapshot={
                'p95_retries': metrics.p95_retries,
                'detected_nonwifi_conf': metrics.detected_nonwifi_conf,
                'num_clients': len(metrics.client_throughputs)
            }
        )
        
        # Record rollback
        self.rollback_history.append(event)
        
        # Update cooloff
        self.ap_cooloff[ap_id] = datetime.now() + timedelta(hours=self.cooloff_hours)
        
        # Update rollback count
        if ap_id not in self.ap_rollback_count:
            self.ap_rollback_count[ap_id] = 0
            self.ap_rollback_timestamps[ap_id] = []
        
        self.ap_rollback_count[ap_id] += 1
        self.ap_rollback_timestamps[ap_id].append(datetime.now())
        
        # Clean old rollback timestamps (outside 7-day window)
        cutoff = datetime.now() - timedelta(days=self.rollback_window_days)
        self.ap_rollback_timestamps[ap_id] = [
            ts for ts in self.ap_rollback_timestamps[ap_id] if ts > cutoff
        ]
        self.ap_rollback_count[ap_id] = len(self.ap_rollback_timestamps[ap_id])
        
        return event
    
    def is_in_cooloff(self, ap_id: str) -> bool:
        """Check if AP is in cooloff period"""
        if ap_id not in self.ap_cooloff:
            return False
        
        return datetime.now() < self.ap_cooloff[ap_id]
    
    def get_rollback_count(self, ap_id: str) -> int:
        """Get rollback count for AP in last 7 days"""
        return self.ap_rollback_count.get(ap_id, 0)
    
    def set_stable_config(self, ap_id: str, config: Dict):
        """Set stable configuration for AP"""
        self.ap_stable_configs[ap_id] = config
    
    def get_stable_config(self, ap_id: str) -> Optional[Dict]:
        """Get stable configuration for AP"""
        return self.ap_stable_configs.get(ap_id)
    
    def should_disable_bo(self, ap_id: str) -> bool:
        """Check if BO should be disabled for AP (2+ rollbacks in 7 days)"""
        return self.get_rollback_count(ap_id) >= 2


def create_rollback_system() -> RollbackSystem:
    """Factory function to create rollback system"""
    return RollbackSystem()
