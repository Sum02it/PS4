"""
Change Budget Manager

Implements churn control, change budgets, and backoff logic.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


class ChangeType(Enum):
    """Type of configuration change"""
    CHANNEL = "CHANNEL"
    CHANNEL_WIDTH = "CHANNEL_WIDTH"
    TX_POWER = "TX_POWER"
    OBSS_PD = "OBSS_PD"
    MULTI_PARAM = "MULTI_PARAM"


@dataclass
class ChangeRecord:
    """Record of a configuration change"""
    ap_id: str
    change_type: ChangeType
    timestamp: datetime
    previous_config: Dict
    new_config: Dict
    change_id: str


@dataclass
class ChangeBudget:
    """Change budget configuration"""
    max_changes_per_ap_per_day: float = 0.2  # 1 change per 5 days average
    hysteresis_minutes: int = 30
    backoff_after_change_hours: int = 1
    backoff_after_rollback_hours: int = 24
    global_max_aps_per_hour_pct: float = 0.05  # 5% of APs per hour
    blast_radius_rssi_threshold_dBm: float = -85.0


class ChangeBudgetManager:
    """
    Manages change budgets and prevents configuration churn.
    
    Implements:
    - Per-AP change budget
    - Hysteresis requirements
    - Backoff windows
    - Blast-radius rules
    - Global change rate limits
    """
    
    def __init__(self, budget: Optional[ChangeBudget] = None):
        """
        Initialize change budget manager
        
        Args:
            budget: Change budget configuration
        """
        self.budget = budget or ChangeBudget()
        self.ap_changes: Dict[str, List[ChangeRecord]] = {}  # ap_id -> list of changes
        self.ap_last_change: Dict[str, datetime] = {}  # ap_id -> last change time
        self.ap_last_rollback: Dict[str, datetime] = {}  # ap_id -> last rollback time
        self.ap_improvement_start: Dict[str, datetime] = {}  # ap_id -> improvement start time
        self.global_changes_last_hour: List[datetime] = []
        self.total_aps: int = 0  # Total APs in system
    
    def can_make_change(self,
                       ap_id: str,
                       change_type: ChangeType,
                       current_time: Optional[datetime] = None) -> tuple[bool, str]:
        """
        Check if change can be made for AP
        
        Args:
            ap_id: Access point ID
            change_type: Type of change
            current_time: Current time (defaults to now)
            
        Returns:
            (can_change: bool, reason: str)
        """
        if current_time is None:
            current_time = datetime.now()
        
        # Check per-AP change budget
        changes_today = self._count_changes_today(ap_id, current_time)
        max_changes = self.budget.max_changes_per_ap_per_day
        
        if changes_today >= max_changes:
            return False, f"AP {ap_id} has {changes_today} changes today (max {max_changes})"
        
        # Check backoff after change
        if ap_id in self.ap_last_change:
            time_since_change = current_time - self.ap_last_change[ap_id]
            backoff_hours = self.budget.backoff_after_change_hours
            
            if time_since_change < timedelta(hours=backoff_hours):
                remaining = backoff_hours - time_since_change.total_seconds() / 3600
                return False, f"AP {ap_id} in backoff period ({remaining:.1f}h remaining)"
        
        # Check backoff after rollback
        if ap_id in self.ap_last_rollback:
            time_since_rollback = current_time - self.ap_last_rollback[ap_id]
            backoff_hours = self.budget.backoff_after_rollback_hours
            
            if time_since_rollback < timedelta(hours=backoff_hours):
                remaining = backoff_hours - time_since_rollback.total_seconds() / 3600
                return False, f"AP {ap_id} in rollback cooloff ({remaining:.1f}h remaining)"
        
        # Check hysteresis (improvement must persist)
        if ap_id in self.ap_improvement_start:
            time_since_improvement = current_time - self.ap_improvement_start[ap_id]
            if time_since_improvement < timedelta(minutes=self.budget.hysteresis_minutes):
                remaining = self.budget.hysteresis_minutes - time_since_improvement.total_seconds() / 60
                return False, f"AP {ap_id} improvement must persist {remaining:.1f}min (hysteresis)"
        
        # Check global change rate
        if not self._check_global_rate(current_time):
            return False, f"Global change rate limit exceeded ({self.budget.global_max_aps_per_hour_pct*100}% of APs/hour)"
        
        return True, "Change allowed"
    
    def record_change(self,
                     ap_id: str,
                     change_type: ChangeType,
                     previous_config: Dict,
                     new_config: Dict,
                     change_id: str,
                     current_time: Optional[datetime] = None):
        """
        Record a configuration change
        
        Args:
            ap_id: Access point ID
            change_type: Type of change
            previous_config: Previous configuration
            new_config: New configuration
            change_id: Unique change identifier
            current_time: Current time
        """
        if current_time is None:
            current_time = datetime.now()
        
        change = ChangeRecord(
            ap_id=ap_id,
            change_type=change_type,
            timestamp=current_time,
            previous_config=previous_config,
            new_config=new_config,
            change_id=change_id
        )
        
        if ap_id not in self.ap_changes:
            self.ap_changes[ap_id] = []
        
        self.ap_changes[ap_id].append(change)
        self.ap_last_change[ap_id] = current_time
        
        # Record global change
        self.global_changes_last_hour.append(current_time)
        
        # Clean old global changes (outside 1 hour window)
        cutoff = current_time - timedelta(hours=1)
        self.global_changes_last_hour = [
            ts for ts in self.global_changes_last_hour if ts > cutoff
        ]
    
    def record_rollback(self, ap_id: str, current_time: Optional[datetime] = None):
        """Record a rollback for AP"""
        if current_time is None:
            current_time = datetime.now()
        
        self.ap_last_rollback[ap_id] = current_time
        # Clear improvement start (rollback resets hysteresis)
        if ap_id in self.ap_improvement_start:
            del self.ap_improvement_start[ap_id]
    
    def start_improvement_tracking(self, ap_id: str, current_time: Optional[datetime] = None):
        """Start tracking improvement for hysteresis"""
        if current_time is None:
            current_time = datetime.now()
        
        self.ap_improvement_start[ap_id] = current_time
    
    def _count_changes_today(self, ap_id: str, current_time: datetime) -> float:
        """Count changes made today for AP"""
        if ap_id not in self.ap_changes:
            return 0.0
        
        today_start = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        changes_today = [
            c for c in self.ap_changes[ap_id]
            if c.timestamp >= today_start
        ]
        
        return len(changes_today)
    
    def _check_global_rate(self, current_time: datetime) -> bool:
        """Check global change rate limit"""
        if self.total_aps == 0:
            return True  # No limit if total APs unknown
        
        # Count unique APs changed in last hour
        cutoff = current_time - timedelta(hours=1)
        recent_changes = [ts for ts in self.global_changes_last_hour if ts > cutoff]
        unique_aps_changed = len(set([
            ap_id for ap_id, changes in self.ap_changes.items()
            for change in changes
            if change.timestamp > cutoff
        ]))
        
        max_aps = int(self.total_aps * self.budget.global_max_aps_per_hour_pct)
        
        return unique_aps_changed < max_aps
    
    def get_ap_group(self, ap_id: str, neighbor_list: List[Dict]) -> List[str]:
        """
        Get AP group for blast-radius rules
        
        Args:
            ap_id: Access point ID
            neighbor_list: List of neighbors with RSSI
            
        Returns:
            List of AP IDs in the group
        """
        group = [ap_id]
        
        for neighbor in neighbor_list:
            neighbor_ap_id = neighbor.get('ap_id')
            neighbor_rssi = neighbor.get('rssi_dBm', -100)
            
            if neighbor_rssi > self.budget.blast_radius_rssi_threshold_dBm:
                if neighbor_ap_id and neighbor_ap_id not in group:
                    group.append(neighbor_ap_id)
        
        return group
    
    def set_total_aps(self, total_aps: int):
        """Set total number of APs in system"""
        self.total_aps = total_aps


def create_change_budget_manager(budget: Optional[ChangeBudget] = None) -> ChangeBudgetManager:
    """Factory function to create change budget manager"""
    return ChangeBudgetManager(budget=budget)

