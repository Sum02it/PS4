"""
Bayesian Optimization Guardrails

Implements operational guardrails for BO to ensure safe exploration.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np


class BOStatus(Enum):
    """BO status"""
    ALLOWED = "ALLOWED"
    BLOCKED = "BLOCKED"
    LIMITED = "LIMITED"


@dataclass
class BOConstraints:
    """BO action space constraints"""
    min_channel: int = 1
    max_channel: int = 165
    allowed_channels: Optional[List[int]] = None
    min_channel_width_MHz: int = 20
    max_channel_width_MHz: int = 160
    allowed_widths: List[int] = None  # [20, 40, 80, 160]
    min_tx_power_dBm: float = 5.0
    max_tx_power_dBm: float = 30.0
    min_obss_pd_dBm: float = -82.0
    max_obss_pd_dBm: float = -62.0


@dataclass
class BOLimits:
    """BO resource limits"""
    max_calls_per_run: int = 20
    max_initial_seeds: int = 5
    max_calls_per_day_per_ap: int = 50
    min_step_size_channel: int = 1
    min_step_size_power_dB: float = 1.0


@dataclass
class BOState:
    """Current state for BO eligibility check"""
    ap_id: str
    is_pilot_mode: bool
    is_off_peak: bool
    detected_nonwifi_conf: float
    channel_util_pct: float
    bo_calls_today: int
    bo_calls_this_run: int
    rollback_count_7d: int


class BOGuardrails:
    """
    Bayesian Optimization guardrails.
    
    Implements safety checks before allowing BO exploration.
    """
    
    def __init__(self,
                 constraints: Optional[BOConstraints] = None,
                 limits: Optional[BOLimits] = None):
        """
        Initialize BO guardrails
        
        Args:
            constraints: Action space constraints
            limits: Resource limits
        """
        self.constraints = constraints or BOConstraints()
        self.limits = limits or BOLimits()
        
        if self.constraints.allowed_widths is None:
            self.constraints.allowed_widths = [20, 40, 80, 160]
        
        # Eligibility thresholds
        self.max_nonwifi_conf = 0.05
        self.max_channel_util = 0.80
        self.max_rollbacks_for_bo = 1
    
    def check_eligibility(self, state: BOState) -> Tuple[BOStatus, str]:
        """
        Check if BO is allowed for AP
        
        Args:
            state: Current BO state
            
        Returns:
            (BOStatus, reason)
        """
        # 7.1 When Online BO Allowed
        if not state.is_pilot_mode and not state.is_off_peak:
            return BOStatus.BLOCKED, "BO only allowed in pilot mode or off-peak"
        
        if state.detected_nonwifi_conf >= self.max_nonwifi_conf:
            return BOStatus.BLOCKED, f"Non-WiFi interference {state.detected_nonwifi_conf:.3f} >= {self.max_nonwifi_conf}"
        
        if state.channel_util_pct >= self.max_channel_util * 100:
            return BOStatus.BLOCKED, f"Channel utilization {state.channel_util_pct:.1f}% >= {self.max_channel_util * 100}%"
        
        if state.rollback_count_7d >= self.max_rollbacks_for_bo:
            return BOStatus.BLOCKED, f"Too many rollbacks ({state.rollback_count_7d}) - BO disabled"
        
        # 7.2 BO Resource Limits
        if state.bo_calls_today >= self.limits.max_calls_per_day_per_ap:
            return BOStatus.BLOCKED, f"BO calls today {state.bo_calls_today} >= {self.limits.max_calls_per_day_per_ap}"
        
        if state.bo_calls_this_run >= self.limits.max_calls_per_run:
            return BOStatus.BLOCKED, f"BO calls this run {state.bo_calls_this_run} >= {self.limits.max_calls_per_run}"
        
        return BOStatus.ALLOWED, "BO allowed"
    
    def validate_action(self, action: Dict) -> Tuple[bool, str]:
        """
        Validate BO action against constraints
        
        Args:
            action: Proposed action {channel, channel_width_MHz, tx_power_dBm, obss_pd_dBm}
            
        Returns:
            (is_valid, reason)
        """
        # Channel validation
        channel = action.get('channel')
        if channel is not None:
            if channel < self.constraints.min_channel or channel > self.constraints.max_channel:
                return False, f"Channel {channel} out of range [{self.constraints.min_channel}, {self.constraints.max_channel}]"
            
            if self.constraints.allowed_channels and channel not in self.constraints.allowed_channels:
                return False, f"Channel {channel} not in allowed list"
        
        # Channel width validation
        width = action.get('channel_width_MHz')
        if width is not None:
            if width not in self.constraints.allowed_widths:
                return False, f"Channel width {width}MHz not in allowed widths {self.constraints.allowed_widths}"
        
        # TX power validation
        tx_power = action.get('tx_power_dBm')
        if tx_power is not None:
            if tx_power < self.constraints.min_tx_power_dBm or tx_power > self.constraints.max_tx_power_dBm:
                return False, f"TX power {tx_power}dBm out of range [{self.constraints.min_tx_power_dBm}, {self.constraints.max_tx_power_dBm}]"
        
        # OBSS-PD validation
        obss_pd = action.get('obss_pd_dBm')
        if obss_pd is not None:
            if obss_pd < self.constraints.min_obss_pd_dBm or obss_pd > self.constraints.max_obss_pd_dBm:
                return False, f"OBSS-PD {obss_pd}dBm out of range [{self.constraints.min_obss_pd_dBm}, {self.constraints.max_obss_pd_dBm}]"
        
        return True, "Action valid"
    
    def suggest_step_size(self, uncertainty: float) -> Dict[str, float]:
        """
        Suggest step size based on model uncertainty
        
        Args:
            uncertainty: Model prediction uncertainty (0-1)
            
        Returns:
            Suggested step sizes for each parameter
        """
        # High uncertainty -> smaller steps
        scale_factor = max(0.1, 1.0 - uncertainty)
        
        return {
            'channel': max(1, int(self.limits.min_step_size_channel * scale_factor)),
            'tx_power_dB': max(0.5, self.limits.min_step_size_power_dB * scale_factor),
            'obss_pd_dB': max(0.5, 1.0 * scale_factor)
        }
    
    def should_require_ab(self, uncertainty: float, confidence: float) -> bool:
        """
        Determine if A/B test required before applying BO suggestion
        
        Args:
            uncertainty: Model uncertainty
            confidence: Prediction confidence
            
        Returns:
            True if A/B required
        """
        # High uncertainty or low confidence -> require A/B
        if uncertainty > 0.3:
            return True
        
        if confidence < 0.6:
            return True
        
        return False


def create_bo_guardrails(constraints: Optional[BOConstraints] = None,
                         limits: Optional[BOLimits] = None) -> BOGuardrails:
    """Factory function to create BO guardrails"""
    return BOGuardrails(constraints=constraints, limits=limits)

