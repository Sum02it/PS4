"""
Pre-Change Validation Pipeline

Validates candidate AP configuration changes before applying them.
Implements all safety checks from the operational plan.
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np


class ValidationResult(Enum):
    """Validation outcome"""
    PASS = "PASS"
    FAIL = "FAIL"
    DEFER = "DEFER"
    REQUIRE_AB = "REQUIRE_AB"


@dataclass
class ValidationCheck:
    """Result of a single validation check"""
    name: str
    passed: bool
    reason: str
    severity: str  # "HARD" (instant reject) or "SOFT" (can defer)


@dataclass
class APConfig:
    """Access Point configuration"""
    ap_id: str
    channel: int
    channel_width_MHz: int
    tx_power_dBm: float
    obss_pd_dBm: Optional[float] = None


@dataclass
class APState:
    """Current AP state for validation"""
    ap_id: str
    current_config: APConfig
    detected_nonwifi_conf: float
    psd_mean_dBm: float
    psd_var_dB2: float
    sensing_airtime_frac: float
    channel_util_pct: float
    num_associated_clients: int
    neighbor_ranked_list: List[Dict]  # List of {ap_id, rssi_dBm}
    sensing_airtime_budget: float = 0.02
    world_model_r2: float = 0.0
    prediction_confidence: float = 0.0
    is_peak_time: bool = False
    site_regulatory_policy: Dict = None


class ValidationPipeline:
    """
    Pre-change validation pipeline implementing all safety checks.
    
    Checks in order:
    1. Regulatory/DFS/EIRP
    2. Interference Safety
    3. Sensing Airtime Safety
    4. World-Model Sanity
    5. Locality/Blast-Radius
    6. Active Client Impact
    """
    
    def __init__(self, 
                 site_config: Optional[Dict] = None,
                 high_client_threshold: int = 20,
                 min_neighbor_rssi_dBm: float = -85.0):
        """
        Initialize validation pipeline
        
        Args:
            site_config: Site-specific configuration
            high_client_threshold: Threshold for high client count
            min_neighbor_rssi_dBm: Minimum RSSI for neighbor grouping
        """
        self.site_config = site_config or {}
        self.high_client_threshold = high_client_threshold
        self.min_neighbor_rssi_dBm = min_neighbor_rssi_dBm
        
        # Site-specific thresholds
        self.psd_mean_threshold = self.site_config.get('psd_mean_threshold_dBm', -80.0)
        self.psd_var_threshold = self.site_config.get('psd_var_threshold_dB2', 10.0)
        self.nonwifi_conf_threshold = 0.1
        self.world_model_r2_min = 0.7
        self.prediction_confidence_min = 0.6
        self.max_retries_p95 = 0.08  # 8%
        self.max_channel_util = 0.95  # 95%
    
    def validate(self, candidate_config: APConfig, ap_state: APState) -> Tuple[ValidationResult, List[ValidationCheck]]:
        """
        Run complete validation pipeline
        
        Args:
            candidate_config: Proposed configuration change
            ap_state: Current AP state
            
        Returns:
            (ValidationResult, List[ValidationCheck])
        """
        checks = []
        
        # 2.1 Regulatory/DFS/EIRP Check
        check = self._check_regulatory(candidate_config, ap_state)
        checks.append(check)
        if not check.passed and check.severity == "HARD":
            return ValidationResult.FAIL, checks
        
        # 2.2 Interference Safety Check
        check = self._check_interference_safety(ap_state)
        checks.append(check)
        if not check.passed and check.severity == "HARD":
            return ValidationResult.FAIL, checks
        
        # 2.3 Sensing Airtime Safety
        check = self._check_sensing_airtime(ap_state)
        checks.append(check)
        if not check.passed:
            return ValidationResult.FAIL, checks
        
        # 2.4 World-Model Sanity Check
        check = self._check_world_model(ap_state)
        checks.append(check)
        if not check.passed:
            return ValidationResult.FAIL, checks
        
        # 2.5 Locality/Blast-Radius Check
        check = self._check_locality(candidate_config, ap_state)
        checks.append(check)
        if not check.passed:
            return ValidationResult.REQUIRE_AB, checks
        
        # 2.6 Active Client Impact Check
        check = self._check_client_impact(ap_state)
        checks.append(check)
        if not check.passed:
            return ValidationResult.DEFER, checks
        
        # All checks passed
        return ValidationResult.PASS, checks
    
    def _check_regulatory(self, config: APConfig, state: APState) -> ValidationCheck:
        """2.1 Regulatory/DFS/EIRP Check"""
        reasons = []
        
        # DFS check (simplified - would check DFS database in real system)
        if config.channel in [52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144]:
            # DFS channels - would check if DFS detection available
            if not self.site_config.get('dfs_detection_available', False):
                reasons.append("DFS channel without DFS detection")
        
        # EIRP check
        max_eirp = self.site_config.get('max_eirp_dBm', 30.0)
        if config.tx_power_dBm > max_eirp:
            reasons.append(f"tx_power {config.tx_power_dBm}dBm exceeds EIRP limit {max_eirp}dBm")
        
        # Channel width constraints
        if config.channel_width_MHz not in [20, 40, 80, 160]:
            reasons.append(f"Invalid channel width: {config.channel_width_MHz}MHz")
        
        passed = len(reasons) == 0
        return ValidationCheck(
            name="Regulatory/DFS/EIRP",
            passed=passed,
            reason="; ".join(reasons) if reasons else "All regulatory checks passed",
            severity="HARD"
        )
    
    def _check_interference_safety(self, state: APState) -> ValidationCheck:
        """2.2 Interference Safety Check"""
        reasons = []
        
        if state.detected_nonwifi_conf >= self.nonwifi_conf_threshold:
            reasons.append(f"Non-WiFi confidence {state.detected_nonwifi_conf:.3f} >= {self.nonwifi_conf_threshold}")
        
        if state.psd_mean_dBm > self.psd_mean_threshold:
            reasons.append(f"PSD mean {state.psd_mean_dBm:.2f}dBm > threshold {self.psd_mean_threshold}dBm")
        
        if state.psd_var_dB2 > self.psd_var_threshold:
            reasons.append(f"PSD variance {state.psd_var_dB2:.2f}dB² > threshold {self.psd_var_threshold}dB²")
        
        passed = len(reasons) == 0
        return ValidationCheck(
            name="Interference Safety",
            passed=passed,
            reason="; ".join(reasons) if reasons else "Interference levels acceptable",
            severity="HARD"
        )
    
    def _check_sensing_airtime(self, state: APState) -> ValidationCheck:
        """2.3 Sensing Airtime Safety"""
        estimated_additional_cost = 0.01  # 1% margin
        available_budget = state.sensing_airtime_budget - 0.01  # 1% safety margin
        
        total_required = state.sensing_airtime_frac + estimated_additional_cost
        
        if total_required > available_budget:
            return ValidationCheck(
                name="Sensing Airtime",
                passed=False,
                reason=f"Sensing airtime {total_required:.3f} > available budget {available_budget:.3f}",
                severity="HARD"
            )
        
        return ValidationCheck(
            name="Sensing Airtime",
            passed=True,
            reason=f"Sensing airtime {state.sensing_airtime_frac:.3f} within budget",
            severity="HARD"
        )
    
    def _check_world_model(self, state: APState) -> ValidationCheck:
        """2.4 World-Model Sanity Check"""
        reasons = []
        
        if state.world_model_r2 < self.world_model_r2_min:
            reasons.append(f"World model R² {state.world_model_r2:.3f} < {self.world_model_r2_min}")
        
        if state.prediction_confidence < self.prediction_confidence_min:
            reasons.append(f"Prediction confidence {state.prediction_confidence:.3f} < {self.prediction_confidence_min}")
        
        # Note: Predicted retries/PER would come from world model prediction
        # For now, we assume they're in state if available
        
        passed = len(reasons) == 0
        return ValidationCheck(
            name="World Model",
            passed=passed,
            reason="; ".join(reasons) if reasons else "World model predictions acceptable",
            severity="HARD"
        )
    
    def _check_locality(self, config: APConfig, state: APState) -> ValidationCheck:
        """2.5 Locality/Blast-Radius Check"""
        # Check if any neighbors have strong RSSI
        strong_neighbors = [
            n for n in state.neighbor_ranked_list
            if n.get('rssi_dBm', -100) > self.min_neighbor_rssi_dBm
        ]
        
        if len(strong_neighbors) > 0 and config.channel != state.current_config.channel:
            # Channel change with strong neighbors - must be grouped
            return ValidationCheck(
                name="Locality/Blast-Radius",
                passed=False,
                reason=f"Channel change with {len(strong_neighbors)} strong neighbors (RSSI > {self.min_neighbor_rssi_dBm}dBm) - requires grouped change",
                severity="SOFT"
            )
        
        return ValidationCheck(
            name="Locality/Blast-Radius",
            passed=True,
            reason="No strong neighbors or no channel change",
            severity="SOFT"
        )
    
    def _check_client_impact(self, state: APState) -> ValidationCheck:
        """2.6 Active Client Impact Check"""
        if state.channel_util_pct > self.max_channel_util * 100:
            return ValidationCheck(
                name="Client Impact",
                passed=False,
                reason=f"Channel utilization {state.channel_util_pct:.1f}% > {self.max_channel_util * 100}%",
                severity="SOFT"
            )
        
        if state.num_associated_clients > self.high_client_threshold and state.is_peak_time:
            return ValidationCheck(
                name="Client Impact",
                passed=False,
                reason=f"High client count {state.num_associated_clients} during peak time - defer change",
                severity="SOFT"
            )
        
        return ValidationCheck(
            name="Client Impact",
            passed=True,
            reason="Client impact acceptable",
            severity="SOFT"
        )


def create_validation_pipeline(site_config: Optional[Dict] = None) -> ValidationPipeline:
    """Factory function to create validation pipeline"""
    return ValidationPipeline(site_config=site_config)
