"""
RRM-Plus Operational Plan Orchestrator

Main orchestrator that coordinates all components:
- Validation pipeline
- A/B testing
- Rollback system
- Change budget
- BO guardrails
- ML gates
- Monitoring
"""

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import uuid

from .validation_pipeline import (
    ValidationPipeline, ValidationResult, APConfig, APState, create_validation_pipeline
)
from .ab_testing import (
    ABTestingEngine, ABTestConfig, ABDecision, create_ab_engine
)
from .rollback_system import (
    RollbackSystem, RollbackTrigger, APMetrics as RollbackMetrics, create_rollback_system
)
from .change_budget import (
    ChangeBudgetManager, ChangeBudget, ChangeType, create_change_budget_manager
)
from .bo_guardrails import (
    BOGuardrails, BOStatus, BOState, create_bo_guardrails
)
from .ml_gates import (
    MLGates, MLGateDecision, ClassifierOutput, WorldModelOutput, create_ml_gates
)
from .monitoring import (
    MonitoringSystem, MonitoringWindow, create_monitoring_system
)


class ChangeDecision(Enum):
    """Final change decision"""
    APPLY_DIRECT = "APPLY_DIRECT"
    APPLY_AFTER_AB = "APPLY_AFTER_AB"
    DEFER = "DEFER"
    REJECT = "REJECT"
    ROLLBACK = "ROLLBACK"


@dataclass
class ChangeRequest:
    """Configuration change request"""
    ap_id: str
    candidate_config: APConfig
    change_type: ChangeType
    change_id: str
    reason: str
    predicted_uplift_p50_pct: float = 0.0
    predicted_p95_retries_increase_pp: float = 0.0
    world_model_output: Optional[WorldModelOutput] = None
    classifier_output: Optional[ClassifierOutput] = None


@dataclass
class ChangeResponse:
    """Response to change request"""
    decision: ChangeDecision
    change_id: str
    reason: str
    validation_checks: List = None
    ab_test_id: Optional[str] = None
    rollback_event: Optional = None
    requires_manual_review: bool = False


class RRMOrchestrator:
    """
    Main orchestrator for RRM-Plus operational plan.
    
    Coordinates all components to safely manage configuration changes.
    """
    
    def __init__(self,
                 site_config: Optional[Dict] = None,
                 ab_config: Optional[ABTestConfig] = None,
                 change_budget: Optional[ChangeBudget] = None):
        """
        Initialize orchestrator
        
        Args:
            site_config: Site-specific configuration
            ab_config: A/B test configuration
            change_budget: Change budget configuration
        """
        # Initialize all components
        self.validation = create_validation_pipeline(site_config)
        self.ab_engine = create_ab_engine(ab_config)
        self.rollback = create_rollback_system()
        self.budget = create_change_budget_manager(change_budget)
        self.bo_guardrails = create_bo_guardrails()
        self.ml_gates = create_ml_gates()
        self.monitoring = create_monitoring_system()
        
        # World model predictor (would be injected in real system)
        self.world_model_predictor: Optional[Callable] = None
        
        # Active changes
        self.active_changes: Dict[str, ChangeRequest] = {}  # change_id -> request
    
    def process_change_request(self, request: ChangeRequest) -> ChangeResponse:
        """
        Process a configuration change request through complete pipeline
        
        Args:
            request: Change request
            
        Returns:
            ChangeResponse with decision
        """
        change_id = request.change_id or str(uuid.uuid4())
        ap_id = request.ap_id
        
        # Step 1: Check rollback first (highest priority)
        rollback_metrics = self._get_rollback_metrics(ap_id)
        if rollback_metrics:
            rollback_event = self.rollback.check_rollback(ap_id, rollback_metrics, request.candidate_config.__dict__)
            if rollback_event:
                return ChangeResponse(
                    decision=ChangeDecision.ROLLBACK,
                    change_id=change_id,
                    reason=f"Rollback triggered: {rollback_event.reason}",
                    rollback_event=rollback_event
                )
        
        # Step 2: Check change budget
        can_change, budget_reason = self.budget.can_make_change(
            ap_id, request.change_type
        )
        if not can_change:
            return ChangeResponse(
                decision=ChangeDecision.DEFER,
                change_id=change_id,
                reason=f"Change budget: {budget_reason}"
            )
        
        # Step 3: Get AP state for validation
        ap_state = self._get_ap_state(ap_id, request)
        
        # Step 4: Run validation pipeline
        validation_result, validation_checks = self.validation.validate(
            request.candidate_config, ap_state
        )
        
        if validation_result == ValidationResult.FAIL:
            return ChangeResponse(
                decision=ChangeDecision.REJECT,
                change_id=change_id,
                reason="Validation failed",
                validation_checks=validation_checks
            )
        
        if validation_result == ValidationResult.DEFER:
            return ChangeResponse(
                decision=ChangeDecision.DEFER,
                change_id=change_id,
                reason="Validation deferred",
                validation_checks=validation_checks
            )
        
        # Step 5: Check ML gates
        ml_decision = None
        if request.classifier_output:
            ml_decision, ml_reason = self.ml_gates.check_classifier(request.classifier_output)
            if ml_decision == MLGateDecision.BLOCK:
                return ChangeResponse(
                    decision=ChangeDecision.REJECT,
                    change_id=change_id,
                    reason=f"ML gate blocked: {ml_reason}"
                )
        
        if request.world_model_output:
            ml_decision, ml_reason = self.ml_gates.check_world_model(
                request.world_model_output, ap_id
            )
            if ml_decision == MLGateDecision.MANUAL_REVIEW:
                return ChangeResponse(
                    decision=ChangeDecision.DEFER,
                    change_id=change_id,
                    reason=f"ML gate requires review: {ml_reason}",
                    requires_manual_review=True
                )
        
        # Step 6: Determine if A/B needed
        requires_ab = False
        
        if validation_result == ValidationResult.REQUIRE_AB:
            requires_ab = True
        elif ml_decision == MLGateDecision.REQUIRE_AB:
            requires_ab = True
        elif self.ab_engine.should_run_ab(
            request.predicted_uplift_p50_pct,
            request.predicted_p95_retries_increase_pp,
            ap_state.detected_nonwifi_conf,
            request.world_model_output.prediction_confidence if request.world_model_output else 0.0,
            ap_state.num_associated_clients
        ):
            requires_ab = True
        
        # Step 7: Make decision
        if requires_ab:
            # Start A/B test
            ab_test_id = f"ab_{change_id}"
            current_config = ap_state.current_config.__dict__
            candidate_config = request.candidate_config.__dict__
            
            self.ab_engine.start_ab_test(
                ab_test_id, ap_id, current_config, candidate_config
            )
            
            return ChangeResponse(
                decision=ChangeDecision.APPLY_AFTER_AB,
                change_id=change_id,
                reason="A/B test required",
                validation_checks=validation_checks,
                ab_test_id=ab_test_id
            )
        else:
            # Direct apply
            return ChangeResponse(
                decision=ChangeDecision.APPLY_DIRECT,
                change_id=change_id,
                reason="All checks passed, direct apply",
                validation_checks=validation_checks
            )
    
    def commit_change(self,
                     change_id: str,
                     ap_id: str,
                     config: APConfig,
                     change_type: ChangeType):
        """
        Commit a configuration change
        
        Args:
            change_id: Change identifier
            ap_id: Access point ID
            config: Configuration to apply
            change_type: Type of change
        """
        # Record in budget manager
        previous_config = self._get_current_config(ap_id)
        self.budget.record_change(
            ap_id, change_type, previous_config, config.__dict__, change_id
        )
        
        # Set as stable config in rollback system
        self.rollback.set_stable_config(ap_id, config.__dict__)
        
        # Start improvement tracking for hysteresis
        self.budget.start_improvement_tracking(ap_id)
    
    def _get_ap_state(self, ap_id: str, request: ChangeRequest) -> APState:
        """Get current AP state for validation"""
        # In real system, would fetch from telemetry/monitoring
        # For now, create from request data
        
        current_config = self._get_current_config(ap_id)
        
        return APState(
            ap_id=ap_id,
            current_config=APConfig(**current_config) if current_config else APConfig(
                ap_id=ap_id, channel=1, channel_width_MHz=20, tx_power_dBm=20.0
            ),
            detected_nonwifi_conf=0.05,  # Would come from telemetry
            psd_mean_dBm=-85.0,
            psd_var_dB2=5.0,
            sensing_airtime_frac=0.015,
            channel_util_pct=60.0,
            num_associated_clients=15,
            neighbor_ranked_list=[],
            world_model_r2=0.75,
            prediction_confidence=0.7,
            is_peak_time=False
        )
    
    def _get_rollback_metrics(self, ap_id: str) -> Optional[RollbackMetrics]:
        """Get metrics for rollback checking"""
        # In real system, would fetch from monitoring
        # For now, return None (no rollback needed)
        return None
    
    def _get_current_config(self, ap_id: str) -> Dict:
        """Get current AP configuration"""
        stable = self.rollback.get_stable_config(ap_id)
        if stable:
            return stable
        
        # Default config
        return {
            'ap_id': ap_id,
            'channel': 1,
            'channel_width_MHz': 20,
            'tx_power_dBm': 20.0
        }


def create_orchestrator(site_config: Optional[Dict] = None) -> RRMOrchestrator:
    """Factory function to create orchestrator"""
    return RRMOrchestrator(site_config=site_config)

