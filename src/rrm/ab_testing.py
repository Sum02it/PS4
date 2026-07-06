"""
A/B Testing Engine

Implements A/B testing for configuration changes with metrics monitoring
and success criteria evaluation.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta
import numpy as np


class ABDecision(Enum):
    """A/B test decision"""
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    INCONCLUSIVE = "INCONCLUSIVE"
    EXTEND = "EXTEND"


@dataclass
class ABMetrics:
    """Metrics collected during A/B test"""
    p50_throughput_Mbps: float
    p95_throughput_Mbps: float
    p50_retries: float
    p95_retries: float
    p95_per: float
    p95_uplink_per: float
    bss_tm_acceptance_rate: float
    client_throughput_distribution: Dict[str, float]  # client_id -> throughput
    num_clients: int
    timestamp: datetime


@dataclass
class ABTestConfig:
    """A/B test configuration"""
    duration_minutes: int = 60
    min_duration_minutes: int = 30
    max_duration_minutes: int = 120
    min_clients: int = 10
    min_client_percentage: float = 0.1
    split_type: str = "ap_level"  # "ap_level" or "client_level"
    random_seed: Optional[int] = None


@dataclass
class ABTestResult:
    """Result of A/B test"""
    decision: ABDecision
    control_metrics: ABMetrics
    treatment_metrics: ABMetrics
    uplift_p50_throughput: float  # percentage
    change_p95_retries: float  # percentage points
    client_harm_count: int
    p_value: Optional[float] = None
    reason: str = ""


class ABTestingEngine:
    """
    A/B Testing Engine for configuration changes.
    
    Monitors metrics and evaluates success criteria.
    """
    
    def __init__(self, config: Optional[ABTestConfig] = None):
        """
        Initialize A/B testing engine
        
        Args:
            config: A/B test configuration
        """
        self.config = config or ABTestConfig()
        self.active_tests: Dict[str, Dict] = {}  # test_id -> test_data
        
        # Success criteria thresholds
        self.min_p50_uplift_pct = 10.0
        self.max_p95_retries_increase_pp = 2.0
        self.max_client_throughput_drop_pct = 30.0
        self.max_client_harm_duration_min = 10
        self.inconclusive_p_threshold = 0.1
    
    def should_run_ab(self, 
                     predicted_uplift_p50_pct: float,
                     predicted_p95_retries_increase_pp: float,
                     detected_nonwifi_conf: float,
                     prediction_confidence: float,
                     num_clients: int) -> bool:
        """
        Determine if A/B test should be run
        
        Args:
            predicted_uplift_p50_pct: Predicted P50 throughput uplift
            predicted_p95_retries_increase_pp: Predicted P95 retries increase
            detected_nonwifi_conf: Non-WiFi interference confidence
            prediction_confidence: World model prediction confidence
            num_clients: Number of active clients
            
        Returns:
            True if A/B test should be run
        """
        # A/B required when risk > minimal
        # A/B if ALL conditions met:
        conditions = [
            predicted_uplift_p50_pct >= self.min_p50_uplift_pct,
            predicted_p95_retries_increase_pp <= self.max_p95_retries_increase_pp,
            detected_nonwifi_conf < 0.05,
            prediction_confidence >= 0.65,
            num_clients >= max(self.config.min_clients, int(num_clients * self.config.min_client_percentage))
        ]
        
        return all(conditions)
    
    def start_ab_test(self, 
                     test_id: str,
                     ap_id: str,
                     control_config: Dict,
                     treatment_config: Dict) -> bool:
        """
        Start a new A/B test
        
        Args:
            test_id: Unique test identifier
            ap_id: Access point ID
            control_config: Control group configuration
            treatment_config: Treatment group configuration
            
        Returns:
            True if test started successfully
        """
        if test_id in self.active_tests:
            return False  # Test already exists
        
        self.active_tests[test_id] = {
            'ap_id': ap_id,
            'control_config': control_config,
            'treatment_config': treatment_config,
            'start_time': datetime.now(),
            'control_metrics': [],
            'treatment_metrics': [],
            'status': 'RUNNING'
        }
        
        return True
    
    def record_metrics(self, 
                      test_id: str,
                      group: str,  # "control" or "treatment"
                      metrics: ABMetrics) -> bool:
        """
        Record metrics for A/B test
        
        Args:
            test_id: Test identifier
            group: Group name
            metrics: Metrics to record
            
        Returns:
            True if recorded successfully
        """
        if test_id not in self.active_tests:
            return False
        
        test = self.active_tests[test_id]
        if group == "control":
            test['control_metrics'].append(metrics)
        elif group == "treatment":
            test['treatment_metrics'].append(metrics)
        else:
            return False
        
        return True
    
    def evaluate_test(self, test_id: str) -> Optional[ABTestResult]:
        """
        Evaluate A/B test and make decision
        
        Args:
            test_id: Test identifier
            
        Returns:
            ABTestResult if test can be evaluated, None otherwise
        """
        if test_id not in self.active_tests:
            return None
        
        test = self.active_tests[test_id]
        
        if len(test['control_metrics']) == 0 or len(test['treatment_metrics']) == 0:
            return None  # Not enough data
        
        # Get latest metrics
        control_latest = test['control_metrics'][-1]
        treatment_latest = test['treatment_metrics'][-1]
        
        # Calculate uplift
        uplift_p50 = ((treatment_latest.p50_throughput_Mbps - control_latest.p50_throughput_Mbps) 
                      / control_latest.p50_throughput_Mbps * 100)
        
        # Calculate retries change
        retries_change_pp = (treatment_latest.p95_retries - control_latest.p95_retries) * 100
        
        # Check for client harm
        client_harm_count = self._count_client_harm(
            control_latest.client_throughput_distribution,
            treatment_latest.client_throughput_distribution
        )
        
        # Check elapsed time
        elapsed = datetime.now() - test['start_time']
        elapsed_minutes = elapsed.total_seconds() / 60
        
        # Evaluate success criteria
        decision, reason = self._evaluate_criteria(
            uplift_p50,
            retries_change_pp,
            client_harm_count,
            elapsed_minutes
        )
        
        # Calculate p-value (simplified - would use proper statistical test)
        p_value = self._calculate_p_value(control_latest, treatment_latest)
        
        if decision == ABDecision.INCONCLUSIVE and p_value > self.inconclusive_p_threshold:
            if elapsed_minutes < self.config.max_duration_minutes:
                decision = ABDecision.EXTEND
                reason = f"Inconclusive results (p={p_value:.3f}), extending test"
        
        result = ABTestResult(
            decision=decision,
            control_metrics=control_latest,
            treatment_metrics=treatment_latest,
            uplift_p50_throughput=uplift_p50,
            change_p95_retries=retries_change_pp,
            client_harm_count=client_harm_count,
            p_value=p_value,
            reason=reason
        )
        
        return result
    
    def _evaluate_criteria(self,
                          uplift_p50: float,
                          retries_change_pp: float,
                          client_harm_count: int,
                          elapsed_minutes: float) -> Tuple[ABDecision, str]:
        """Evaluate A/B test success criteria"""
        
        # Accept if all criteria met
        if (uplift_p50 >= self.min_p50_uplift_pct and
            retries_change_pp <= self.max_p95_retries_increase_pp and
            client_harm_count == 0):
            return ABDecision.ACCEPT, "All success criteria met"
        
        # Reject if any hard failure
        if retries_change_pp > self.max_p95_retries_increase_pp:
            return ABDecision.REJECT, f"P95 retries increased by {retries_change_pp:.2f}pp (max {self.max_p95_retries_increase_pp}pp)"
        
        if client_harm_count > 0:
            return ABDecision.REJECT, f"{client_harm_count} clients experienced >30% throughput drop"
        
        if uplift_p50 < self.min_p50_uplift_pct:
            if elapsed_minutes >= self.config.min_duration_minutes:
                return ABDecision.REJECT, f"P50 uplift {uplift_p50:.1f}% < {self.min_p50_uplift_pct}%"
            else:
                return ABDecision.INCONCLUSIVE, f"P50 uplift {uplift_p50:.1f}% below threshold, need more data"
        
        return ABDecision.INCONCLUSIVE, "Results inconclusive, need more data"
    
    def _count_client_harm(self,
                          control_dist: Dict[str, float],
                          treatment_dist: Dict[str, float]) -> int:
        """Count clients with >30% throughput drop sustained"""
        harm_count = 0
        
        for client_id, control_tput in control_dist.items():
            if client_id in treatment_dist:
                treatment_tput = treatment_dist[client_id]
                drop_pct = ((control_tput - treatment_tput) / control_tput * 100) if control_tput > 0 else 0
                
                if drop_pct > self.max_client_throughput_drop_pct:
                    harm_count += 1
        
        return harm_count
    
    def _calculate_p_value(self, control: ABMetrics, treatment: ABMetrics) -> float:
        """Calculate p-value for statistical significance (simplified)"""
        # Simplified p-value calculation
        # In real implementation, would use proper statistical test (t-test, Mann-Whitney, etc.)
        
        # For now, return a placeholder based on difference magnitude
        diff = abs(treatment.p50_throughput_Mbps - control.p50_throughput_Mbps)
        mean_tput = (control.p50_throughput_Mbps + treatment.p50_throughput_Mbps) / 2
        
        if mean_tput == 0:
            return 1.0
        
        # Rough approximation: larger relative difference = smaller p-value
        relative_diff = diff / mean_tput
        p_value = max(0.01, min(0.5, 1.0 - relative_diff * 2))
        
        return p_value
    
    def end_test(self, test_id: str) -> Optional[ABTestResult]:
        """End A/B test and return final result"""
        result = self.evaluate_test(test_id)
        
        if test_id in self.active_tests:
            self.active_tests[test_id]['status'] = 'COMPLETED'
            if result:
                self.active_tests[test_id]['final_result'] = result
        
        return result


def create_ab_engine(config: Optional[ABTestConfig] = None) -> ABTestingEngine:
    """Factory function to create A/B testing engine"""
    return ABTestingEngine(config=config)
