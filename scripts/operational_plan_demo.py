"""
Operational Plan Demo

Demonstrates the complete RRM-Plus operational plan pipeline.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rrm.orchestrator import (
    RRMOrchestrator, ChangeRequest, ChangeType, APConfig, ChangeDecision, create_orchestrator
)
from src.rrm.world_model import create_world_model, WorldModelPrediction
from src.rrm.ml_gates import ClassifierOutput
from datetime import datetime


def demo_validation_pipeline():
    """Demonstrate validation pipeline"""
    print("="*60)
    print("DEMO: Validation Pipeline")
    print("="*60)
    
    from src.rrm.validation_pipeline import (
        ValidationPipeline, APConfig, APState, create_validation_pipeline
    )
    
    validator = create_validation_pipeline()
    
    # Create test scenario
    candidate = APConfig(
        ap_id="ap[0]",
        channel=6,
        channel_width_MHz=20,
        tx_power_dBm=22.0
    )
    
    ap_state = APState(
        ap_id="ap[0]",
        current_config=APConfig(ap_id="ap[0]", channel=1, channel_width_MHz=20, tx_power_dBm=20.0),
        detected_nonwifi_conf=0.05,  # Low interference
        psd_mean_dBm=-85.0,
        psd_var_dB2=5.0,
        sensing_airtime_frac=0.015,  # 1.5% (below 2% budget)
        channel_util_pct=60.0,
        num_associated_clients=15,
        neighbor_ranked_list=[],
        world_model_r2=0.75,
        prediction_confidence=0.7,
        is_peak_time=False
    )
    
    result, checks = validator.validate(candidate, ap_state)
    
    print(f"\nValidation Result: {result.value}")
    print(f"\nChecks:")
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"  [{status}] {check.name}: {check.reason}")
    
    return result == "PASS"


def demo_ab_testing():
    """Demonstrate A/B testing"""
    print("\n" + "="*60)
    print("DEMO: A/B Testing Engine")
    print("="*60)
    
    from src.rrm.ab_testing import ABTestingEngine, ABTestConfig, ABMetrics, create_ab_engine
    
    ab_engine = create_ab_engine()
    
    # Check if A/B should run
    should_ab = ab_engine.should_run_ab(
        predicted_uplift_p50_pct=15.0,  # 15% predicted uplift
        predicted_p95_retries_increase_pp=1.0,  # 1pp increase
        detected_nonwifi_conf=0.03,  # Low interference
        prediction_confidence=0.75,  # High confidence
        num_clients=20
    )
    
    print(f"\nShould run A/B test: {should_ab}")
    
    if should_ab:
        # Start A/B test
        test_id = "test_001"
        ab_engine.start_ab_test(
            test_id, "ap[0]",
            control_config={'channel': 1, 'tx_power_dBm': 20.0},
            treatment_config={'channel': 6, 'tx_power_dBm': 22.0}
        )
        print(f"  Started A/B test: {test_id}")
        
        # Simulate metrics
        control_metrics = ABMetrics(
            p50_throughput_Mbps=50.0,
            p95_throughput_Mbps=80.0,
            p50_retries=0.05,
            p95_retries=0.08,
            p95_per=0.02,
            p95_uplink_per=0.03,
            bss_tm_acceptance_rate=0.95,
            client_throughput_distribution={'client1': 50.0, 'client2': 60.0},
            num_clients=20,
            timestamp=datetime.now()
        )
        
        treatment_metrics = ABMetrics(
            p50_throughput_Mbps=57.5,  # 15% improvement
            p95_throughput_Mbps=90.0,
            p50_retries=0.05,
            p95_retries=0.09,  # 1pp increase
            p95_per=0.02,
            p95_uplink_per=0.03,
            bss_tm_acceptance_rate=0.95,
            client_throughput_distribution={'client1': 57.5, 'client2': 69.0},
            num_clients=20,
            timestamp=datetime.now()
        )
        
        ab_engine.record_metrics(test_id, "control", control_metrics)
        ab_engine.record_metrics(test_id, "treatment", treatment_metrics)
        
        # Evaluate
        result = ab_engine.evaluate_test(test_id)
        if result:
            print(f"\n  A/B Test Result: {result.decision.value}")
            print(f"  Uplift: {result.uplift_p50_throughput:.1f}%")
            print(f"  Retries change: {result.change_p95_retries:.2f}pp")
            print(f"  Client harm: {result.client_harm_count}")
            print(f"  Reason: {result.reason}")


def demo_rollback():
    """Demonstrate rollback system"""
    print("\n" + "="*60)
    print("DEMO: Rollback System")
    print("="*60)
    
    from src.rrm.rollback_system import RollbackSystem, APMetrics, create_rollback_system
    
    rollback = create_rollback_system()
    
    # Set stable config
    rollback.set_stable_config("ap[0]", {
        'channel': 1,
        'tx_power_dBm': 20.0
    })
    
    # Simulate SLO breach
    metrics = APMetrics(
        ap_id="ap[0]",
        p95_retries=0.10,  # 10% (exceeds 8% threshold)
        p95_retries_baseline=0.06,
        client_throughputs={'client1': 50.0},
        client_retries={'client1': 0.08},
        client_per={'client1': 0.03},
        detected_nonwifi_conf=0.05,
        detected_nonwifi_conf_baseline=0.03,
        config_changes_last_12h=1
    )
    
    current_config = {'channel': 6, 'tx_power_dBm': 22.0}
    
    rollback_event = rollback.check_rollback("ap[0]", metrics, current_config)
    
    if rollback_event:
        print(f"\n  Rollback Triggered: {rollback_event.trigger.value}")
        print(f"  Reason: {rollback_event.reason}")
        print(f"  Stable config: {rollback_event.previous_config}")
        print(f"  Current config: {rollback_event.current_config}")
    
    # Check cooloff
    in_cooloff = rollback.is_in_cooloff("ap[0]")
    print(f"\n  In cooloff period: {in_cooloff}")


def demo_change_budget():
    """Demonstrate change budget"""
    print("\n" + "="*60)
    print("DEMO: Change Budget Manager")
    print("="*60)
    
    from src.rrm.change_budget import ChangeBudgetManager, ChangeType, create_change_budget_manager
    
    budget = create_change_budget_manager()
    budget.set_total_aps(100)
    
    # Check if change allowed
    can_change, reason = budget.can_make_change("ap[0]", ChangeType.CHANNEL)
    print(f"\n  Can make change: {can_change}")
    print(f"  Reason: {reason}")
    
    # Record a change
    budget.record_change(
        "ap[0]", ChangeType.CHANNEL,
        {'channel': 1}, {'channel': 6}, "change_001"
    )
    
    # Check again (should be blocked by backoff)
    can_change, reason = budget.can_make_change("ap[0]", ChangeType.CHANNEL)
    print(f"\n  After change - Can make change: {can_change}")
    print(f"  Reason: {reason}")


def demo_complete_pipeline():
    """Demonstrate complete orchestrator pipeline"""
    print("\n" + "="*60)
    print("DEMO: Complete Orchestrator Pipeline")
    print("="*60)
    
    orchestrator = create_orchestrator()
    
    # Create change request
    request = ChangeRequest(
        ap_id="ap[0]",
        candidate_config=APConfig(
            ap_id="ap[0]",
            channel=6,
            channel_width_MHz=20,
            tx_power_dBm=22.0
        ),
        change_type=ChangeType.CHANNEL,
        change_id="change_001",
        reason="Move to cleaner channel",
        predicted_uplift_p50_pct=12.0,
        predicted_p95_retries_increase_pp=1.0,
        world_model_output=WorldModelPrediction(
            predicted_per=0.02,
            predicted_retries=0.06,
            predicted_throughput_Mbps=55.0,
            r2=0.75,
            mae=0.05,
            prediction_confidence=0.7,
            training_mae=0.05
        ),
        classifier_output=ClassifierOutput(
            predicted_class="WiFi",
            confidence=0.85,
            features={}
        )
    )
    
    # Process request
    response = orchestrator.process_change_request(request)
    
    print(f"\n  Decision: {response.decision.value}")
    print(f"  Reason: {response.reason}")
    
    if response.validation_checks:
        print(f"\n  Validation Checks:")
        for check in response.validation_checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"    [{status}] {check.name}")
    
    if response.ab_test_id:
        print(f"\n  A/B Test ID: {response.ab_test_id}")
    
    if response.decision == ChangeDecision.APPLY_DIRECT:
        # Commit change
        orchestrator.commit_change(
            response.change_id,
            request.ap_id,
            request.candidate_config,
            request.change_type
        )
        print(f"\n  [SUCCESS] Change committed successfully")


def main():
    """Run all demos"""
    print("="*60)
    print("RRM-PLUS OPERATIONAL PLAN DEMO")
    print("="*60)
    
    demo_validation_pipeline()
    demo_ab_testing()
    demo_rollback()
    demo_change_budget()
    demo_complete_pipeline()
    
    print("\n" + "="*60)
    print("✅ DEMO COMPLETE")
    print("="*60)
    print("\nAll operational plan components demonstrated:")
    print("  [OK] Validation Pipeline")
    print("  [OK] A/B Testing Engine")
    print("  [OK] Rollback System")
    print("  [OK] Change Budget Manager")
    print("  [OK] Complete Orchestrator")


if __name__ == "__main__":
    main()

