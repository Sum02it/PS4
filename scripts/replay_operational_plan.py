"""
Replay Operational Plan on 24-Hour Log

Applies all guardrails (validation, A/B, rollback, budget) to the 24-hour
telemetry log to demonstrate how the operational plan would have behaved.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
import json

from src.rrm.orchestrator import (
    RRMOrchestrator, ChangeRequest, ChangeDecision, APConfig, ChangeType, create_orchestrator
)
from src.rrm.validation_pipeline import APState, APConfig
from src.rrm.world_model import create_world_model, WorldModelPrediction
from src.rrm.ml_gates import ClassifierOutput
from src.rrm.monitoring import MonitoringSystem, MonitoringWindow, create_monitoring_system
from utils import load_telemetry_csv


def extract_ap_state_from_telemetry(df_ap: pd.DataFrame, ap_id: str, timestamp: float) -> Optional[APState]:
    """Extract AP state from telemetry row"""
    ap_rows = df_ap[df_ap['ap_id'] == ap_id]
    if len(ap_rows) == 0:
        return None
    
    # Get closest timestamp
    ap_rows = ap_rows.copy()
    ap_rows['time_diff'] = abs(ap_rows['timestamp_s'] - timestamp)
    closest = ap_rows.nsmallest(1, 'time_diff').iloc[0]
    
    # Get neighbors from client measurements
    df_clients = df_ap[df_ap['type'] == 'client_measurement']
    neighbor_list = []
    if len(df_clients) > 0:
        # Extract neighbor info (simplified - would parse neighbor_ranked_list in real system)
        neighbor_list = []
    
    # Create AP state
    current_config = APConfig(
        ap_id=ap_id,
        channel=int(closest.get('channel', 1)),
        channel_width_MHz=int(closest.get('channel_width_MHz', 20)),
        tx_power_dBm=20.0  # Default, would come from config
    )
    
    return APState(
        ap_id=ap_id,
        current_config=current_config,
        detected_nonwifi_conf=float(closest.get('detected_nonwifi_conf', 0.0)),
        psd_mean_dBm=float(closest.get('psd_mean_dBm', -95.0)),
        psd_var_dB2=float(closest.get('psd_var_dB2', 0.0)),
        sensing_airtime_frac=float(closest.get('sensing_airtime_frac', 0.0)),
        channel_util_pct=float(closest.get('channel_util_pct', 0.0)),
        num_associated_clients=int(closest.get('num_associated_clients', 0)),
        neighbor_ranked_list=neighbor_list,
        world_model_r2=0.75,  # Would come from world model
        prediction_confidence=float(closest.get('prediction_confidence', 0.7)),
        is_peak_time=(timestamp % 86400) >= 9*3600 and (timestamp % 86400) < 17*3600
    )


def generate_candidate_configs(ap_state: APState) -> List[APConfig]:
    """Generate candidate configuration changes"""
    candidates = []
    current = ap_state.current_config
    
    # Channel change options
    if current.channel in [1, 6, 11]:
        # 2.4 GHz - try other channels
        for ch in [1, 6, 11]:
            if ch != current.channel:
                candidates.append(APConfig(
                    ap_id=current.ap_id,
                    channel=ch,
                    channel_width_MHz=current.channel_width_MHz,
                    tx_power_dBm=current.tx_power_dBm
                ))
    else:
        # 5 GHz - try other channels
        for ch in [36, 48, 149]:
            if ch != current.channel:
                candidates.append(APConfig(
                    ap_id=current.ap_id,
                    channel=ch,
                    channel_width_MHz=current.channel_width_MHz,
                    tx_power_dBm=current.tx_power_dBm
                ))
    
    # Power adjustment
    if current.tx_power_dBm < 25.0:
        candidates.append(APConfig(
            ap_id=current.ap_id,
            channel=current.channel,
            channel_width_MHz=current.channel_width_MHz,
            tx_power_dBm=min(25.0, current.tx_power_dBm + 2.0)
        ))
    
    return candidates


def replay_operational_plan(telemetry_file: str = 'data/telemetry_24hour.csv',
                           sample_interval_minutes: int = 30,
                           output_dir: str = 'data'):
    """
    Replay operational plan on 24-hour log
    
    Args:
        telemetry_file: Path to 24-hour telemetry CSV
        sample_interval_minutes: How often to evaluate changes (minutes)
        output_dir: Output directory for results
    """
    print("="*60)
    print("OPERATIONAL PLAN REPLAY ON 24-HOUR LOG")
    print("="*60)
    
    # Load telemetry
    print(f"\nLoading telemetry from: {telemetry_file}")
    df = load_telemetry_csv(telemetry_file)
    print(f"  Total rows: {len(df):,}")
    
    # Filter to AP telemetry
    df_ap = df[df['type'] == 'ap_telemetry'].copy()
    print(f"  AP telemetry rows: {len(df_ap):,}")
    
    # Initialize orchestrator
    orchestrator = create_orchestrator()
    world_model = create_world_model()
    monitoring = create_monitoring_system()
    
    # Get unique APs
    ap_ids = df_ap['ap_id'].unique()
    orchestrator.budget.set_total_aps(len(ap_ids))
    print(f"\n  APs found: {len(ap_ids)}")
    
    # Sample timestamps
    min_time = df_ap['timestamp_s'].min()
    max_time = df_ap['timestamp_s'].max()
    sample_interval_s = sample_interval_minutes * 60
    
    timestamps = np.arange(min_time, max_time, sample_interval_s)
    print(f"\n  Sampling interval: {sample_interval_minutes} minutes")
    print(f"  Evaluation points: {len(timestamps)}")
    
    # Track decisions
    decisions = []
    rollbacks = []
    ab_tests = []
    
    print(f"\n{'='*60}")
    print("PROCESSING OPERATIONAL PLAN")
    print(f"{'='*60}")
    
    # Process each timestamp
    for i, timestamp in enumerate(timestamps):
        if i % 10 == 0:
            progress = (i + 1) / len(timestamps) * 100
            print(f"\nProgress: {progress:.1f}% | Timestamp: {timestamp/3600:.2f} hours")
        
        # Process each AP
        for ap_id in ap_ids:
            # Get AP state
            ap_state = extract_ap_state_from_telemetry(df_ap, ap_id, timestamp)
            if ap_state is None:
                continue
            
            # Record metrics snapshot
            ap_row = df_ap[(df_ap['ap_id'] == ap_id) & 
                          (abs(df_ap['timestamp_s'] - timestamp) < 60)].iloc[0] if len(df_ap[(df_ap['ap_id'] == ap_id) & (abs(df_ap['timestamp_s'] - timestamp) < 60)]) > 0 else None
            
            if ap_row is not None:
                from src.rrm.monitoring import APMetricsSnapshot, ClientMetrics
                snapshot = APMetricsSnapshot(
                    ap_id=ap_id,
                    timestamp=datetime.fromtimestamp(timestamp),
                    p50_throughput_Mbps=50.0,  # Would compute from client data
                    p95_throughput_Mbps=80.0,
                    p50_retries=0.05,
                    p95_retries=float(ap_row.get('retries', 0.05)) if 'retries' in ap_row else 0.05,
                    p95_per=0.02,
                    channel_util_pct=ap_state.channel_util_pct,
                    num_clients=ap_state.num_associated_clients,
                    client_metrics=[],
                    detected_nonwifi_conf=ap_state.detected_nonwifi_conf,
                    psd_mean_dBm=ap_state.psd_mean_dBm
                )
                monitoring.record_snapshot(snapshot)
            
            # Check for rollback
            from src.rrm.rollback_system import APMetrics as RollbackMetrics
            rollback_metrics = RollbackMetrics(
                ap_id=ap_id,
                p95_retries=float(ap_row.get('retries', 0.05)) if ap_row is not None else 0.05,
                p95_retries_baseline=0.06,
                client_throughputs={},
                client_retries={},
                client_per={},
                detected_nonwifi_conf=ap_state.detected_nonwifi_conf,
                detected_nonwifi_conf_baseline=0.03,
                config_changes_last_12h=0
            )
            
            current_config_dict = {
                'channel': ap_state.current_config.channel,
                'channel_width_MHz': ap_state.current_config.channel_width_MHz,
                'tx_power_dBm': ap_state.current_config.tx_power_dBm
            }
            
            rollback_event = orchestrator.rollback.check_rollback(ap_id, rollback_metrics, current_config_dict)
            if rollback_event:
                rollbacks.append({
                    'timestamp': timestamp,
                    'ap_id': ap_id,
                    'trigger': rollback_event.trigger.value,
                    'reason': rollback_event.reason,
                    'previous_config': str(rollback_event.previous_config),
                    'current_config': str(rollback_event.current_config)
                })
                continue  # Skip change evaluation if rollback triggered
            
            # Generate candidate configs
            candidates = generate_candidate_configs(ap_state)
            
            # Evaluate each candidate
            for candidate in candidates[:2]:  # Limit to 2 candidates per AP per timestamp
                # Create world model prediction
                current_config_dict = {
                    'channel': ap_state.current_config.channel,
                    'channel_width_MHz': ap_state.current_config.channel_width_MHz,
                    'tx_power_dBm': ap_state.current_config.tx_power_dBm
                }
                candidate_dict = {
                    'channel': candidate.channel,
                    'channel_width_MHz': candidate.channel_width_MHz,
                    'tx_power_dBm': candidate.tx_power_dBm
                }
                
                ap_state_dict = {
                    'current_per': 0.02,
                    'current_retries': 0.05,
                    'current_throughput_Mbps': 50.0,
                    'detected_nonwifi_conf': ap_state.detected_nonwifi_conf
                }
                
                world_pred = world_model.predict(current_config_dict, candidate_dict, ap_state_dict)
                
                # Create classifier output
                classifier_output = ClassifierOutput(
                    predicted_class=ap_row.get('predicted_class', 'WiFi') if ap_row is not None else 'WiFi',
                    confidence=float(ap_row.get('prediction_confidence', 0.7)) if ap_row is not None else 0.7,
                    features={}
                )
                
                # Create change request
                change_id = f"change_{ap_id}_{int(timestamp)}_{candidate.channel}"
                request = ChangeRequest(
                    ap_id=ap_id,
                    candidate_config=candidate,
                    change_type=ChangeType.CHANNEL if candidate.channel != ap_state.current_config.channel else ChangeType.TX_POWER,
                    change_id=change_id,
                    reason=f"Replay evaluation at {timestamp/3600:.2f}h",
                    predicted_uplift_p50_pct=((world_pred.predicted_throughput_Mbps - 50.0) / 50.0 * 100) if world_pred.predicted_throughput_Mbps > 0 else 0.0,
                    predicted_p95_retries_increase_pp=(world_pred.predicted_retries - 0.05) * 100,
                    world_model_output=WorldModelPrediction(
                        predicted_per=world_pred.predicted_per,
                        predicted_retries=world_pred.predicted_retries,
                        predicted_throughput_Mbps=world_pred.predicted_throughput_Mbps,
                        r2=world_pred.r2,
                        mae=world_pred.mae,
                        prediction_confidence=world_pred.prediction_confidence,
                        training_mae=world_pred.training_mae
                    ),
                    classifier_output=classifier_output
                )
                
                # Process request
                response = orchestrator.process_change_request(request)
                
                # Record decision
                decisions.append({
                    'timestamp': timestamp,
                    'hour': int(timestamp / 3600),
                    'ap_id': ap_id,
                    'change_id': change_id,
                    'decision': response.decision.value,
                    'reason': response.reason,
                    'candidate_channel': candidate.channel,
                    'current_channel': ap_state.current_config.channel,
                    'detected_nonwifi_conf': ap_state.detected_nonwifi_conf,
                    'channel_util_pct': ap_state.channel_util_pct,
                    'num_clients': ap_state.num_associated_clients,
                    'predicted_uplift_pct': request.predicted_uplift_p50_pct,
                    'requires_ab': response.ab_test_id is not None
                })
                
                # If direct apply, commit
                if response.decision == ChangeDecision.APPLY_DIRECT:
                    orchestrator.commit_change(
                        change_id, ap_id, candidate, request.change_type
                    )
                
                # If A/B required, start test
                if response.ab_test_id:
                    ab_tests.append({
                        'timestamp': timestamp,
                        'ap_id': ap_id,
                        'ab_test_id': response.ab_test_id,
                        'change_id': change_id
                    })
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save decisions
    df_decisions = pd.DataFrame(decisions)
    decisions_file = output_path / 'operational_plan_decisions.csv'
    df_decisions.to_csv(decisions_file, index=False)
    print(f"\n✅ Decisions saved: {decisions_file}")
    print(f"   Total decisions: {len(decisions):,}")
    
    # Save rollbacks
    if rollbacks:
        df_rollbacks = pd.DataFrame(rollbacks)
        rollbacks_file = output_path / 'operational_plan_rollbacks.csv'
        df_rollbacks.to_csv(rollbacks_file, index=False)
        print(f"✅ Rollbacks saved: {rollbacks_file}")
        print(f"   Total rollbacks: {len(rollbacks):,}")
    
    # Save A/B tests
    if ab_tests:
        df_ab = pd.DataFrame(ab_tests)
        ab_file = output_path / 'operational_plan_ab_tests.csv'
        df_ab.to_csv(ab_file, index=False)
        print(f"✅ A/B tests saved: {ab_file}")
        print(f"   Total A/B tests: {len(ab_tests):,}")
    
    # Generate summary
    summary = {
        'total_evaluation_points': len(timestamps),
        'total_decisions': len(decisions),
        'total_rollbacks': len(rollbacks),
        'total_ab_tests': len(ab_tests),
        'decision_breakdown': df_decisions['decision'].value_counts().to_dict() if len(decisions) > 0 else {},
        'rollback_triggers': df_rollbacks['trigger'].value_counts().to_dict() if rollbacks else {},
        'aps_processed': len(ap_ids),
        'time_coverage_hours': (max_time - min_time) / 3600
    }
    
    summary_file = output_path / 'operational_plan_replay_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✅ Summary saved: {summary_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("REPLAY SUMMARY")
    print(f"{'='*60}")
    print(f"Evaluation points: {len(timestamps):,}")
    print(f"Total decisions: {len(decisions):,}")
    print(f"Total rollbacks: {len(rollbacks):,}")
    print(f"Total A/B tests: {len(ab_tests):,}")
    
    if len(decisions) > 0:
        print(f"\nDecision Breakdown:")
        for decision, count in df_decisions['decision'].value_counts().items():
            pct = count / len(decisions) * 100
            print(f"  {decision}: {count:,} ({pct:.1f}%)")
    
    if rollbacks:
        print(f"\nRollback Triggers:")
        for trigger, count in df_rollbacks['trigger'].value_counts().items():
            print(f"  {trigger}: {count}")
    
    print(f"\n{'='*60}")
    print("✅ REPLAY COMPLETE")
    print(f"{'='*60}")


def main():
    """Main replay function"""
    replay_operational_plan(
        telemetry_file='data/telemetry_24hour.csv',
        sample_interval_minutes=30,  # Evaluate every 30 minutes
        output_dir='data'
    )


if __name__ == "__main__":
    main()
