"""
Generate labeled training data with controlled interference scenarios.

This script generates training data for different interference scenarios
to train the WiFi/Non-WiFi classifier.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from simulator import RRMPlusSimulator
from config import *


def generate_scenario_data(scenario_name, duration_s=60):
    """
    Generate training data for specific interference scenario
    
    Args:
        scenario_name: Label for this scenario
        duration_s: Simulation duration
        
    Returns:
        DataFrame with features and labels
    """
    print(f"\nGenerating scenario: {scenario_name}")
    print(f"  Duration: {duration_s}s")
    
    output_csv = f"data/training_{scenario_name}.csv"
    
    sim = RRMPlusSimulator(
        duration_s=duration_s,
        sample_interval_s=0.1,
        num_aps=6,
        num_clients=50,  # Fewer for faster generation
        num_interferers=0,  # Will be set by scenario
        interference_scenario=scenario_name,
        output_csv=output_csv
    )
    
    sim.run()
    
    # Load and label
    df = pd.read_csv(output_csv)
    df_ap = df[df['type'] == 'ap_telemetry'].copy()
    df_ap['ground_truth_label'] = scenario_name
    
    print(f"  Generated {len(df_ap)} samples")
    
    # Cleanup temp file
    Path(output_csv).unlink(missing_ok=True)
    
    return df_ap


def main():
    """Generate comprehensive training dataset"""
    
    print("="*60)
    print("TRAINING DATA GENERATION")
    print("="*60)
    
    scenarios = [
        'Clean',
        'WiFi_only',
        'Zigbee_only',
        'BLE_only',
        'WiFi_Zigbee',
        'WiFi_BLE',
        'Zigbee_BLE',
        'All_mixed'
    ]
    
    all_data = []
    
    for scenario_name in scenarios:
        try:
            df_scenario = generate_scenario_data(scenario_name, duration_s=60)
            all_data.append(df_scenario)
        except Exception as e:
            print(f"  ERROR in {scenario_name}: {e}")
            continue
    
    # Combine
    df_combined = pd.concat(all_data, ignore_index=True)
    
    # Save
    output_path = Path('data/training_data_combined.csv')
    output_path.parent.mkdir(exist_ok=True)
    df_combined.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"TRAINING DATA GENERATED")
    print(f"{'='*60}")
    print(f"Total samples: {len(df_combined)}")
    print(f"Output: {output_path}")
    print(f"\nClass distribution:")
    print(df_combined['ground_truth_label'].value_counts())
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

