"""
Fast 24-hour telemetry log generator using time-scaled segments.

This script generates a realistic 24-hour telemetry log by:
1. Simulating short segments (120 seconds each) for different time periods
2. Scaling timestamps to cover full 24 hours
3. Varying client counts to create realistic diurnal patterns
4. Combining segments into a single continuous log
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import time
from simulator import RRMPlusSimulator


def get_client_count_for_hour(hour):
    """
    Return realistic client count for given hour with noise
    
    Pattern:
    - 0-6am: 50 clients (night)
    - 6-9am: 50→150 clients (morning rise)
    - 9am-5pm: 200 clients (work hours peak)
    - 5-8pm: 180 clients (evening)
    - 8-12am: 120→80 clients (night decline)
    
    Add Gaussian noise for realism
    """
    hour = hour % 24
    if 0 <= hour < 6:
        return max(30, int(50 + np.random.normal(0, 10)))
    elif 6 <= hour < 9:
        return max(50, int(50 + (hour - 6) * 50 / 3 + np.random.normal(0, 15)))
    elif 9 <= hour < 17:
        return max(150, int(200 + np.random.normal(0, 20)))
    elif 17 <= hour < 20:
        return max(100, int(200 - (hour - 17) * 20 / 3 + np.random.normal(0, 15)))
    elif 20 <= hour < 24:
        return max(50, int(120 - (hour - 20) * 40 / 4 + np.random.normal(0, 10)))
    return 100


def simulate_fast_segment(hour_start, hour_end, num_clients, segment_num):
    """
    Simulate a short segment and scale timestamps
    
    Steps:
    1. Create RRMPlusSimulator with 120s duration, 0.2s sample_interval
    2. Run simulation → saves to temp CSV
    3. Load CSV and scale timestamps:
       - Calculate scale_factor = (hour_end - hour_start) * 3600 / 120
       - new_timestamp = old_timestamp * scale_factor + (hour_start * 3600)
    4. Delete temp CSV
    5. Return (DataFrame, elapsed_time)
    
    Args:
        hour_start: Starting hour (0-24)
        hour_end: Ending hour
        num_clients: Number of clients for this period
        segment_num: Segment identifier
    
    Returns:
        (DataFrame, elapsed_time_seconds)
    """
    print(f"\n{'='*60}")
    print(f"Segment {segment_num}: Hour {hour_start:.1f}-{hour_end:.1f}")
    print(f"  Clients: {num_clients}, APs: 6, Interferers: 8")
    print(f"{'='*60}")
    
    sim_duration = 120  # 2 minutes
    temp_csv = f"data/temp_seg_{segment_num:02d}.csv"
    
    sim = RRMPlusSimulator(
        duration_s=sim_duration,
        sample_interval_s=0.2,  # 200ms (faster than default 100ms)
        num_aps=6,
        num_clients=num_clients,
        num_interferers=8,
        output_csv=temp_csv
    )
    
    start_time = time.time()
    sim.run()
    elapsed = time.time() - start_time
    
    # Load and scale
    df = pd.read_csv(temp_csv)
    actual_duration_hours = hour_end - hour_start
    scale_factor = (actual_duration_hours * 3600) / sim_duration
    df['timestamp_s'] = df['timestamp_s'] * scale_factor + (hour_start * 3600)
    
    # Cleanup
    Path(temp_csv).unlink(missing_ok=True)
    
    print(f"  ✓ Completed in {elapsed:.1f}s")
    return df, elapsed


def main():
    """Generate complete 24-hour log"""
    
    print("="*60)
    print("FAST 24-HOUR LOG GENERATOR")
    print("="*60)
    
    # Define 10 segments covering 24 hours
    segments = [
        (0, 3, "Late night"),
        (3, 6, "Early morning"),
        (6, 8, "Morning rise"),
        (8, 10, "Morning peak"),
        (10, 13, "Midday"),
        (13, 15, "Early afternoon"),
        (15, 17, "Late afternoon"),
        (17, 19, "Evening peak"),
        (19, 21, "Evening decline"),
        (21, 24, "Night")
    ]
    
    all_segments = []
    total_start = time.time()
    
    # Generate each segment
    for i, (h_start, h_end, desc) in enumerate(segments):
        hour_mid = (h_start + h_end) / 2
        num_clients = get_client_count_for_hour(hour_mid)
        
        print(f"\n[{desc}]")
        df_seg, seg_time = simulate_fast_segment(
            hour_start=h_start,
            hour_end=h_end,
            num_clients=num_clients,
            segment_num=i
        )
        
        all_segments.append(df_seg)
        
        # Progress tracking
        progress = (i + 1) / len(segments) * 100
        elapsed = time.time() - total_start
        eta = elapsed / (i + 1) * (len(segments) - i - 1)
        
        print(f"\n{'='*60}")
        print(f"Progress: {progress:.1f}% | Elapsed: {elapsed/60:.1f}min | ETA: {eta/60:.1f}min")
        print(f"{'='*60}")
    
    # Combine and sort
    print(f"\nCombining segments...")
    df_24h = pd.concat(all_segments, ignore_index=True)
    df_24h = df_24h.sort_values('timestamp_s').reset_index(drop=True)
    
    # Save
    output_path = Path('data/telemetry_24hour.csv')
    output_path.parent.mkdir(exist_ok=True)
    df_24h.to_csv(output_path, index=False)
    
    total_time = time.time() - total_start
    
    # Summary statistics
    print(f"\n{'='*60}")
    print("✅ 24-HOUR LOG GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"\nOutput: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"\nDataset Statistics:")
    print(f"  Total rows: {len(df_24h):,}")
    print(f"  AP telemetry: {len(df_24h[df_24h['type']=='ap_telemetry']):,}")
    print(f"  Client measurements: {len(df_24h[df_24h['type']=='client_measurement']):,}")
    print(f"\nTime Coverage:")
    print(f"  Start: {df_24h['timestamp_s'].min()/3600:.2f} hours")
    print(f"  End: {df_24h['timestamp_s'].max()/3600:.2f} hours")
    print(f"  Duration: {(df_24h['timestamp_s'].max() - df_24h['timestamp_s'].min())/3600:.2f} hours")
    
    # Show diurnal pattern
    df_ap = df_24h[df_24h['type'] == 'ap_telemetry']
    if len(df_ap) > 0:
        df_ap['hour'] = (df_ap['timestamp_s'] / 3600).astype(int)
        print(f"\nDiurnal Pattern (Avg Clients per Hour):")
        hourly_clients = df_ap.groupby('hour')['num_associated_clients'].mean()
        for hour in range(24):
            if hour in hourly_clients.index:
                count = hourly_clients[hour]
                bar = '█' * int(count / 10)
                print(f"  {hour:02d}:00 | {bar} {count:.0f}")
    
    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()

