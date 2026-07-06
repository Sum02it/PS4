#!/usr/bin/env python3
"""
Quick data analysis to estimate script runtime
"""
import pandas as pd
import os

def analyze_telemetry_data():
    """Analyze telemetry data size and structure"""
    file_path = 'data/telemetry_24hour.csv'
    
    if not os.path.exists(file_path):
        print(f"File {file_path} not found!")
        return
    
    # Get file size
    file_size = os.path.getsize(file_path)
    print(f"File size: {file_size / (1024*1024):.1f} MB")
    
    # Load and analyze
    print("\nLoading data...")
    df = pd.read_csv(file_path)
    
    print(f"Total rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    
    # Filter AP telemetry
    df_ap = df[df['type'] == 'ap_telemetry']
    print(f"AP telemetry rows: {len(df_ap):,}")
    
    # Get unique APs
    unique_aps = df['ap_id'].unique()
    print(f"Unique APs: {len(unique_aps)}")
    
    # Time analysis
    min_time = df['timestamp_s'].min()
    max_time = df['timestamp_s'].max()
    time_span = max_time - min_time
    print(f"Time span: {time_span:.0f} seconds ({time_span/3600:.1f} hours)")
    
    # Estimate script operations
    sample_interval_minutes = 30
    sample_interval_seconds = sample_interval_minutes * 60
    evaluation_points = int(time_span / sample_interval_seconds) + 1
    
    print(f"\nScript estimation:")
    print(f"Sample interval: {sample_interval_minutes} minutes")
    print(f"Evaluation points: {evaluation_points:,}")
    print(f"APs per evaluation: {len(unique_aps)}")
    print(f"Total AP evaluations: {evaluation_points * len(unique_aps):,}")
    
    # Assume ~2 candidate configs per AP evaluation
    total_candidate_evaluations = evaluation_points * len(unique_aps) * 2
    print(f"Total candidate evaluations: {total_candidate_evaluations:,}")
    
    return {
        'file_size_mb': file_size / (1024*1024),
        'total_rows': len(df),
        'ap_rows': len(df_ap),
        'num_aps': len(unique_aps),
        'time_span_hours': time_span/3600,
        'evaluation_points': evaluation_points,
        'total_candidate_evaluations': total_candidate_evaluations
    }

if __name__ == "__main__":
    stats = analyze_telemetry_data()
