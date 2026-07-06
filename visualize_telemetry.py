"""
Visualization script for RRM-Plus telemetry data.
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Configuration
TELEMETRY_FILE = "data/telemetry.csv"
OUTPUT_DIR = "visualizations"
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# Set style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('default')
figsize = (14, 8)

def load_data(file_path):
    """Load telemetry data with proper data types."""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Convert numeric columns
    numeric_cols = ['timestamp_s', 'channel', 'channel_width_MHz', 'num_associated_clients',
                   'psd_mean_dBm', 'psd_var_dB2', 'detected_nonwifi_conf', 'channel_util_pct',
                   'sensing_airtime_frac', 'noise_floor_dBm', 'rssi_dBm', 'snr_dB', 'mcs',
                   'per', 'retries', 'throughput_Mbps', 'mpdus_sent_1min', 'uplink_downlink_asymmetry_dB']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Loaded {len(df):,} rows")
    print(f"AP telemetry: {len(df[df['type'] == 'ap_telemetry']):,} rows")
    print(f"Client measurements: {len(df[df['type'] == 'client_measurement']):,} rows")
    return df

def plot_time_series_metrics(df):
    """Plot time series of key metrics."""
    print("\nGenerating time series plots...")
    
    # Client metrics over time
    client_df = df[df['type'] == 'client_measurement'].copy()
    client_df = client_df.sort_values('timestamp_s')
    
    # Sample data for faster plotting (every 10th point)
    client_sample = client_df.iloc[::10].copy()
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Client Performance Metrics Over Time', fontsize=16, fontweight='bold')
    
    # RSSI over time
    ax = axes[0, 0]
    ax.scatter(client_sample['timestamp_s'], client_sample['rssi_dBm'], 
               alpha=0.3, s=1, c='blue')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('RSSI (dBm)')
    ax.set_title('RSSI Over Time')
    ax.grid(True, alpha=0.3)
    
    # SNR over time
    ax = axes[0, 1]
    ax.scatter(client_sample['timestamp_s'], client_sample['snr_dB'], 
               alpha=0.3, s=1, c='green')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('SNR Over Time')
    ax.grid(True, alpha=0.3)
    
    # Throughput over time
    ax = axes[1, 0]
    ax.scatter(client_sample['timestamp_s'], client_sample['throughput_Mbps'], 
               alpha=0.3, s=1, c='orange')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Throughput (Mbps)')
    ax.set_title('Throughput Over Time')
    ax.grid(True, alpha=0.3)
    
    # PER over time
    ax = axes[1, 1]
    ax.scatter(client_sample['timestamp_s'], client_sample['per'], 
               alpha=0.3, s=1, c='red')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('PER')
    ax.set_title('Packet Error Rate Over Time')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/client_time_series.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/client_time_series.png")
    plt.close()

def plot_ap_metrics(df):
    """Plot AP-specific metrics."""
    print("\nGenerating AP metrics plots...")
    
    ap_df = df[df['type'] == 'ap_telemetry'].copy()
    ap_df = ap_df.sort_values('timestamp_s')
    
    # Sample for faster plotting
    ap_sample = ap_df.iloc[::10].copy()
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Access Point Metrics Over Time', fontsize=16, fontweight='bold')
    
    # Channel utilization per AP
    ax = axes[0, 0]
    for ap_id in ap_sample['ap_id'].unique():
        ap_data = ap_sample[ap_sample['ap_id'] == ap_id]
        ax.plot(ap_data['timestamp_s'], ap_data['channel_util_pct'], 
                label=ap_id, alpha=0.7, linewidth=1)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Channel Utilization (%)')
    ax.set_title('Channel Utilization by AP')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Detection score per AP
    ax = axes[0, 1]
    for ap_id in ap_sample['ap_id'].unique():
        ap_data = ap_sample[ap_sample['ap_id'] == ap_id]
        ax.plot(ap_data['timestamp_s'], ap_data['detected_nonwifi_conf'], 
                label=ap_id, alpha=0.7, linewidth=1)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Detection Score')
    ax.set_title('Non-WiFi Interference Detection by AP')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # PSD mean per AP
    ax = axes[1, 0]
    for ap_id in ap_sample['ap_id'].unique():
        ap_data = ap_sample[ap_sample['ap_id'] == ap_id]
        ax.plot(ap_data['timestamp_s'], ap_data['psd_mean_dBm'], 
                label=ap_id, alpha=0.7, linewidth=1)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('PSD Mean (dBm)')
    ax.set_title('Power Spectral Density Mean by AP')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Number of associated clients per AP
    ax = axes[1, 1]
    for ap_id in ap_sample['ap_id'].unique():
        ap_data = ap_sample[ap_sample['ap_id'] == ap_id]
        ax.plot(ap_data['timestamp_s'], ap_data['num_associated_clients'], 
                label=ap_id, alpha=0.7, linewidth=1)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Number of Associated Clients')
    ax.set_title('Associated Clients per AP')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/ap_metrics.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/ap_metrics.png")
    plt.close()

def plot_distributions(df):
    """Plot distribution of key metrics."""
    print("\nGenerating distribution plots...")
    
    client_df = df[df['type'] == 'client_measurement'].copy()
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Distribution of Client Performance Metrics', fontsize=16, fontweight='bold')
    
    # RSSI distribution
    ax = axes[0, 0]
    rssi_data = client_df['rssi_dBm'].dropna()
    ax.hist(rssi_data, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(rssi_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {rssi_data.mean():.2f} dBm')
    ax.set_xlabel('RSSI (dBm)')
    ax.set_ylabel('Frequency')
    ax.set_title('RSSI Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # SNR distribution
    ax = axes[0, 1]
    snr_data = client_df['snr_dB'].dropna()
    ax.hist(snr_data, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax.axvline(snr_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {snr_data.mean():.2f} dB')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Frequency')
    ax.set_title('SNR Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Throughput distribution
    ax = axes[1, 0]
    throughput_data = client_df['throughput_Mbps'].dropna()
    ax.hist(throughput_data, bins=50, alpha=0.7, color='orange', edgecolor='black')
    ax.axvline(throughput_data.mean(), color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {throughput_data.mean():.2f} Mbps')
    ax.set_xlabel('Throughput (Mbps)')
    ax.set_ylabel('Frequency')
    ax.set_title('Throughput Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # PER distribution
    ax = axes[1, 1]
    per_data = client_df['per'].dropna()
    ax.hist(per_data, bins=50, alpha=0.7, color='red', edgecolor='black')
    ax.axvline(per_data.mean(), color='blue', linestyle='--', linewidth=2, 
               label=f'Mean: {per_data.mean():.4f}')
    ax.set_xlabel('PER')
    ax.set_ylabel('Frequency')
    ax.set_title('Packet Error Rate Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/distributions.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/distributions.png")
    plt.close()

def plot_correlation_heatmap(df):
    """Plot correlation heatmap of key metrics."""
    print("\nGenerating correlation heatmap...")
    
    client_df = df[df['type'] == 'client_measurement'].copy()
    
    # Select numeric columns for correlation
    corr_cols = ['rssi_dBm', 'snr_dB', 'mcs', 'per', 'retries', 'throughput_Mbps']
    corr_data = client_df[corr_cols].dropna()
    
    if len(corr_data) > 0:
        correlation_matrix = corr_data.corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        
        # Add text annotations
        for i in range(len(correlation_matrix.columns)):
            for j in range(len(correlation_matrix.columns)):
                text = ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_xticks(range(len(correlation_matrix.columns)))
        ax.set_yticks(range(len(correlation_matrix.columns)))
        ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha='right')
        ax.set_yticklabels(correlation_matrix.columns)
        ax.set_title('Correlation Matrix: Client Performance Metrics', fontsize=14, fontweight='bold')
        
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {OUTPUT_DIR}/correlation_heatmap.png")
        plt.close()

def plot_mcs_vs_throughput(df):
    """Plot MCS vs Throughput relationship."""
    print("\nGenerating MCS vs Throughput plot...")
    
    client_df = df[df['type'] == 'client_measurement'].copy()
    client_df = client_df.dropna(subset=['mcs', 'throughput_Mbps'])
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Box plot for each MCS level
    mcs_levels = sorted(client_df['mcs'].unique())
    data_to_plot = [client_df[client_df['mcs'] == mcs]['throughput_Mbps'].values for mcs in mcs_levels]
    
    bp = ax.boxplot(data_to_plot, tick_labels=mcs_levels, patch_artist=True)
    
    # Color the boxes
    colors = plt.cm.viridis(np.linspace(0, 1, len(bp['boxes'])))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xlabel('MCS Level', fontsize=12)
    ax.set_ylabel('Throughput (Mbps)', fontsize=12)
    ax.set_title('Throughput Distribution by MCS Level', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/mcs_vs_throughput.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/mcs_vs_throughput.png")
    plt.close()

def plot_summary_stats(df):
    """Generate summary statistics table."""
    print("\nGenerating summary statistics...")
    
    client_df = df[df['type'] == 'client_measurement'].copy()
    ap_df = df[df['type'] == 'ap_telemetry'].copy()
    
    summary_stats = {
        'Metric': [],
        'Mean': [],
        'Std': [],
        'Min': [],
        'Max': []
    }
    
    client_metrics = ['rssi_dBm', 'snr_dB', 'throughput_Mbps', 'per', 'mcs']
    ap_metrics = ['channel_util_pct', 'detected_nonwifi_conf', 'psd_mean_dBm']
    
    for metric in client_metrics:
        if metric in client_df.columns:
            data = client_df[metric].dropna()
            if len(data) > 0:
                summary_stats['Metric'].append(f"Client {metric}")
                summary_stats['Mean'].append(f"{data.mean():.4f}")
                summary_stats['Std'].append(f"{data.std():.4f}")
                summary_stats['Min'].append(f"{data.min():.4f}")
                summary_stats['Max'].append(f"{data.max():.4f}")
    
    for metric in ap_metrics:
        if metric in ap_df.columns:
            data = ap_df[metric].dropna()
            if len(data) > 0:
                summary_stats['Metric'].append(f"AP {metric}")
                summary_stats['Mean'].append(f"{data.mean():.4f}")
                summary_stats['Std'].append(f"{data.std():.4f}")
                summary_stats['Min'].append(f"{data.min():.4f}")
                summary_stats['Max'].append(f"{data.max():.4f}")
    
    summary_df = pd.DataFrame(summary_stats)
    
    # Save as CSV
    summary_df.to_csv(f'{OUTPUT_DIR}/summary_statistics.csv', index=False)
    print(f"  Saved: {OUTPUT_DIR}/summary_statistics.csv")
    
    # Create a visual table
    fig, ax = plt.subplots(figsize=(12, len(summary_df) * 0.5 + 1))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns,
                    cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the header
    for i in range(len(summary_df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.title('Summary Statistics', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(f'{OUTPUT_DIR}/summary_statistics.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/summary_statistics.png")
    plt.close()

def main():
    """Main function to generate all visualizations."""
    print("=" * 60)
    print("RRM-Plus Telemetry Data Visualization")
    print("=" * 60)
    
    # Load data
    df = load_data(TELEMETRY_FILE)
    
    # Generate all plots
    plot_time_series_metrics(df)
    plot_ap_metrics(df)
    plot_distributions(df)
    plot_correlation_heatmap(df)
    plot_mcs_vs_throughput(df)
    plot_summary_stats(df)
    
    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {OUTPUT_DIR}/")
    print("=" * 60)

if __name__ == "__main__":
    main()

