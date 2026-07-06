"""
Analyze classifier predictions on the 24-hour telemetry log.

Creates comprehensive analysis and visualizations of the predictions.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from utils import load_telemetry_csv


def load_predictions(filepath='data/telemetry_with_predictions.csv'):
    """Load predictions data"""
    print(f"Loading predictions from: {filepath}")
    df = load_telemetry_csv(filepath)
    print(f"  Loaded {len(df):,} rows")
    return df


def generate_summary_statistics(df):
    """Generate summary statistics"""
    
    print("\n" + "="*60)
    print("PREDICTION SUMMARY STATISTICS")
    print("="*60)
    
    # Overall statistics
    print(f"\nOverall Statistics:")
    print(f"  Total predictions: {len(df):,}")
    print(f"  Mean confidence: {df['prediction_confidence'].mean():.3f}")
    print(f"  Median confidence: {df['prediction_confidence'].median():.3f}")
    print(f"  Std confidence: {df['prediction_confidence'].std():.3f}")
    
    # Class distribution
    print(f"\nClass Distribution:")
    class_counts = df['predicted_class'].value_counts()
    for cls, count in class_counts.items():
        pct = count / len(df) * 100
        print(f"  {cls}: {count:,} ({pct:.1f}%)")
    
    # Confidence statistics by class
    print(f"\nConfidence by Class:")
    for cls in df['predicted_class'].unique():
        cls_df = df[df['predicted_class'] == cls]
        print(f"  {cls}:")
        print(f"    Mean: {cls_df['prediction_confidence'].mean():.3f}")
        print(f"    Median: {cls_df['prediction_confidence'].median():.3f}")
        print(f"    Min: {cls_df['prediction_confidence'].min():.3f}")
        print(f"    Max: {cls_df['prediction_confidence'].max():.3f}")
    
    # High/low confidence
    high_conf = df[df['prediction_confidence'] > 0.8]
    low_conf = df[df['prediction_confidence'] < 0.6]
    
    print(f"\nConfidence Levels:")
    print(f"  High confidence (>0.8): {len(high_conf):,} ({len(high_conf)/len(df)*100:.1f}%)")
    print(f"  Medium confidence (0.6-0.8): {len(df[(df['prediction_confidence'] >= 0.6) & (df['prediction_confidence'] <= 0.8)]):,}")
    print(f"  Low confidence (<0.6): {len(low_conf):,} ({len(low_conf)/len(df)*100:.1f}%)")
    
    return {
        'total': len(df),
        'mean_confidence': df['prediction_confidence'].mean(),
        'class_distribution': class_counts.to_dict(),
        'high_confidence_count': len(high_conf),
        'low_confidence_count': len(low_conf)
    }


def plot_prediction_distribution(df, output_dir='visualizations'):
    """Plot prediction distribution over time"""
    
    # Convert timestamp to hours
    df['hour'] = (df['timestamp_s'] / 3600).astype(int)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Hourly prediction distribution
    ax = axes[0, 0]
    hourly = df.groupby(['hour', 'predicted_class']).size().unstack(fill_value=0)
    if 'WiFi' in hourly.columns and 'Non-WiFi' in hourly.columns:
        hourly.plot(kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'])
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Number of Predictions')
    ax.set_title('Predictions by Hour of Day')
    ax.legend(title='Class')
    ax.grid(True, alpha=0.3)
    
    # 2. Confidence distribution
    ax = axes[0, 1]
    df['prediction_confidence'].hist(bins=50, ax=ax, edgecolor='black', alpha=0.7)
    ax.axvline(df['prediction_confidence'].mean(), color='red', linestyle='--', 
                label=f'Mean: {df["prediction_confidence"].mean():.3f}')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Confidence Score Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Confidence by class
    ax = axes[1, 0]
    df.boxplot(column='prediction_confidence', by='predicted_class', ax=ax)
    ax.set_xlabel('Predicted Class')
    ax.set_ylabel('Confidence Score')
    ax.set_title('Confidence by Predicted Class')
    ax.grid(True, alpha=0.3)
    plt.suptitle('')  # Remove default title
    
    # 4. Hourly average confidence
    ax = axes[1, 1]
    hourly_conf = df.groupby('hour')['prediction_confidence'].mean()
    hourly_conf.plot(kind='line', ax=ax, marker='o', color='purple')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Mean Confidence')
    ax.set_title('Average Confidence by Hour')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'prediction_analysis.png'
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Saved prediction analysis plot: {output_path}")
    plt.close()


def plot_feature_comparison(df, output_dir='visualizations'):
    """Compare features between WiFi and Non-WiFi predictions"""
    
    # Select key features for comparison
    feature_cols = [
        'feature_fwhm_mhz',
        'feature_kurtosis',
        'feature_entropy',
        'feature_centroid_variance',
        'feature_peak_to_median'
    ]
    
    # Filter to available features
    available_features = [f for f in feature_cols if f in df.columns]
    
    if len(available_features) == 0:
        print("⚠️  No features available for comparison")
        return
    
    n_features = len(available_features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feature in enumerate(available_features):
        ax = axes[idx]
        
        # Box plot by class
        df.boxplot(column=feature, by='predicted_class', ax=ax)
        ax.set_xlabel('Predicted Class')
        ax.set_ylabel(feature.replace('feature_', '').replace('_', ' ').title())
        ax.set_title(f'{feature.replace("feature_", "").replace("_", " ").title()} by Class')
        ax.grid(True, alpha=0.3)
        plt.suptitle('')  # Remove default title
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'feature_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved feature comparison plot: {output_path}")
    plt.close()


def save_detailed_report(df, stats, output_path='data/prediction_report.txt'):
    """Save detailed text report"""
    
    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("CLASSIFIER PREDICTION ANALYSIS REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: 24-Hour Telemetry Log\n\n")
        
        f.write("SUMMARY STATISTICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Total Predictions: {stats['total']:,}\n")
        f.write(f"Mean Confidence: {stats['mean_confidence']:.3f}\n")
        f.write(f"High Confidence Predictions: {stats['high_confidence_count']:,}\n")
        f.write(f"Low Confidence Predictions: {stats['low_confidence_count']:,}\n\n")
        
        f.write("CLASS DISTRIBUTION\n")
        f.write("-"*60 + "\n")
        for cls, count in stats['class_distribution'].items():
            pct = count / stats['total'] * 100
            f.write(f"{cls}: {count:,} ({pct:.1f}%)\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*60 + "\n")
    
    print(f"✅ Saved detailed report: {output_path}")


def main():
    """Main analysis pipeline"""
    
    print("="*60)
    print("PREDICTION ANALYSIS")
    print("="*60)
    
    # Load data
    df = load_predictions()
    
    # Generate statistics
    stats = generate_summary_statistics(df)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    plot_prediction_distribution(df)
    plot_feature_comparison(df)
    
    # Save report
    save_detailed_report(df, stats)
    
    print("\n" + "="*60)
    print("✅ ANALYSIS COMPLETE")
    print("="*60)
    print("\nGenerated outputs:")
    print("  - visualizations/prediction_analysis.png")
    print("  - visualizations/feature_comparison.png")
    print("  - data/prediction_report.txt")


if __name__ == "__main__":
    main()

