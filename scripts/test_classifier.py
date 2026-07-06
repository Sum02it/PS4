"""
Test the trained WiFi/Non-WiFi classifier on new telemetry data.

Loads the trained model and applies it to telemetry logs to generate
predictions and statistics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from utils import load_telemetry_csv


def load_model():
    """Load trained classifier and scaler"""
    model_path = Path('models/wifi_classifier.pkl')
    scaler_path = Path('models/feature_scaler.pkl')
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    print(f"✅ Loaded model from: {model_path}")
    print(f"✅ Loaded scaler from: {scaler_path}")
    
    return clf, scaler


def extract_features(df):
    """Extract feature columns from telemetry DataFrame"""
    
    feature_cols = [
        'feature_bw_90_mhz',
        'feature_bw_50_mhz',
        'feature_fwhm_mhz',
        'feature_snr_db',
        'feature_energy_normalized',
        'feature_peak_to_median',
        'feature_noise_floor_dbm',
        'feature_entropy',
        'feature_kurtosis',
        'feature_skewness',
        'feature_spectral_slope',
        'feature_spectral_rolloff_mhz',
        'feature_centroid_variance',
        'feature_fwhm_stability_cv',
        'feature_energy_variance',
        'feature_peak_frequency_mhz',
        'feature_centroid_frequency_mhz'
    ]
    
    # Filter to AP telemetry only
    df_ap = df[df['type'] == 'ap_telemetry'].copy()
    
    # Check for missing features
    missing_cols = [col for col in feature_cols if col not in df_ap.columns]
    if missing_cols:
        print(f"⚠️  Warning: Missing feature columns: {missing_cols}")
        return None, None
    
    # Extract features
    df_features = df_ap[feature_cols].copy()
    
    # Remove rows with any NaN
    valid_mask = ~df_features.isna().any(axis=1)
    df_valid = df_ap[valid_mask].copy()
    X = df_features[valid_mask].values
    
    print(f"  Total AP telemetry rows: {len(df_ap)}")
    print(f"  Valid rows (no missing features): {len(df_valid)}")
    
    return X, df_valid


def predict_and_analyze(clf, scaler, X, df_valid, multiclass_mode=False):
    """Make predictions and generate statistics"""

    # Scale features
    X_scaled = scaler.transform(X)

    # Predict
    predictions = clf.predict(X_scaled)
    probabilities = clf.predict_proba(X_scaled)

    # Add predictions to DataFrame
    df_valid['predicted_class'] = predictions
    df_valid['prediction_confidence'] = np.max(probabilities, axis=1)

    # Statistics
    print(f"\n{'='*60}")
    print(f"{'MULTI-CLASS' if multiclass_mode else 'BINARY'} PREDICTION STATISTICS")
    print(f"{'='*60}")

    print(f"\nClass Distribution:")
    class_counts = pd.Series(predictions).value_counts()
    for cls, count in class_counts.items():
        pct = count / len(predictions) * 100
        print(f"  {cls}: {count:,} ({pct:.1f}%)")
    
    print(f"\nConfidence Statistics:")
    print(f"  Mean: {df_valid['prediction_confidence'].mean():.3f}")
    print(f"  Median: {df_valid['prediction_confidence'].median():.3f}")
    print(f"  Min: {df_valid['prediction_confidence'].min():.3f}")
    print(f"  Max: {df_valid['prediction_confidence'].max():.3f}")
    
    print(f"\nHigh Confidence Predictions (>0.8):")
    high_conf = df_valid[df_valid['prediction_confidence'] > 0.8]
    print(f"  Count: {len(high_conf):,} ({len(high_conf)/len(df_valid)*100:.1f}%)")
    if len(high_conf) > 0:
        print(f"  Class distribution:")
        high_conf_counts = high_conf['predicted_class'].value_counts()
        for cls, count in high_conf_counts.items():
            print(f"    {cls}: {count:,}")
    
    print(f"\nLow Confidence Predictions (<0.6):")
    low_conf = df_valid[df_valid['prediction_confidence'] < 0.6]
    print(f"  Count: {len(low_conf):,} ({len(low_conf)/len(df_valid)*100:.1f}%)")
    
    # Time-based analysis
    if 'timestamp_s' in df_valid.columns:
        df_valid['hour'] = (df_valid['timestamp_s'] / 3600).astype(int)
        print(f"\nHourly Prediction Distribution:")
        hourly = df_valid.groupby('hour')['predicted_class'].value_counts().unstack(fill_value=0)
        if 'WiFi' in hourly.columns:
            print(f"  Hour | WiFi   | Non-WiFi")
            print(f"  {'-'*25}")
            for hour in range(24):
                if hour in hourly.index:
                    wifi_count = hourly.loc[hour, 'WiFi'] if 'WiFi' in hourly.columns else 0
                    nonwifi_count = hourly.loc[hour, 'Non-WiFi'] if 'Non-WiFi' in hourly.columns else 0
                    print(f"  {hour:02d}   | {wifi_count:6d} | {nonwifi_count:8d}")
    
    return df_valid


def main():
    """Main testing pipeline"""
    
    print("="*60)
    print("CLASSIFIER TESTING")
    print("="*60)
    
    # Load model
    clf, scaler = load_model()
    
    # Load telemetry data
    telemetry_path = Path('data/telemetry_24hour.csv')
    if not telemetry_path.exists():
        print(f"⚠️  Warning: {telemetry_path} not found, trying data/telemetry.csv")
        telemetry_path = Path('data/telemetry.csv')
    
    if not telemetry_path.exists():
        print(f"❌ Error: No telemetry file found")
        return
    
    print(f"\nLoading telemetry from: {telemetry_path}")
    df = load_telemetry_csv(telemetry_path)
    
    # Extract features
    X, df_valid = extract_features(df)
    if X is None:
        print("❌ Error: Could not extract features")
        return
    
    # Predict and analyze
    df_results = predict_and_analyze(clf, scaler, X, df_valid)
    
    # Save results
    output_path = Path('data/telemetry_with_predictions.csv')
    df_results.to_csv(output_path, index=False)
    print(f"\n✅ Results saved to: {output_path}")
    
    print(f"\n{'='*60}")
    print("✅ TESTING COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
