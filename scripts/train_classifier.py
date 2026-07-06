"""
Train Random Forest classifier for WiFi/Non-WiFi interference classification.

Uses 17 spectral features extracted from PSD measurements to distinguish
between WiFi interference (including clean, WiFi+mixed) and Non-WiFi
interference (BLE, Zigbee, Microwave only).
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    precision_recall_fscore_support,
    accuracy_score
)
import joblib
import time


def load_training_data(filepath='data/training_data_combined.csv'):
    """Load and prepare training data"""
    print(f"\nLoading training data from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  Total samples: {len(df)}")
    print(f"  Classes: {df['ground_truth_label'].unique()}")
    return df


def prepare_features(df):
    """Extract feature columns and labels"""
    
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
    
    # Remove rows with missing features
    df_clean = df[feature_cols + ['ground_truth_label']].dropna()
    print(f"  Samples after cleaning: {len(df_clean)}")
    
    X = df_clean[feature_cols].values
    y = df_clean['ground_truth_label'].values
    
    return X, y, feature_cols


def create_multiclass_labels(y):
    """
    Convert fine-grained labels to technology-specific classes:

    WiFi-related:
    - 'Clean' -> 'WiFi'
    - 'WiFi_only' -> 'WiFi'
    - 'WiFi_Zigbee' -> 'WiFi_Zigbee'
    - 'WiFi_BLE' -> 'WiFi_BLE'
    - 'All_mixed' -> 'All_mixed'

    Specific Non-WiFi technologies:
    - 'Zigbee_only' -> 'Zigbee'
    - 'BLE_only' -> 'BLE'
    - 'Zigbee_BLE' -> 'Zigbee_BLE'
    """
    class_mapping = {
        # WiFi classes
        'Clean': 'WiFi',
        'WiFi_only': 'WiFi',
        'WiFi_Zigbee': 'WiFi_Zigbee',
        'WiFi_BLE': 'WiFi_BLE',
        'All_mixed': 'All_mixed',

        # Specific non-WiFi technologies
        'Zigbee_only': 'Zigbee',
        'BLE_only': 'BLE',
        'Zigbee_BLE': 'Zigbee_BLE'
    }

    multiclass_labels = []
    for label in y:
        multiclass_labels.append(class_mapping.get(label, 'Unknown'))

    return np.array(multiclass_labels)

def create_binary_labels(y):
    """
    Convert to binary WiFi/Non-WiFi (legacy function for backward compatibility)
    """
    multiclass = create_multiclass_labels(y)
    # Map all WiFi variants to WiFi, everything else to Non-WiFi
    binary_labels = ['WiFi' if 'WiFi' in label else 'Non-WiFi' for label in multiclass]
    return np.array(binary_labels)


def train_classifier(X_train, y_train):
    """Train Random Forest classifier"""
    
    print(f"\nTraining Random Forest...")
    print(f"  n_estimators: 100")
    print(f"  max_depth: 10")
    
    start_time = time.time()
    
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    clf.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"  Training time: {train_time:.2f}s")
    
    return clf, train_time


def evaluate_classifier(clf, X_test, y_test):
    """Evaluate classifier performance"""
    
    print(f"\nEvaluating classifier...")
    
    start_time = time.time()
    y_pred = clf.predict(X_test)
    pred_time = time.time() - start_time
    
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )
    
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1-Score: {f1:.3f}")
    print(f"  Prediction time: {pred_time*1000:.2f}ms for {len(y_test)} samples")
    
    print(f"\nClassification Report:")
    print(report)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'prediction_time_s': pred_time
    }, y_pred


def plot_confusion_matrix(cm, class_names):
    """Plot and save confusion matrix"""
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix - WiFi/Non-WiFi Classification')
    plt.tight_layout()
    
    output_path = Path('visualizations/confusion_matrix.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"\n✅ Confusion matrix saved: {output_path}")
    plt.close()


def plot_feature_importance(clf, feature_names):
    """Plot and save feature importance"""
    
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(importances)), importances[indices])
    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels([feature_names[i].replace('feature_', '') for i in indices])
    ax.set_xlabel('Importance')
    ax.set_title('Feature Importance - Random Forest')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    output_path = Path('visualizations/feature_importance.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"✅ Feature importance saved: {output_path}")
    plt.close()


def save_model_and_metrics(clf, scaler, metrics, train_time):
    """Save trained model and metrics"""
    
    output_dir = Path('models')
    output_dir.mkdir(exist_ok=True)
    
    # Save model
    joblib.dump(clf, output_dir / 'wifi_classifier.pkl')
    print(f"\n✅ Model saved: models/wifi_classifier.pkl")
    
    # Save scaler
    joblib.dump(scaler, output_dir / 'feature_scaler.pkl')
    print(f"✅ Scaler saved: models/feature_scaler.pkl")
    
    # Save metrics
    with open(output_dir / 'classifier_metrics.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("RANDOM FOREST CLASSIFIER METRICS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Accuracy: {metrics['accuracy']:.3f}\n")
        f.write(f"Precision: {metrics['precision']:.3f}\n")
        f.write(f"Recall: {metrics['recall']:.3f}\n")
        f.write(f"F1-Score: {metrics['f1_score']:.3f}\n\n")
        f.write(f"Training time: {train_time:.2f}s\n")
        f.write(f"Prediction time: {metrics['prediction_time_s']:.4f}s\n\n")
        f.write(metrics['classification_report'])
    
    print(f"✅ Metrics saved: models/classifier_metrics.txt")


def main():
    """Complete classifier training pipeline"""
    import argparse

    parser = argparse.ArgumentParser(description='Train wireless technology classifier')
    parser.add_argument('--mode', choices=['binary', 'multiclass'],
                       default='binary', help='Classification mode')
    parser.add_argument('--data', type=str, default='data/training_data_combined.csv',
                       help='Training data path')

    args = parser.parse_args()

    mode_title = "MULTI-CLASS" if args.mode == 'multiclass' else "BINARY"
    print("="*60)
    print(f"{mode_title} RANDOM FOREST CLASSIFIER TRAINING")
    print("="*60)

    # Load data
    df = load_training_data(args.data)

    # Prepare features
    X, y, feature_names = prepare_features(df)

    # Convert labels based on mode
    if args.mode == 'multiclass':
        y_labels = create_multiclass_labels(y)
        class_names = ['WiFi', 'Zigbee', 'BLE', 'Zigbee_BLE', 'WiFi_Zigbee', 'WiFi_BLE', 'All_mixed']
    else:
        y_labels = create_binary_labels(y)
        class_names = ['Non-WiFi', 'WiFi']

    print(f"\n{args.mode.title()} class distribution:")
    unique, counts = np.unique(y_labels, return_counts=True)
    total_samples = len(y_labels)
    for label, count in zip(unique, counts):
        pct = count / total_samples * 100
        print(f"  {label}: {count} ({pct:.1f}%)")

    # Train-test split with stratification
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_labels, test_size=0.2, random_state=42, stratify=y_labels
        )
    except ValueError:
        # Fallback if stratification fails (e.g., some classes have too few samples)
        print("⚠️  Warning: Stratification failed, using random split")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_labels, test_size=0.2, random_state=42
        )
    
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train
    clf, train_time = train_classifier(X_train_scaled, y_train)
    
    # Evaluate
    metrics, y_pred = evaluate_classifier(clf, X_test_scaled, y_test)
    
    # Cross-validation
    print(f"\nCross-validation (5-fold):")
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5, n_jobs=-1)
    print(f"  CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
    
    # Visualizations
    plot_confusion_matrix(metrics['confusion_matrix'], ['Non-WiFi', 'WiFi'])
    plot_feature_importance(clf, feature_names)
    
    # Save
    save_model_and_metrics(clf, scaler, metrics, train_time)
    
    print(f"\n{'='*60}")
    print("✅ TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Accuracy: {metrics['accuracy']:.1%}")
    print(f"Precision: {metrics['precision']:.1%}")
    print(f"Recall: {metrics['recall']:.1%}")
    print(f"F1-Score: {metrics['f1_score']:.1%}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
