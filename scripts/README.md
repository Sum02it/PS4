# RRM-Plus Scripts

This directory contains scripts for generating training data, training classifiers, and generating fast 24-hour logs.

## Scripts Overview

### 1. `generate_24h_fast.py`
Fast 24-hour telemetry log generator using time-scaled segments.

**Usage:**
```bash
python scripts/generate_24h_fast.py
```

**Output:**
- `data/telemetry_24hour.csv` - Complete 24-hour telemetry log (50-100 MB)
- Expected runtime: 15-20 minutes

**How it works:**
- Simulates 10 short segments (120 seconds each) for different time periods
- Scales timestamps to cover full 24 hours
- Varies client counts to create realistic diurnal patterns
- Combines segments into a single continuous log

### 2. `generate_training_data.py`
Generate labeled training data with controlled interference scenarios.

**Usage:**
```bash
python scripts/generate_training_data.py
```

**Output:**
- `data/training_data_combined.csv` - Labeled training dataset (~5 MB)
- Expected runtime: 8-10 minutes

**Scenarios generated:**
- Clean (no interference)
- WiFi_only
- Zigbee_only
- BLE_only
- WiFi_Zigbee
- WiFi_BLE
- Zigbee_BLE
- All_mixed

### 3. `train_classifier.py`
Train Random Forest classifier for WiFi/Non-WiFi interference classification.

**Prerequisites:**
- Must run `generate_training_data.py` first to create training data

**Usage:**
```bash
python scripts/train_classifier.py
```

**Outputs:**
- `models/wifi_classifier.pkl` - Trained classifier model
- `models/feature_scaler.pkl` - Feature scaler for preprocessing
- `models/classifier_metrics.txt` - Training metrics
- `visualizations/confusion_matrix.png` - Confusion matrix visualization
- `visualizations/feature_importance.png` - Feature importance plot

**Expected performance:**
- Accuracy: >85%
- Precision: >80%
- Recall: >80%
- F1-Score: >80%

### 4. `test_classifier.py`
Test the trained classifier on new telemetry data.

**Prerequisites:**
- Must run `train_classifier.py` first to create the model

**Usage:**
```bash
python scripts/test_classifier.py
```

**Output:**
- `data/telemetry_with_predictions.csv` - Telemetry with predictions added
- Console output with prediction statistics

### 5. `analyze_predictions.py`
Analyze classifier predictions and generate visualizations.

**Prerequisites:**
- Must run `test_classifier.py` first to generate predictions

**Usage:**
```bash
python scripts/analyze_predictions.py
```

**Outputs:**
- `visualizations/prediction_analysis.png` - Prediction distribution over time
- `visualizations/feature_comparison.png` - Feature differences between classes
- `data/prediction_report.txt` - Summary statistics report

## Complete Workflow

1. **Generate training data:**
   ```bash
   python scripts/generate_training_data.py
   ```

2. **Train classifier:**
   ```bash
   python scripts/train_classifier.py
   ```

3. **Generate 24-hour log:**
   ```bash
   python scripts/generate_24h_fast.py
   ```

4. **Test classifier on 24-hour log:**
   ```bash
   python scripts/test_classifier.py
   ```

5. **Analyze predictions:**
   ```bash
   python scripts/analyze_predictions.py
   ```

## Dependencies

All scripts require:
- pandas
- numpy
- scikit-learn
- joblib
- matplotlib
- seaborn
- simpy

Install with:
```bash
pip install scikit-learn joblib psutil seaborn matplotlib pandas numpy simpy
```

## Notes

- The 24-hour generator uses time scaling to create realistic logs quickly
- Training data generation creates controlled scenarios for supervised learning
- The classifier uses 17 spectral features extracted from PSD measurements
- All scripts create necessary directories automatically

