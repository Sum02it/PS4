# RRM-Plus API Documentation

This document provides comprehensive API documentation for integrating with the RRM-Plus system.

## Table of Contents

1. [Telemetry API](#1-telemetry-api)
2. [Classifier API](#2-classifier-api)
3. [MAB State API](#3-mab-state-api)
4. [Airtime Monitor API](#4-airtime-monitor-api)
5. [Operational Plan Orchestrator API](#5-operational-plan-orchestrator-api)
6. [Simulator API](#6-simulator-api)
7. [Integration Examples](#7-integration-examples)

---

## 1. Telemetry API

### 1.1 Output Format

Telemetry data is output as CSV files with the following columns:

**AP Telemetry Columns:**
- `timestamp_s`: Measurement time in seconds
- `type`: Record type (`'ap_telemetry'` or `'client_measurement'`)
- `ap_id`: Access point identifier (e.g., `'ap[0]'`)
- `channel`: Current channel number
- `channel_width_MHz`: Channel width (20, 40, 80 MHz)
- `num_associated_clients`: Number of connected clients
- `psd_mean_dBm`: Mean power spectral density (dBm)
- `psd_var_dB2`: PSD variance (dB²)
- `detected_nonwifi_conf`: Non-WiFi detection confidence (0-1)
- `channel_util_pct`: Channel utilization percentage
- `sensing_airtime_frac`: Fraction of time spent sensing
- `sensing_airtime_current_60s`: Sensing airtime in last 60 seconds
- `sensing_airtime_budget`: Maximum allowed sensing airtime
- `sensing_over_budget`: Boolean flag if over budget
- `noise_floor_dBm`: Noise floor measurement
- `predicted_class`: Classifier prediction (`'WiFi'` or `'Non-WiFi'`)
- `prediction_confidence`: Classifier confidence (0-1)
- `mab_epsilon`: Current MAB epsilon value
- `mab_arm_channel`: Selected MAB channel
- `mab_arm_dwell_ms`: Selected MAB dwell time (ms)
- `feature_*`: 17 spectral features (see below)

**Client Measurement Columns:**
- `timestamp_s`: Measurement time
- `type`: `'client_measurement'`
- `ap_id`: Associated AP
- `channel`: AP channel
- `hashed_client_id`: Client identifier hash
- `rssi_dBm`: Received signal strength
- `snr_dB`: Signal-to-noise ratio
- `mcs`: Modulation and coding scheme
- `per`: Packet error rate
- `retries`: Number of retries
- `throughput_Mbps`: Current throughput
- `mpdus_sent_1min`: MPDUs sent in last minute
- `neighbor_ranked_list`: JSON string of neighbor APs

### 1.2 Spectral Features

The 17 spectral features extracted from PSD measurements:

1. `feature_bw_90_mhz`: 90% bandwidth (MHz)
2. `feature_bw_50_mhz`: 50% bandwidth (MHz)
3. `feature_fwhm_mhz`: Full width at half maximum (MHz)
4. `feature_snr_db`: Signal-to-noise ratio (dB)
5. `feature_energy_normalized`: Normalized energy
6. `feature_peak_to_median`: Peak-to-median ratio
7. `feature_noise_floor_dbm`: Noise floor (dBm)
8. `feature_entropy`: Spectral entropy
9. `feature_kurtosis`: Spectral kurtosis
10. `feature_skewness`: Spectral skewness
11. `feature_spectral_slope`: Spectral slope
12. `feature_spectral_rolloff_mhz`: Spectral rolloff frequency (MHz)
13. `feature_centroid_variance`: Centroid frequency variance
14. `feature_fwhm_stability_cv`: FWHM stability coefficient of variation
15. `feature_energy_variance`: Energy variance
16. `feature_peak_frequency_mhz`: Peak frequency (MHz)
17. `feature_centroid_frequency_mhz`: Centroid frequency (MHz)

### 1.3 Loading Telemetry

```python
from utils import load_telemetry_csv

# Load telemetry CSV
df = load_telemetry_csv('data/telemetry_24hour.csv')

# Filter by type
ap_telemetry = df[df['type'] == 'ap_telemetry']
client_measurements = df[df['type'] == 'client_measurement']

# Filter by AP
ap0_data = ap_telemetry[ap_telemetry['ap_id'] == 'ap[0]']

# Filter by time range
start_time = 3600  # 1 hour
end_time = 7200    # 2 hours
time_filtered = ap_telemetry[
    (ap_telemetry['timestamp_s'] >= start_time) &
    (ap_telemetry['timestamp_s'] < end_time)
]
```

---

## 2. Classifier API

### 2.1 Model Loading

```python
import joblib
import numpy as np

# Load trained classifier and scaler
classifier = joblib.load('models/wifi_classifier.pkl')
scaler = joblib.load('models/feature_scaler.pkl')
```

### 2.2 Feature Extraction

```python
from models.additional_radio import AdditionalRadio

# Extract features from PSD measurement
# (This is done internally by AdditionalRadio, but shown for reference)
def extract_features(psd: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """
    Extract 17 spectral features from PSD measurement
    
    Args:
        psd: Power spectral density array (dBm)
        freqs: Frequency array (MHz)
    
    Returns:
        Array of 17 features
    """
    # Feature extraction logic (implemented in AdditionalRadio._measure_psd)
    # Returns: [bw_90, bw_50, fwhm, snr, energy_norm, peak_to_median, ...]
    pass
```

### 2.3 Prediction

```python
# Extract features from PSD measurement
features = extract_features(psd, freqs)  # Shape: (17,)

# Scale features
features_scaled = scaler.transform([features])  # Shape: (1, 17)

# Predict class
prediction = classifier.predict(features_scaled)[0]  # 'WiFi' or 'Non-WiFi'

# Get confidence
probabilities = classifier.predict_proba(features_scaled)[0]
confidence = probabilities.max()  # Maximum probability

# Get class probabilities
wifi_prob = probabilities[classifier.classes_ == 'WiFi'][0]
nonwifi_prob = probabilities[classifier.classes_ == 'Non-WiFi'][0]
```

### 2.4 Batch Prediction

```python
# Predict on multiple samples
features_list = [extract_features(psd1, freqs1), 
                 extract_features(psd2, freqs2),
                 ...]

features_array = np.array(features_list)  # Shape: (N, 17)
features_scaled = scaler.transform(features_array)

predictions = classifier.predict(features_scaled)  # Shape: (N,)
confidences = classifier.predict_proba(features_scaled).max(axis=1)  # Shape: (N,)
```

---

## 3. MAB State API

### 3.1 Access MAB State

```python
from simulator import RRMPlusSimulator

# Run simulation
sim = RRMPlusSimulator(duration_s=60, num_aps=6, num_clients=50)
sim.run()

# Access MAB state for an AP
ap = sim.aps[0]
additional_radio = ap.additional_radio

# Get MAB parameters
arm_rewards = additional_radio.arm_rewards  # Dict: {(channel, dwell_ms): total_reward}
arm_counts = additional_radio.arm_counts   # Dict: {(channel, dwell_ms): count}
epsilon = additional_radio.epsilon         # Current exploration rate
```

### 3.2 Query Best Arm

```python
# Calculate average rewards
avg_rewards = {
    arm: (arm_rewards[arm] / arm_counts[arm] if arm_counts[arm] > 0 else 0)
    for arm in arm_rewards
}

# Find best arm
best_arm = max(avg_rewards.items(), key=lambda kv: kv[1])[0]
best_channel, best_dwell_ms = best_arm
best_reward = avg_rewards[best_arm]

print(f"Best arm: Channel {best_channel}, Dwell {best_dwell_ms}ms, Reward {best_reward:.3f}")
```

### 3.3 Get Arm Statistics

```python
# Get statistics for all arms
for arm, count in arm_counts.items():
    channel, dwell_ms = arm
    reward = arm_rewards.get(arm, 0)
    avg_reward = reward / count if count > 0 else 0
    
    print(f"Channel {channel}, Dwell {dwell_ms}ms: "
          f"Count={count}, Total Reward={reward:.3f}, Avg Reward={avg_reward:.3f}")
```

---

## 4. Airtime Monitor API

### 4.1 Check Budget Status

```python
from models.additional_radio import AdditionalRadio

# Access airtime monitor
additional_radio = ap.additional_radio
airtime_monitor = additional_radio.airtime_monitor

# Get current utilization
current_time = sim.env.now
current_util = airtime_monitor.get_current_utilization(current_time)

# Check if over budget
is_over = airtime_monitor.is_over_budget(current_time)
budget = airtime_monitor.budget_frac  # e.g., 0.02 (2%)

print(f"Current utilization: {current_util:.3f} ({current_util*100:.1f}%)")
print(f"Budget: {budget:.3f} ({budget*100:.1f}%)")
print(f"Over budget: {is_over}")
```

### 4.2 Get Statistics

```python
# Get total sensing time
total_sensing = sum(
    interval['duration'] 
    for interval in airtime_monitor.sensing_intervals
)

# Get total blocked time (when sensing was blocked due to budget)
total_blocked = airtime_monitor.total_blocked_time

# Get window statistics
window_start = current_time - 60  # Last 60 seconds
window_util = airtime_monitor.get_current_utilization(current_time, window_start)

print(f"Total sensing time: {total_sensing:.2f}s")
print(f"Total blocked time: {total_blocked:.2f}s")
print(f"Window utilization: {window_util:.3f}")
```

---

## 5. Operational Plan Orchestrator API

### 5.1 Creating Orchestrator

```python
from src.rrm.orchestrator import (
    create_orchestrator, ChangeRequest, ChangeResponse, 
    APConfig, ChangeType, ChangeDecision
)

# Create orchestrator with default configuration
orchestrator = create_orchestrator()

# Create with custom configuration
site_config = {
    'regulatory_policy': 'FCC',
    'dfs_required': True,
    'max_tx_power_dBm': 25.0
}
orchestrator = create_orchestrator(site_config=site_config)
```

### 5.2 Creating Change Request

```python
from src.rrm.world_model import WorldModelPrediction
from src.rrm.ml_gates import ClassifierOutput

# Create candidate configuration
candidate_config = APConfig(
    ap_id='ap[0]',
    channel=36,  # Change to channel 36
    channel_width_MHz=80,
    tx_power_dBm=20.0
)

# Create world model prediction (optional)
world_pred = WorldModelPrediction(
    predicted_per=0.02,
    predicted_retries=0.05,
    predicted_throughput_Mbps=75.0,
    r2=0.85,
    mae=0.01,
    prediction_confidence=0.9,
    training_mae=0.012
)

# Create classifier output (optional)
classifier_output = ClassifierOutput(
    predicted_class='WiFi',
    confidence=0.85,
    features={}
)

# Create change request
request = ChangeRequest(
    ap_id='ap[0]',
    candidate_config=candidate_config,
    change_type=ChangeType.CHANNEL,
    change_id='change_001',
    reason='Optimize for better throughput',
    predicted_uplift_p50_pct=15.0,  # 15% expected improvement
    predicted_p95_retries_increase_pp=0.0,  # No increase in retries
    world_model_output=world_pred,
    classifier_output=classifier_output
)
```

### 5.3 Processing Change Request

```python
# Process change request
response = orchestrator.process_change_request(request)

# Check decision
if response.decision == ChangeDecision.APPLY_DIRECT:
    print(f"Change approved: {response.reason}")
    # Change can be applied immediately
elif response.decision == ChangeDecision.APPLY_AFTER_AB:
    print(f"A/B test required: {response.ab_test_id}")
    # Change requires A/B testing first
elif response.decision == ChangeDecision.REJECT:
    print(f"Change rejected: {response.reason}")
    # Check validation failures
    for check in response.validation_checks:
        if not check.passed:
            print(f"  - {check.name}: {check.reason}")
elif response.decision == ChangeDecision.DEFER:
    print(f"Change deferred: {response.reason}")
    # Change should be retried later
```

### 5.4 Committing Changes

```python
# After approval, commit the change
if response.decision == ChangeDecision.APPLY_DIRECT:
    orchestrator.commit_change(
        change_id=request.change_id,
        ap_id=request.ap_id,
        new_config=request.candidate_config,
        change_type=request.change_type
    )
    print("Change committed successfully")
```

### 5.5 A/B Test Management

```python
from src.rrm.ab_testing import ABTestResult

# Evaluate A/B test results
ab_test_id = response.ab_test_id
test_result = orchestrator.ab_engine.evaluate_test(ab_test_id)

if test_result:
    if test_result.decision == ABDecision.COMMIT:
        print("A/B test passed - committing change")
        orchestrator.commit_change(...)
    elif test_result.decision == ABDecision.ROLLBACK:
        print("A/B test failed - rolling back")
        # Rollback is automatic
```

---

## 6. Simulator API

### 6.1 Creating Simulator

```python
from simulator import RRMPlusSimulator

# Basic usage
sim = RRMPlusSimulator(
    duration_s=300,           # 5 minutes
    sample_interval_s=0.1,   # 100ms sampling
    num_aps=6,
    num_clients=200,
    num_interferers=8,
    output_csv='data/telemetry.csv'
)

# With interference scenario
sim = RRMPlusSimulator(
    duration_s=60,
    num_clients=50,
    interference_scenario='WiFi_BLE',  # Predefined scenario
    output_csv='data/training_wifi_ble.csv'
)
```

### 6.2 Running Simulation

```python
# Run simulation
sim.run()

# Access results
print(f"Simulation completed")
print(f"APs: {len(sim.aps)}")
print(f"Clients: {len(sim.clients)}")
print(f"Interferers: {len(sim.interferers)}")
```

### 6.3 Accessing Entities

```python
# Access specific AP
ap = sim.aps[0]
print(f"AP {ap.ap_id}: Channel {ap.channel}, {ap.num_associated_clients} clients")

# Access additional radio
additional_radio = ap.additional_radio
print(f"MAB epsilon: {additional_radio.epsilon}")

# Access clients
for client in sim.clients:
    print(f"Client {client.client_id}: AP {client.associated_ap.ap_id}, "
          f"RSSI {client.rssi_dBm:.1f} dBm")
```

---

## 7. Integration Examples

### 7.1 Integration with Downstream RRM

```python
from src.rrm.orchestrator import create_orchestrator, ChangeRequest, APConfig, ChangeType
from utils import load_telemetry_csv

# Load recent telemetry
df = load_telemetry_csv('data/telemetry_24hour.csv')
recent_ap_data = df[df['type'] == 'ap_telemetry'].tail(100)

# Analyze interference
high_interference = recent_ap_data[
    recent_ap_data['detected_nonwifi_conf'] > 0.5
]

# Create orchestrator
orchestrator = create_orchestrator()

# For each AP with high interference, suggest channel change
for _, row in high_interference.iterrows():
    ap_id = row['ap_id']
    current_channel = row['channel']
    
    # Suggest alternative channel
    if current_channel in [1, 6, 11]:  # 2.4 GHz
        candidate_channel = 11 if current_channel != 11 else 6
    else:  # 5 GHz
        candidate_channel = 149 if current_channel != 149 else 48
    
    # Create change request
    request = ChangeRequest(
        ap_id=ap_id,
        candidate_config=APConfig(
            ap_id=ap_id,
            channel=candidate_channel,
            channel_width_MHz=row['channel_width_MHz'],
            tx_power_dBm=20.0
        ),
        change_type=ChangeType.CHANNEL,
        change_id=f"change_{ap_id}_{candidate_channel}",
        reason=f"High interference detected on channel {current_channel}"
    )
    
    # Process request
    response = orchestrator.process_change_request(request)
    
    if response.decision == ChangeDecision.APPLY_DIRECT:
        orchestrator.commit_change(
            request.change_id, ap_id, request.candidate_config, ChangeType.CHANNEL
        )
        print(f"Changed {ap_id} to channel {candidate_channel}")
```

### 7.2 Real-Time Monitoring

```python
import time
from utils import load_telemetry_csv

# Monitor telemetry in real-time
def monitor_interference(telemetry_file, check_interval=10):
    """Monitor interference levels and trigger alerts"""
    
    while True:
        # Load latest telemetry
        df = load_telemetry_csv(telemetry_file)
        recent = df[df['type'] == 'ap_telemetry'].tail(100)
        
        # Check for high interference
        high_interference = recent[recent['detected_nonwifi_conf'] > 0.7]
        
        if len(high_interference) > 0:
            print(f"ALERT: High interference detected on {len(high_interference)} APs")
            for _, row in high_interference.iterrows():
                print(f"  AP {row['ap_id']}: Channel {row['channel']}, "
                      f"Confidence {row['detected_nonwifi_conf']:.2f}")
        
        # Check airtime budget
        over_budget = recent[recent['sensing_over_budget'] == True]
        if len(over_budget) > 0:
            print(f"WARNING: {len(over_budget)} APs over sensing budget")
        
        time.sleep(check_interval)

# Run monitoring
# monitor_interference('data/telemetry_24hour.csv')
```

### 7.3 Batch Processing

```python
import pandas as pd
from utils import load_telemetry_csv
import joblib

# Load classifier
classifier = joblib.load('models/wifi_classifier.pkl')
scaler = joblib.load('models/feature_scaler.pkl')

# Load telemetry
df = load_telemetry_csv('data/telemetry_24hour.csv')
ap_data = df[df['type'] == 'ap_telemetry'].copy()

# Extract features
feature_cols = [col for col in ap_data.columns if col.startswith('feature_')]
features = ap_data[feature_cols].values

# Predict
features_scaled = scaler.transform(features)
predictions = classifier.predict(features_scaled)
confidences = classifier.predict_proba(features_scaled).max(axis=1)

# Add to dataframe
ap_data['predicted_class'] = predictions
ap_data['prediction_confidence'] = confidences

# Save results
ap_data.to_csv('data/telemetry_with_predictions.csv', index=False)
```

---

## API Summary

### Key Classes

- **`RRMPlusSimulator`**: Main simulator class
- **`AdditionalRadio`**: Spectrum sensing radio with MAB
- **`AirtimeMonitor`**: Budget enforcement
- **`RRMOrchestrator`**: Operational plan coordinator
- **`ChangeRequest`**: Configuration change request
- **`ChangeResponse`**: Change decision response

### Key Functions

- **`load_telemetry_csv()`**: Load telemetry data
- **`create_orchestrator()`**: Create orchestrator instance
- **`extract_features()`**: Extract spectral features (internal)

### Key Files

- **`simulator.py`**: Core simulator
- **`models/additional_radio.py`**: Sensing radio
- **`src/rrm/orchestrator.py`**: Operational plan
- **`utils.py`**: Utility functions
- **`models/wifi_classifier.pkl`**: Trained classifier
- **`models/feature_scaler.pkl`**: Feature scaler

---

## Error Handling

All APIs follow standard Python exception handling:

```python
try:
    response = orchestrator.process_change_request(request)
except Exception as e:
    print(f"Error processing request: {e}")
    # Handle error appropriately
```

---

## Performance Considerations

- **Telemetry Loading**: Use chunked reading for large files (>1M rows)
- **Classifier**: Batch predictions for better performance
- **Orchestrator**: Cache AP states to reduce lookups
- **Simulator**: Use shorter durations for interactive use

---

**Last Updated**: 2024  
**Version**: 1.0

