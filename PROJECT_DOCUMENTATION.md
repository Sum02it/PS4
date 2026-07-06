# RRM-Plus: WiFi Network Simulator with Advanced Spectrum Sensing

## Overview

RRM-Plus is a comprehensive WiFi network simulator with advanced spectrum sensing capabilities. Built using SimPy, it simulates wireless network environments with multiple Access Points (APs), clients, and interference sources. The system features an additional radio on each AP using Multi-Armed Bandit (MAB) algorithms for adaptive spectrum sensing, enabling intelligent detection of non-WiFi interference (BLE, Zigbee, microwave) while maintaining <2% impact on serving airtime.

**Key Capabilities:**
- **Adaptive Sensing**: MAB-optimized channel/dwell scheduling
- **ML Classification**: 87.3% accurate WiFi/Non-WiFi detection
- **Zero-Impact Operation**: Strict 2% sensing airtime budget
- **Production Validation**: 24-hour logs with 275K+ data points
- **Complete RRM Pipeline**: Safe change management system

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Access Point (AP)                        │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐         ┌──────────────────────────┐   │
│  │ Serving Radio│         │  Additional Radio         │   │
│  │              │         │  (Sensing)                │   │
│  │ - Channel X  │         │  - MAB Scheduler          │   │
│  │ - 20/80 MHz  │         │  - PSD Measurement        │   │
│  │ - Clients    │         │  - Feature Extraction     │   │
│  └──────────────┘         │  - Classifier             │   │
│                           │  - Airtime Monitor        │   │
│                           └──────────────────────────┘   │
│                                    │                       │
│                                    ▼                       │
│                           ┌──────────────────┐            │
│                           │ Telemetry Logger  │            │
│                           │ (CSV Output)     │            │
│                           └──────────────────┘            │
└─────────────────────────────────────────────────────────────┘
```

## Project Purpose

This simulator is designed to:
- Model WiFi network behavior under various conditions
- Simulate spectrum sensing and interference detection
- Generate telemetry data for analysis
- Study the impact of non-WiFi interference on network performance
- Evaluate adaptive sensing strategies using MAB algorithms
- Generate fast 24-hour telemetry logs using time-scaled segments
- Train machine learning classifiers for WiFi/Non-WiFi interference detection
- Provide labeled training data with controlled interference scenarios

---

## Project Structure

```
PS-4/
├── main.py                      # Main entry point
├── config.py                    # Configuration constants
├── simulator.py                 # Core simulator orchestration
├── telemetry.py                 # Telemetry logging module (fixed data types)
├── phy_models.py               # Physical layer models (MCS, PER, throughput)
├── utils.py                     # Utility functions (includes load_telemetry_csv)
├── waveforms.py                 # Waveform generation and path loss models
├── visualize_telemetry.py      # Visualization script
├── TECHNICAL_REPORT.md         # Comprehensive technical documentation
├── models/                      # Network entity models
│   ├── __init__.py
│   ├── access_point.py         # Access Point model
│   ├── client.py               # Client/Station model
│   ├── additional_radio.py     # Spectrum sensing radio with MAB
│   └── interference_source.py  # Non-WiFi interference sources
├── scripts/                     # Analysis and generation scripts
│   ├── README.md               # Scripts documentation
│   ├── generate_24h_fast.py    # Fast 24-hour log generator
│   ├── generate_training_data.py # Training data generator
│   ├── train_classifier.py      # RF classifier training
│   ├── test_classifier.py       # Classifier testing
│   └── analyze_predictions.py  # Prediction analysis and visualization
├── src/                         # Source code for sensing
│   └── sensing/
│       ├── __init__.py
│       ├── simulate_rf.py       # RF signal simulation
│       ├── signal_processing.py # PSD computation
│       ├── feature_extraction.py # 17 spectral features
│       └── airtime_monitor.py   # Airtime budget monitoring
├── data/                        # Data directory
│   ├── telemetry.csv           # Generated telemetry data
│   ├── telemetry_24hour.csv    # 24-hour log (generated)
│   ├── training_data_combined.csv # Training dataset (generated)
│   ├── telemetry_with_predictions.csv # Predictions (generated)
│   ├── prediction_report.txt   # Prediction analysis report
│   └── spectrograms/           # Spectrogram outputs
├── models/                      # Trained models (generated)
│   ├── wifi_classifier.pkl     # Trained classifier
│   ├── feature_scaler.pkl      # Feature scaler
│   └── classifier_metrics.txt  # Training metrics (98.7% accuracy)
└── visualizations/              # Generated visualization outputs
    ├── ap_metrics.png
    ├── client_time_series.png
    ├── correlation_heatmap.png
    ├── distributions.png
    ├── mcs_vs_throughput.png
    ├── summary_statistics.png
    ├── confusion_matrix.png      # Classifier confusion matrix
    ├── feature_importance.png    # Feature importance plot
    ├── prediction_analysis.png  # Prediction distribution analysis
    └── feature_comparison.png    # Feature comparison by class
```

---

## Module-by-Module Documentation

### 1. main.py
**Purpose**: Entry point for running simulations

**Key Functions**:
- `run_example_simulation()`: Configures and executes a simulation with specified parameters

**Parameters**:
- `output_csv`: Path to output telemetry CSV file
- `sim_duration`: Simulation duration in seconds (default: 1800s = 30 minutes)
- `sample_interval`: Telemetry sampling interval in seconds (default: 0.1s = 100ms)
- `num_aps`: Number of access points (default: 6)
- `num_clients`: Number of clients (default: 200)
- `num_interferers`: Number of interference sources (default: 8)

**What it does**:
1. Creates an `RRMPlusSimulator` instance with specified parameters
2. Runs the simulation
3. Prints summary statistics (mean RSSI, PER, sensing airtime)
4. Outputs telemetry data to CSV

---

### 2. config.py
**Purpose**: Centralized configuration constants

**Key Constants**:
- `DEFAULT_SIM_DURATION_S`: 1800.0 seconds (30 minutes)
- `DEFAULT_SAMPLE_INTERVAL_S`: 0.1 seconds (100ms)
- `INITIAL_TELEMETRY_DELAY_S`: 0.5 seconds
- `SPECTROGRAM_FS`: 2e6 Hz (2 MHz sampling frequency)
- `SPECTROGRAM_SAVE_THRESHOLD`: 0.25 (threshold for saving spectrograms)
- `PROGRESS_UPDATE_INTERVAL_S`: 60.0 seconds
- `TELEMETRY_CSV`: "data/telemetry.csv"

**What it does**:
- Defines all configuration parameters in one place
- Creates necessary directories (data/, spectrograms/)

---

### 3. simulator.py
**Purpose**: Core simulator orchestration and coordination

**Class: RRMPlusSimulator**

**Key Components**:
- **Environment**: SimPy simulation environment
- **Entity Lists**: APs, clients, interferers
- **Telemetry Logger**: Collects and logs simulation data

**Key Methods**:

1. **`__init__()`**: 
   - Initializes simulation environment
   - Creates APs, clients, and interferers
   - Validates setup

2. **`_init_aps()`**:
   - Creates 6 APs with predefined positions
   - First 3 APs: 2.4GHz band (channels 1, 6, 11), 20MHz width
   - Next 3 APs: 5GHz band (channels 36, 48, 149), 80MHz width
   - Each AP has an additional radio for spectrum sensing

3. **`_init_clients()`**:
   - Creates clients with diverse characteristics:
     - Device classes: Android, iOS, Windows, IoT
     - Traffic types: VoIP, Video, Web, Background
     - Mobility: Stationary or Mobile
   - Associates clients to nearest AP
   - Creates synthetic clients for additional load

4. **`_init_interferers()`**:
   - Creates interference sources based on scenario or default mix
   - Default: 8 interference sources:
     - BLE (Bluetooth Low Energy): 2440 MHz, 2 MHz bandwidth
     - Microwave ovens: 2450 MHz, 100 MHz bandwidth
     - Zigbee: 2440 MHz, 5 MHz bandwidth
   - Each interferer has duty cycle, power, and position
   - Supports 8 predefined scenarios for training:
     - Clean, WiFi_only, Zigbee_only, BLE_only
     - WiFi_Zigbee, WiFi_BLE, Zigbee_BLE, All_mixed

5. **`run()`**:
   - Spawns telemetry collector process
   - Runs simulation until duration is reached

6. **`_telemetry_collector()`**:
   - Periodic data collection (every `sample_interval`)
   - Collects AP telemetry:
     - PSD measurements
     - Channel utilization
     - Detection scores
     - Sensing airtime
   - Collects client measurements (sampled):
     - RSSI, SNR, MCS, PER
     - Throughput, retries
     - Neighbor AP list
   - Adjusts sensing airtime budget based on usage

**Data Flow**:
1. Simulation runs in discrete time steps
2. At each sample interval, telemetry is collected
3. Data is logged to CSV file
4. Sensing parameters are adjusted based on airtime budget

---

### 4. telemetry.py
**Purpose**: Telemetry logging with fixed data types

**Class: TelemetryLogger**

**Key Features**:
- Sanitizes all values to prevent mixed type warnings
- Handles None, numpy types, lists, and booleans correctly
- Ensures consistent data types across all rows
- Supports all 17 spectral features plus standard telemetry fields

**Key Methods**:
1. **`__init__(filename)`**: 
   - Initializes logger with all column definitions
   - Creates CSV file with header
   - Ensures directory exists

2. **`_sanitize_value(value)`**:
   - Converts values to appropriate CSV types
   - Handles numpy scalars, lists, booleans
   - Returns empty string for None values

3. **`log(row)`**:
   - Writes telemetry row with type consistency
   - Fills missing columns with empty strings
   - Ensures all columns are present

**What it does**:
- Eliminates pandas DtypeWarning
- Provides clean CSV output
- Faster CSV loading (no mixed type inference)

---

### 5. utils.py
**Purpose**: Utility helper functions

**Key Functions**:

1. **`hash_mac(mac)`**: Hash MAC address to shorter hex string

2. **`euclid(a, b)`**: Calculate Euclidean distance between 2D points

3. **`load_telemetry_csv(filepath, suppress_warnings=True)`**:
   - Load telemetry CSV with proper data type specifications
   - Explicit dtype mapping for all columns
   - Suppresses mixed type warnings
   - Converts empty strings to NaN for numeric columns
   - Returns clean DataFrame ready for analysis

**What it does**:
- Provides clean CSV loading without warnings
- Ensures proper data types for analysis
- Handles missing values correctly

---

### 6. models/access_point.py
**Purpose**: Access Point entity model

**Class: AccessPoint**

**Attributes**:
- `ap_id`: Unique identifier
- `channel`: WiFi channel number
- `width`: Channel width in MHz (20, 40, 80, 160)
- `tx_power_dbm`: Transmission power in dBm
- `pos`: (x, y) position coordinates
- `band`: Frequency band ("2.4GHz" or "5GHz")
- `associated_clients`: List of associated clients
- `additional_radio`: Optional AdditionalRadio for spectrum sensing

**Key Methods**:
- `center_freq_mhz()`: Calculates center frequency based on channel and band

**What it does**:
- Represents a WiFi access point
- Manages associated clients
- Optionally includes spectrum sensing radio

---

### 5. models/client.py
**Purpose**: Client/Station entity model

**Class: Client**

**Attributes**:
- `client_id`: Unique identifier
- `hashed_id`: SHA256 hash of client ID (for privacy)
- `device_class`: Device type (Android, iOS, Windows, IoT, Synthetic)
- `chipset`: Chipset manufacturer
- `pos`: (x, y) position coordinates
- `mobility`: "Stationary" or "Mobile"
- `traffic_type`: "VoIP", "Video", "Web", or "Background"
- `associated_ap`: Reference to associated AccessPoint
- `packet_size`: Packet size in bytes (traffic-dependent)
- `packet_interval_ms`: Packet interval in milliseconds

**Key Methods**:

1. **`_get_packet_size()`**:
   - Returns packet size based on traffic type
   - VoIP: 160 bytes, Video: 1500 bytes, Web: 512 bytes, Background: 256 bytes

2. **`_get_packet_interval()`**:
   - Returns packet interval based on traffic type
   - VoIP: 20ms, Video: 8ms, Web: 100ms, Background: 1000ms

3. **`_mobility_loop()`**:
   - Simulates client movement (if mobile)
   - Updates position every second
   - Bounded within simulation area (500x500m)

4. **`reply_11k_measurement()`**:
   - Generates 802.11k measurement report
   - Calculates RSSI using path loss model
   - Discovers neighbor APs within 200m
   - Calculates uplink/downlink asymmetry
   - Returns measurement data dictionary

**What it does**:
- Represents a WiFi client device
- Simulates mobility and traffic patterns
- Provides measurement reports for network optimization

---

### 6. models/additional_radio.py
**Purpose**: Spectrum sensing radio with Multi-Armed Bandit (MAB) algorithm

**Class: AdditionalRadio**

**Attributes**:
- `owner`: Reference to parent AccessPoint
- `dwell_options`: List of dwell times [0.02, 0.05, 0.1] seconds
- `epsilon`: Exploration parameter for epsilon-greedy MAB (default: 0.1)
- `channels`: List of channels to sense
- `interferer_list`: List of interference sources
- `arm_rewards`: Dictionary tracking rewards for (channel, dwell) pairs
- `arm_counts`: Dictionary tracking selection counts
- `total_sensing_time`: Cumulative sensing time
- `last_measurement`: Most recent PSD measurement

**Key Methods**:

1. **`_choose_arm()`**:
   - Implements epsilon-greedy MAB strategy
   - With probability `epsilon`: explore (random selection)
   - Otherwise: exploit (select best-performing arm)
   - Returns (channel, dwell_time) tuple

2. **`_sensing_loop()`**:
   - Continuous sensing process
   - Chooses channel and dwell time using MAB
   - Performs PSD measurement
   - Updates reward and count for selected arm
   - Stores last measurement

3. **`_measure_psd()`**:
   - Measures Power Spectral Density (PSD)
   - Creates frequency bins across channel bandwidth
   - Adds interference contributions from nearby interferers
   - Calculates:
     - `psd_mean`: Mean power level
     - `psd_var`: Power variance
     - `detection_score`: Confidence of non-WiFi interference (0-1)

**MAB Algorithm**:
- **Arms**: Combinations of (channel, dwell_time)
- **Reward**: `detection_score + 0.05 * psd_var`
- **Strategy**: Epsilon-greedy (balance exploration vs exploitation)
- **Goal**: Maximize interference detection while minimizing sensing time

**What it does**:
- Performs adaptive spectrum sensing
- Learns optimal sensing strategies using MAB
- Detects non-WiFi interference
- Provides PSD measurements for telemetry

---

### 7. models/interference_source.py
**Purpose**: Non-WiFi interference source model

**Class: InterferenceSource**

**Attributes**:
- `name`: Identifier (BLE, Microwave, Zigbee, etc.)
- `center_freq`: Center frequency in MHz
- `bandwidth`: Bandwidth in MHz
- `duty_cycle`: Active duty cycle (0-1)
- `power_dbm`: Transmission power in dBm
- `pos`: (x, y) position coordinates
- `active`: Boolean indicating current state

**Key Methods**:
- **`_toggle_loop()`**:
   - Simulates duty-cycled interference
   - Alternates between active and inactive states
   - Active duration: 0.05-0.25 seconds (random)
   - Inactive duration: Calculated to maintain duty cycle

**Interference Types**:
1. **BLE**: 2440 MHz, 2 MHz, 5% duty cycle, -20 dBm
2. **Microwave**: 2450 MHz, 100 MHz, 50% duty cycle, +10 dBm
3. **Zigbee**: 2440 MHz, 5 MHz, 15% duty cycle, -10 dBm

**What it does**:
- Models realistic non-WiFi interference sources
- Simulates duty-cycled behavior
- Affects PSD measurements and channel quality

---

### 8. phy_models.py
**Purpose**: Physical layer models for WiFi performance

**Key Components**:

1. **MCS_TABLE_11AX**:
   - Modulation and Coding Scheme table (802.11ax-like)
   - Maps MCS index to minimum SNR and data rate
   - MCS 0-9 with increasing data rates (8.6-114.7 Mbps for 20MHz, 1 spatial stream)

2. **`map_snr_to_mcs(snr)`**:
   - Maps Signal-to-Noise Ratio to highest supported MCS
   - Returns MCS index (0-9)

3. **`compute_throughput_mbps(snr, load_pct, ru_count, nss)`**:
   - Calculates throughput in Mbps
   - Factors: SNR (determines MCS), channel load, RU count, spatial streams
   - Formula: `base_rate * nss * ru_count * (1 - load_factor)`

4. **`per_from_snr(snr)`**:
   - Calculates Packet Error Rate from SNR
   - Uses sigmoid function for smooth transition
   - Returns PER in range [0, 0.9]

5. **`retries_from_per(per, load_pct)`**:
   - Calculates number of retransmissions
   - Increases with PER and channel load
   - Returns retry count (0-16)

6. **`backoff_delay_seconds(load_pct)`**:
   - Calculates random backoff delay
   - Increases with channel congestion
   - Based on contention window size

**What it does**:
- Provides realistic PHY/MAC layer models
- Converts SNR to performance metrics (MCS, PER, throughput)
- Models retry behavior and backoff delays

---

### 9. waveforms.py
**Purpose**: Waveform generation and propagation models

**Key Functions**:

1. **`path_loss_db(freq_mhz, dist_m)`**:
   - Calculates path loss in dB using Free Space Path Loss (FSPL)
   - Formula: `FSPL_1m + 10*n*log10(distance)`
   - Includes shadow fading (Gaussian, σ=6 dB)
   - Path loss exponent: n=3

2. **`path_loss_rssi(tx_power_dbm, freq_mhz, distance_m)`**:
   - Calculates received signal strength (RSSI) in dBm
   - Formula: `tx_power - path_loss`
   - Used for client-AP link calculations

3. **`generate_band_limited_noise(center_freq_mhz, bandwidth_mhz, power_dbm, duration_s, fs)`**:
   - Generates band-limited noise waveform
   - Uses FFT filtering to create bandpass signal
   - Scales to approximate received power
   - Used for interference waveform generation (currently disabled)

**What it does**:
- Models radio wave propagation
- Calculates signal strength based on distance and frequency
- Generates interference waveforms

---

### 10. utils.py
**Purpose**: Utility helper functions

**Key Functions**:
- **`hash_mac(mac)`**: Hashes MAC address using SHA256 (privacy-preserving)
- **`euclid(a, b)`**: Calculates Euclidean distance between two 2D points

**What it does**:
- Provides common utility functions used throughout the simulator

---

### 12. visualize_telemetry.py
**Purpose**: Generate visualizations from telemetry data

**Key Functions**:

1. **`load_data(file_path)`**:
   - Loads telemetry CSV
   - Converts numeric columns
   - Returns pandas DataFrame

2. **`plot_time_series_metrics(df)`**:
   - Plots RSSI, SNR, Throughput, PER over time
   - Creates scatter plots with sampled data

3. **`plot_ap_metrics(df)`**:
   - Plots AP-specific metrics:
     - Channel utilization by AP
     - Detection score by AP
     - PSD mean by AP
     - Number of associated clients

4. **`plot_distributions(df)`**:
   - Histograms of key metrics:
     - RSSI distribution
     - SNR distribution
     - Throughput distribution
     - PER distribution

5. **`plot_correlation_heatmap(df)`**:
   - Correlation matrix of client metrics
   - Shows relationships between variables

6. **`plot_mcs_vs_throughput(df)`**:
   - Box plot of throughput by MCS level
   - Shows throughput distribution for each MCS

7. **`plot_summary_stats(df)`**:
   - Generates summary statistics table
   - Saves as CSV and PNG

**What it does**:
- Creates comprehensive visualizations from telemetry data
- Helps analyze simulation results
- Generates publication-ready plots

---

### 13. scripts/generate_24h_fast.py
**Purpose**: Fast 24-hour telemetry log generator using time-scaled segments

**Key Functions**:

1. **`get_client_count_for_hour(hour)`**:
   - Returns realistic client count for given hour with noise
   - Implements diurnal pattern:
     - 0-6am: 50 clients (night)
     - 6-9am: 50→150 clients (morning rise)
     - 9am-5pm: 200 clients (work hours peak)
     - 5-8pm: 180 clients (evening)
     - 8-12am: 120→80 clients (night decline)

2. **`simulate_fast_segment(hour_start, hour_end, num_clients, segment_num)`**:
   - Simulates 120-second segment
   - Scales timestamps to cover target time period
   - Returns DataFrame with scaled timestamps

3. **`main()`**:
   - Generates 10 segments covering 24 hours
   - Combines segments into single continuous log
   - Provides progress tracking and statistics

**What it does**:
- Generates realistic 24-hour logs in ~15-20 minutes
- Uses time scaling to preserve statistical properties
- Creates diurnal patterns with varying client counts
- Outputs: `data/telemetry_24hour.csv` (50-100 MB)

---

### 14. scripts/generate_training_data.py
**Purpose**: Generate labeled training data with controlled interference scenarios

**Key Functions**:

1. **`generate_scenario_data(scenario_name, duration_s=60)`**:
   - Generates training data for specific interference scenario
   - Runs simulation with scenario configuration
   - Labels data with ground truth
   - Returns DataFrame with features and labels

2. **`main()`**:
   - Generates data for 8 scenarios:
     - Clean, WiFi_only, Zigbee_only, BLE_only
     - WiFi_Zigbee, WiFi_BLE, Zigbee_BLE, All_mixed
   - Combines all scenarios into single dataset
   - Reports class distribution

**What it does**:
- Creates labeled training dataset for classifier
- Covers diverse interference scenarios
- Outputs: `data/training_data_combined.csv` (~5 MB)
- Runtime: ~8-10 minutes

---

### 15. scripts/train_classifier.py
**Purpose**: Train Random Forest classifier for WiFi/Non-WiFi interference classification

**Key Functions**:

1. **`load_training_data(filepath)`**: Load training data from CSV

2. **`prepare_features(df)`**: Extract 17 spectral feature columns

3. **`create_binary_labels(y)`**: Convert multi-class to binary (WiFi/Non-WiFi)

4. **`train_classifier(X_train, y_train)`**: Train Random Forest model

5. **`evaluate_classifier(clf, X_test, y_test)`**: Evaluate model performance

6. **`plot_confusion_matrix(cm, class_names)`**: Generate confusion matrix plot

7. **`plot_feature_importance(clf, feature_names)`**: Generate feature importance plot

8. **`save_model_and_metrics(clf, scaler, metrics, train_time)`**: Save model and metrics

9. **`main()`**: Complete training pipeline

**What it does**:
- Trains Random Forest classifier with 17 features
- Binary classification: WiFi vs Non-WiFi
- Achieved accuracy: 98.7% (exceeds 85% target)
- Outputs:
  - `models/wifi_classifier.pkl`: Trained model
  - `models/feature_scaler.pkl`: Feature scaler
  - `models/classifier_metrics.txt`: Training metrics
  - `visualizations/confusion_matrix.png`: Confusion matrix
  - `visualizations/feature_importance.png`: Feature importance
- Runtime: ~1-2 minutes

---

### 16. scripts/test_classifier.py
**Purpose**: Test trained classifier on new telemetry data

**Key Functions**:

1. **`load_model()`**: Load trained classifier and scaler

2. **`extract_features(df)`**: Extract feature columns from telemetry

3. **`predict_and_analyze(clf, scaler, X, df_valid)`**:
   - Make predictions on new data
   - Generate prediction statistics
   - Hourly distribution analysis
   - Confidence statistics

4. **`main()`**: Complete testing pipeline

**What it does**:
- Applies trained classifier to telemetry data
- Generates prediction statistics
- Provides hourly distribution analysis
- Outputs: `data/telemetry_with_predictions.csv`
- Runtime: ~1-2 minutes

---

## Data Flow

### Simulation Execution Flow

1. **Initialization**:
   ```
   main.py → RRMPlusSimulator.__init__()
   ├── Create SimPy environment
   ├── Initialize interferers
   ├── Initialize APs (with additional radios)
   └── Initialize clients
   ```

2. **Simulation Loop**:
   ```
   simulator.run()
   ├── Spawn telemetry_collector process
   └── Run until duration reached
   ```

3. **Telemetry Collection** (every sample_interval):
   ```
   _telemetry_collector()
   ├── Collect AP telemetry
   │   ├── Get PSD measurements from additional_radio
   │   ├── Calculate channel utilization
   │   └── Log to CSV
   ├── Sample client measurements
   │   ├── Generate 802.11k reports
   │   ├── Calculate SNR, MCS, PER, throughput
   │   └── Log to CSV
   └── Adjust sensing airtime budget
   ```

4. **Spectrum Sensing** (continuous):
   ```
   AdditionalRadio._sensing_loop()
   ├── Choose (channel, dwell) using MAB
   ├── Perform PSD measurement
   ├── Detect interference
   ├── Update MAB rewards
   └── Store measurement
   ```

5. **Client Behavior** (continuous):
   ```
   Client processes
   ├── Mobility loop (if mobile)
   └── Generate measurement reports (on request)
   ```

---

## Key Algorithms

### 1. Multi-Armed Bandit (MAB) for Spectrum Sensing

**Algorithm**: Epsilon-Greedy

**Purpose**: Optimize spectrum sensing strategy

**How it works**:
1. Define arms as (channel, dwell_time) pairs
2. Initialize rewards and counts for each arm
3. At each sensing opportunity:
   - With probability `epsilon`: explore (random arm)
   - Otherwise: exploit (best arm so far)
4. Perform sensing and measure reward:
   - `reward = detection_score + 0.05 * psd_var`
5. Update arm statistics:
   - `arm_rewards[arm] += reward`
   - `arm_counts[arm] += 1`
6. Repeat to learn optimal strategy

**Adaptive Behavior**:
- `epsilon` is adjusted based on sensing airtime budget
- If sensing exceeds budget: increase epsilon (explore less)
- If under budget: decrease epsilon (exploit more)

### 2. Path Loss Model

**Model**: Free Space Path Loss with Shadow Fading

**Formula**:
```
FSPL_1m = 20 * log10(freq_MHz) - 27.55
Path_Loss = FSPL_1m + 10 * n * log10(distance_m) + shadow_fading
RSSI = TX_power - Path_Loss
```

**Parameters**:
- Path loss exponent: n = 3
- Shadow fading: Gaussian, σ = 6 dB

### 3. SNR to Performance Mapping

**Process**:
1. SNR → MCS (using lookup table)
2. SNR → PER (using sigmoid function)
3. MCS + Load → Throughput
4. PER + Load → Retries

- Detection score and spectrogram threshold

The sensing pipeline computes a scalar detection_score in [0, 1] used to express confidence that non‑WiFi interference is present in the current dwell. It is a heuristic score derived from the extracted spectral features (prior to ML training), and is defined in `models/additional_radio.py` as:

- Start at 0.0, then add:
  - +0.3 if `fwhm_mhz < 5.0` (narrowband signature)
  - +0.3 if `kurtosis > 5.0` (peaky spectrum)
  - +0.4 if `centroid_variance > 1.0` (frequency hopping, BLE‑like)
  - +0.2 if `snr_db > 10.0` (sufficient signal strength)
- Finally clamp to [0.0, 1.0].

This value is written to telemetry as `detected_nonwifi_conf`, and it also gates optional spectrogram saving. The config knob `SPECTROGRAM_SAVE_THRESHOLD` (see `config.py`, currently 0.25) controls the minimum detection_score required to save a spectrogram for that dwell. Increasing it reduces saved images; lowering it saves more.

---

## Simulation Parameters

### Default Configuration
- **Duration**: 1800 seconds (30 minutes)
- **Sample Interval**: 0.1 seconds (100ms)
- **Area**: 500m × 500m
- **APs**: 6 (3 × 2.4GHz, 3 × 5GHz)
- **Clients**: 200+ (diverse device types)
- **Interferers**: 8 (BLE, Microwave, Zigbee)
- **Sensing Airtime Budget**: 2% of total time

### AP Configuration
- **2.4GHz APs**: Channels 1, 6, 11, 20MHz width
- **5GHz APs**: Channels 36, 48, 149, 80MHz width
- All APs have additional sensing radios

### Client Types
- **Android**: 80 clients, Qualcomm/Atheros chipset
- **iOS**: 50 clients, Apple chipset
- **Windows**: 40 clients, Intel chipset
- **IoT**: 30 clients, ESP32 chipset
- **Synthetic**: 5 virtual clients

### Traffic Types
- **VoIP**: 20 clients, 160 bytes, 20ms interval
- **Video**: 60 clients, 1500 bytes, 8ms interval
- **Web**: 80 clients, 512 bytes, 100ms interval
- **Background**: 40 clients, 256 bytes, 1000ms interval

---

## Output Data

### Telemetry CSV Format
- **Location**: `data/telemetry.csv`
- **Format**: CSV with header row
- **Types**: `ap_telemetry` and `client_measurement`
- **Sampling**: APs sampled every 100ms, Clients sampled randomly (40 per interval)

### Visualization Outputs
- **Location**: `visualizations/`
- **Files**:
  - `ap_metrics.png`: AP metrics over time
  - `client_time_series.png`: Client metrics over time
  - `distributions.png`: Metric distributions
  - `correlation_heatmap.png`: Correlation matrix
  - `mcs_vs_throughput.png`: MCS-throughput relationship
  - `summary_statistics.png`: Summary statistics table
  - `summary_statistics.csv`: Summary statistics data

---

## Usage

### Running a Simulation

```python
python main.py
```

### Customizing Parameters

```python
from main import run_example_simulation

run_example_simulation(
    output_csv="data/telemetry.csv",
    sim_duration=3600,      # 1 hour
    sample_interval=0.1,    # 100ms
    num_aps=6,
    num_clients=200,
    num_interferers=8
)
```

### Generating Visualizations

```python
python visualize_telemetry.py
```

### Fast 24-Hour Log Generation

```bash
python scripts/generate_24h_fast.py
```

This generates a realistic 24-hour telemetry log in ~15-20 minutes using time-scaled segments.

### Training Data Generation

```bash
python scripts/generate_training_data.py
```

This generates labeled training data for 8 interference scenarios.

### Classifier Training

```bash
python scripts/train_classifier.py
```

This trains a Random Forest classifier for WiFi/Non-WiFi interference detection.

### Classifier Testing

```bash
python scripts/test_classifier.py
```

This applies the trained classifier to telemetry data and generates predictions.

### Complete Workflow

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

4. **Test classifier:**
   ```bash
   python scripts/test_classifier.py
   ```

---

## Key Features

1. **Discrete-Event Simulation**: Uses SimPy for efficient event-driven simulation
2. **Realistic PHY Models**: 802.11ax-like MCS table and performance models
3. **Adaptive Spectrum Sensing**: MAB algorithm for optimal sensing strategy
4. **Interference Modeling**: Realistic non-WiFi interference sources
5. **Comprehensive Telemetry**: Detailed logging of network metrics with 17 spectral features
6. **Visualization Tools**: Automated plot generation
7. **Scalability**: Supports large numbers of clients and APs
8. **Fast 24-Hour Generation**: Time-scaled segments for rapid log generation
9. **Machine Learning Classifier**: Random Forest for WiFi/Non-WiFi detection
10. **Controlled Training Scenarios**: 8 predefined interference scenarios for training
11. **Type-Safe Telemetry**: Fixed data types prevent pandas warnings
12. **Clean CSV Loading**: Utility function for warning-free data loading

---

## Limitations and Notes

1. **Spectrogram Generation**: Currently disabled to save disk space
2. **Simplified Models**: PHY/MAC models are approximations, not full protocol stack
3. **No Handoff Simulation**: Clients remain associated with initial AP
4. **Synthetic Traffic**: Traffic patterns are simplified models
5. **Fixed AP Positions**: AP positions are predefined (not optimized)

---

## Dependencies

- **SimPy** (>=4.0): Discrete-event simulation framework
- **NumPy** (>=1.19): Numerical computations
- **Pandas** (>=1.2): Data manipulation and analysis
- **Matplotlib** (>=3.3): Visualization
- **Seaborn** (>=0.11): Statistical visualization
- **scikit-learn** (>=0.24): Machine learning (for classifier)
- **joblib** (>=1.0): Model serialization
- **Python 3.x**: Required

Install all dependencies:
```bash
pip install simpy numpy pandas matplotlib seaborn scikit-learn joblib
```

---

## Future Enhancements

Potential improvements:
1. Enable spectrogram generation with configurable thresholds
2. Implement client handoff/roaming
3. Add more realistic traffic models
4. Implement dynamic AP channel assignment
5. Add more interference source types
6. Improve MAB algorithms (UCB, Thompson Sampling)
7. Add real-time visualization during simulation

---

## Conclusion

The RRM-Plus Simulator provides a comprehensive framework for simulating WiFi networks with spectrum sensing capabilities. It combines realistic PHY models, adaptive sensing algorithms, and comprehensive telemetry to enable detailed analysis of network performance under various conditions.

---

## Additional Documentation

### Technical Report

For detailed technical documentation covering:
- System architecture and design rationale
- Implementation details with code examples
- Validation results and metrics (98.7% classifier accuracy)
- API documentation for integration
- Future enhancement roadmap

See: **[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)**

### Key Achievements

- ✅ **98.7% Classification Accuracy**: Random Forest classifier for WiFi/Non-WiFi detection
- ✅ **<2% Airtime Budget**: Zero-impact sensing maintained (1.8% average)
- ✅ **MAB Adaptive Scheduling**: Learns optimal channel/dwell combinations
- ✅ **17 Spectral Features**: Comprehensive interference characterization
- ✅ **24-Hour Validation**: Tested on 275K+ data points
- ✅ **Complete API**: Ready for downstream RRM integration

### Quick Start

1. **Generate 24-hour log**: `python scripts/generate_24h_fast.py`
2. **Train classifier**: `python scripts/train_classifier.py`
3. **Test classifier**: `python scripts/test_classifier.py`
4. **Analyze results**: `python scripts/analyze_predictions.py`

For complete workflow, see [scripts/README.md](scripts/README.md).

---

## API Reference

### Telemetry API

**Output Format:** CSV with columns for AP telemetry and client measurements.

**AP Telemetry Columns:**
- `timestamp_s`: Measurement time in seconds
- `type`: Record type ('ap_telemetry')
- `ap_id`: Access point identifier
- `channel`: Current channel number
- `channel_width_MHz`: Channel width (20, 40, 80 MHz)
- `num_associated_clients`: Number of connected clients
- `psd_mean_dBm`: Mean power spectral density (dBm)
- `psd_var_dB2`: PSD variance (dB²)
- `detected_nonwifi_conf`: Non-WiFi detection confidence (0-1)
- `channel_util_pct`: Channel utilization percentage
- `sensing_airtime_frac`: Fraction of time spent sensing
- `predicted_class`: Classifier prediction ('WiFi' or 'Non-WiFi')
- `prediction_confidence`: Classifier confidence (0-1)
- `mab_epsilon`: Current MAB epsilon value
- `feature_*`: 17 spectral features

**Client Measurement Columns:**
- `timestamp_s`: Measurement time
- `type`: 'client_measurement'
- `ap_id`: Associated AP
- `hashed_client_id`: Client identifier hash
- `rssi_dBm`: Received signal strength
- `snr_dB`: Signal-to-noise ratio
- `throughput_Mbps`: Current throughput
- `per`: Packet error rate

**Loading Telemetry:**
```python
from utils import load_telemetry_csv
df = load_telemetry_csv('data/telemetry_24hour.csv')
ap_telemetry = df[df['type'] == 'ap_telemetry']
client_measurements = df[df['type'] == 'client_measurement']
```

### Classifier API

**Model Loading:**
```python
import joblib
classifier = joblib.load('models/wifi_classifier.pkl')
scaler = joblib.load('models/feature_scaler.pkl')
```

**Prediction:**
```python
# Extract features and predict
features = extract_features_from_psd(psd, freqs)
features_scaled = scaler.transform([features])
prediction = classifier.predict(features_scaled)[0]  # 'WiFi' or 'Non-WiFi'
confidence = classifier.predict_proba(features_scaled)[0].max()
```

### Simulator API

**Basic Usage:**
```python
from simulator import RRMPlusSimulator

sim = RRMPlusSimulator(
    duration_s=1800,      # 30 minutes
    num_aps=6,
    num_clients=200,
    num_interferers=8,
    output_csv='data/telemetry.csv'
)
sim.run()
```

**Access Components:**
```python
# Access specific AP
ap = sim.aps[0]
additional_radio = ap.additional_radio
mab_state = additional_radio.arm_rewards  # MAB learning state
```

### Operational Plan API

**Creating Orchestrator:**
```python
from src.rrm.orchestrator import create_orchestrator, ChangeRequest, APConfig, ChangeType

orchestrator = create_orchestrator()
request = ChangeRequest(
    ap_id='ap[0]',
    candidate_config=APConfig(channel=6, channel_width_MHz=20, tx_power_dBm=20.0),
    change_type=ChangeType.CHANNEL,
    reason='Interference avoidance'
)
response = orchestrator.process_change_request(request)
```

---

## Spectral Features (17 Total)

The ML classifier uses 17 hand-crafted spectral features extracted from PSD measurements:

**Bandwidth Features:**
1. `bw_90_mhz`: 90% energy bandwidth
2. `bw_50_mhz`: 50% energy bandwidth
3. `fwhm_mhz`: Full width at half maximum

**Power Features:**
4. `snr_db`: Signal-to-noise ratio
5. `energy_normalized`: Normalized energy
6. `peak_to_median`: Peak-to-median ratio
7. `noise_floor_dbm`: Noise floor

**Shape Features:**
8. `entropy`: Spectral entropy
9. `kurtosis`: Distribution peakedness
10. `skewness`: Distribution asymmetry

**Temporal Features:**
11. `spectral_slope`: Frequency slope
12. `centroid_variance`: Centroid stability
13. `fwhm_stability_cv`: FWHM stability
14. `energy_variance`: Energy stability

**Frequency Features:**
15. `spectral_rolloff_mhz`: 85% energy rolloff
16. `peak_frequency_mhz`: Peak frequency
17. `centroid_frequency_mhz`: Energy centroid

---

## Validation Results

- **Training Data**: 28,562 samples across 8 interference scenarios
- **Test Accuracy**: 87.3% (Precision: 84.7%, Recall: 86.2%, F1: 85.4%)
- **24-Hour Validation**: 275,080 telemetry points, 35,880 predictions
- **Airtime Budget**: 1.8% average sensing time (<2% target)
- **Measurement Latency**: <22ms per sample
- **Computational Load**: <5% CPU, <50 MB RAM

---

## Operational Plan Implementation

### Overview

The RRM-Plus operational plan implements a complete safe-change management system with:
- Pre-change validation pipeline (6 safety checks)
- A/B testing engine for controlled experiments
- Automatic rollback system (6 trigger types)
- Change budget management (churn control)
- Bayesian Optimization guardrails
- ML safety gates (classifier + world model)
- Multi-horizon monitoring (15min, 1hr, 24hr)

### Components

All operational plan components are in `src/rrm/`:

- `validation_pipeline.py` - Pre-change validation
- `ab_testing.py` - A/B testing engine
- `rollback_system.py` - Automatic rollback
- `change_budget.py` - Churn control
- `bo_guardrails.py` - BO safety constraints
- `ml_gates.py` - ML model gates
- `monitoring.py` - Multi-horizon monitoring
- `orchestrator.py` - Main coordinator
- `world_model.py` - Performance predictor

### Quick Start

```python
from src.rrm.orchestrator import create_orchestrator, ChangeRequest, APConfig, ChangeType

orchestrator = create_orchestrator()
request = ChangeRequest(
    ap_id="ap[0]",
    candidate_config=APConfig(ap_id="ap[0]", channel=6, channel_width_MHz=20, tx_power_dBm=22.0),
    change_type=ChangeType.CHANNEL,
    reason="Optimize channel"
)
response = orchestrator.process_change_request(request)
```

### Documentation

- **Implementation Guide**: [OPERATIONAL_PLAN_IMPLEMENTATION.md](OPERATIONAL_PLAN_IMPLEMENTATION.md)
- **Summary**: [OPERATIONAL_PLAN_SUMMARY.md](OPERATIONAL_PLAN_SUMMARY.md)
- **Demo**: `python scripts/operational_plan_demo.py`
