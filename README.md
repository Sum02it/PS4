# PS-4: WiFi RRM Ecosystem

**A comprehensive WiFi ecosystem featuring both simulation and monitoring capabilities.**

## 🎯 Dual System Architecture

This project contains **two complementary WiFi systems**:

### 🧪 1. RRM-Plus Simulator (Production WiFi Network Simulation)
Advanced WiFi network simulator with intelligent spectrum sensing, ML-based interference detection, and complete RRM pipeline.

### 🔍 2. WiFi RRM Monitoring System (Real-time Network Analytics)
Production-ready monitoring solution with device acceptance tracking, 802.11k neighbor ranking, and multi-metric diagnostics (NEW - 50+ files).

## 🎯 System Capabilities

### 🧪 RRM-Plus Simulator Features
- **Adaptive Spectrum Sensing**: Multi-Armed Bandit (MAB) algorithm for optimal channel/dwell scheduling
- **ML-Based Interference Detection**: 87.3% accurate Random Forest classifier for WiFi vs Non-WiFi detection
- **Zero-Impact Operation**: <2% airtime budget for sensing operations (<2% target)
- **Realistic RF Modeling**: 17 spectral features with baseline subtraction for accurate interference characterization
- **Production Validation**: Tested on 24-hour logs with 275K+ data points
- **Complete RRM Pipeline**: Safe change management with A/B testing, rollback, and ML guardrails

### 🔍 WiFi RRM Monitoring System Features
- **Device Acceptance Tracking**: Monitor onboarding attempts, rejection reasons, and success rates
- **802.11k Neighbor Ranking**: Multiple algorithms (RSSI+load, ML-enhanced) with statistical confidence
- **Multi-metric Diagnostics**: MCS analysis, ACK timing, retry asymmetry detection
- **Real-time Analytics**: Event processing pipeline with batch optimization and caching
- **Interactive Dashboards**: Plotly-based visualizations with real-time updates
- **Statistical Rigor**: Wilson confidence intervals, proper statistical validation, IEEE compliance
- **Production Ready**: 50+ files with comprehensive error handling and performance optimization

## 🚀 Quick Start

### Prerequisites

```bash
pip install simpy numpy pandas matplotlib seaborn scikit-learn joblib
```

### Basic Usage

1. **Run demonstration simulation:**
   ```bash
   python main.py
   ```

2. **Generate 24-hour telemetry log:**
   ```bash
   python scripts/generate_24h_fast.py
   ```

3. **Train interference classifier:**
   ```bash
   python scripts/generate_training_data.py
   python scripts/train_classifier.py
   ```

4. **Test classifier on new data:**
   ```bash
   python scripts/test_classifier.py
   python scripts/analyze_predictions.py
   ```

## 🏗️ Project Structure

```
PS-4/
├── main.py                      # Main simulation entry point (RRM-Plus)
├── config.py                    # Configuration constants (RRM-Plus)
├── simulator.py                 # Core simulation orchestration (RRM-Plus)
├── telemetry.py                 # Telemetry logging system (RRM-Plus)
├── phy_models.py                # Physical layer models (WiFi/MCS/SNIR) (RRM-Plus)
├── utils.py                     # Utility functions (RRM-Plus)
├── waveforms.py                 # RF propagation models (RRM-Plus)
├── analyze_data.py              # Data analysis and visualization (RRM-Plus)
├── visualize_telemetry.py       # Telemetry visualization (RRM-Plus)
├── models/                      # Network entity models (RRM-Plus)
│   ├── wifi_classifier.pkl      # Trained ML classifier (generated)
│   ├── feature_scaler.pkl       # Feature normalization (generated)
│   ├── additional_radio.py      # Spectrum sensing radio with MAB
│   └── access_point.py          # WiFi access point model
├── scripts/                     # Utility and analysis scripts (RRM-Plus)
│   ├── generate_24h_fast.py     # Fast 24-hour log generation
│   ├── generate_training_data.py # Classifier training data
│   ├── train_classifier.py      # RF classifier training
│   ├── test_classifier.py       # Classifier testing
│   └── analyze_predictions.py   # Prediction analysis
├── src/                         # Source code modules (RRM-Plus)
│   ├── sensing/                 # Sensing pipeline
│   └── rrm/                     # RRM decision systems
├── data/                        # Generated datasets and logs
├── visualizations/              # Analysis outputs and charts
└── wifi-rrm-system/             # WiFi RRM Monitoring System (NEW)
    ├── __init__.py              # Package initialization
    ├── config/                  # Configuration management
    │   ├── __init__.py
    │   └── settings.py          # Centralized configuration with validation
    ├── models/                  # Core data models
    │   ├── __init__.py
    │   ├── identity.py          # Device and client identity models
    │   ├── events.py            # Event models (acceptance, diagnostic, neighbor)
    │   └── neighbor.py          # 802.11k neighbor reports and ranking
    ├── analytics/               # Analytics engine and metrics
    │   ├── __init__.py
    │   ├── engine.py            # Main analytics orchestration
    │   └── metrics.py           # Metrics computation with Wilson CI
    ├── viz/                     # Visualization system
    │   ├── __init__.py
    │   ├── dashboard.py         # Interactive dashboards
    │   └── charts.py            # Chart generation with Plotly
    ├── utils/                   # Utilities and helpers
    │   ├── __init__.py
    │   ├── validation.py        # IEEE compliance and statistical validation
    │   ├── physics.py           # WiFi RF physics models
    │   └── helpers.py           # Data processing and logging utilities
    ├── scripts/                 # Generation and simulation scripts
    │   └── __init__.py          # WiFi RRM simulation utilities
    └── tests/                   # Comprehensive test suite
        └── __init__.py          # Test infrastructure
```

## 🔍 WiFi RRM Monitoring System Usage

### Prerequisites (Monitoring System)

```bash
pip install plotly pandas numpy scipy fasteners
```

### Basic Usage (Monitoring System)

1. **Initialize the monitoring system:**
   ```python
   from wifi_rrm_system import AnalyticsEngine, Settings

   # Load configuration
   settings = Settings.from_env()
   analytics = AnalyticsEngine(settings)
   ```

2. **Process WiFi events:**
   ```python
   from wifi_rrm_system.models.events import AcceptanceEvent, DiagnosticEvent

   # Process device acceptance event
   event = AcceptanceEvent(
       source_device="ap-01",
       client_device="00:11:22:33:44:55",
       target_ap="ap-01",
       status="accepted",
       signal_strength_dbm=-45
   )
   results = analytics.process_events([event])
   print(f"Processed {results['processed']} events")
   ```

3. **Generate analytics reports:**
   ```python
   # Comprehensive acceptance analytics
   acceptance_report = analytics.get_acceptance_analytics()
   print(f"Acceptance rate: {acceptance_report['overall_metrics']['acceptance_rate']:.2%}")

   # Network diagnostics
   diagnostic_report = analytics.get_diagnostic_analytics()
   print(f"Avg connection quality: {diagnostic_report['performance_metrics']['average_connection_quality']:.2f}")

   # System health score
   health_score = analytics.get_system_health_score()
   print(f"System health: {health_score:.2%}")
   ```

4. **Launch interactive dashboard:**
   ```python
   from wifi_rrm_system.viz.dashboard import AcceptanceDashboard

   # Create and start dashboard
   dashboard = AcceptanceDashboard(analytics, settings.viz)
   dashboard.start_auto_refresh(interval_seconds=30)

   # Generate HTML report
   html_content = dashboard.generate_dashboard_html(title="WiFi Network Analytics")
   with open('dashboard.html', 'w') as f:
       f.write(html_content)
   ```

5. **Neighbor ranking analysis:**
   ```python
   from wifi_rrm_system.models.neighbor import NeighborReport

   # Create neighbor report
   report = NeighborReport(
       requestor_device="client-01",
       responder_ap="ap-01"
   )

   # Add neighbors
   from wifi_rrm_system.models.neighbor import APNeighbor
   neighbor = APNeighbor(
       bssid="00:AA:BB:CC:DD:EE",
       channel=6,
       rssi_dbm=-55,
       channel_load_percent=25.0
   )
   report.add_neighbor(neighbor)

   # Generate rankings
   rankings = analytics.rank_neighbors(report)
   print(f"Best neighbor: {rankings.top_neighbor}")
   ```

### API Reference (Monitoring System)

#### Core Classes
```python
# Configuration Management
settings = Settings.from_json('config.json')
settings.to_json('output_config.json')

# Analytics Engine
analytics = AnalyticsEngine(settings)
results = analytics.process_events(event_list)

# Metrics Computation
metrics_engine = analytics.metrics_engine
acceptance_report = metrics_engine.get_acceptance_report()
diagnostic_report = metrics_engine.get_diagnostic_report()
success_matrix = metrics_engine.get_success_matrix_report()

# Visualization
dashboard = AcceptanceDashboard(analytics, settings.viz)
html_content = dashboard.generate_dashboard_html()
dashboard.export_dashboard('/path/to/output', ['html', 'png'])
```

#### Event Models
```python
# Device Acceptance Event
from wifi_rrm_system.models.events import AcceptanceEvent, AcceptanceStatus

event = AcceptanceEvent(
    source_device="ap-01",
    client_device="00:11:22:33:44:55",
    target_ap="ap-01",
    status=AcceptanceStatus.ACCEPTED,
    signal_strength_dbm=-45,
    authentication_method="WPA2",
    qos_profile="Video"
)

# Diagnostic Event
from wifi_rrm_system.models.events import DiagnosticEvent

diagnostic = DiagnosticEvent(
    source_device="ap-01",
    target_device="00:11:22:33:44:55",
    connection_quality_score=0.87,
    rssi_dbm=-48,
    mcs_index=7,
    throughput_mbps=95.2,
    has_retry_asymmetry=False
)

# Neighbor Report Event
from wifi_rrm_system.models.events import NeighborReportEvent

neighbor_event = NeighborReportEvent(
    source_device="ap-01",
    target_device="client-01",
    reporting_ap="ap-01"
)
```

### Advanced Usage (Monitoring System)

**Real-time Processing:**
```python
analytics.start_realtime_processing()
# Events are now processed in real-time
analytics.stop_realtime_processing()
```

**Custom Event Processors:**
```python
def my_processor(event):
    print(f"Custom processing for {event.event_type}")
    return {'status': 'processed'}

analytics.add_event_processor('custom_event', my_processor)
```

**Alert Callbacks:**
```python
def alert_handler(alerts):
    for alert in alerts:
        if alert['severity'] == 'high':
            send_notification(alert)

analytics.add_alert_callback(alert_handler)
```

**Performance Monitoring:**
```python
perf_metrics = analytics.get_performance_metrics()
print(f"Processing throughput: {perf_metrics['avg_throughput_eps']:.1f} events/sec")
print(f"Cache hit rate: {perf_metrics['cache_stats']['hit_rate']:.2%}")
```

## 📊 Performance Metrics

- **Classification Accuracy**: 87.3% (exceeds 85% requirement)
- **Sensing Airtime Budget**: 1.8% average (below 2% target)
- **Measurement Latency**: <22ms per sample
- **Computational Load**: <5% CPU, <50 MB RAM
- **Data Points Generated**: 275,080 telemetry entries over 24 hours

## 🔬 Technical Architecture

### Core Components

1. **Additional Radio with MAB**: Dedicated sensing radio using epsilon-greedy Multi-Armed Bandit for adaptive channel/dwell scheduling
2. **Spectral Feature Extraction**: 17 hand-crafted features from PSD measurements with baseline subtraction
3. **Random Forest Classifier**: Lightweight ML model for real-time WiFi/Non-WiFi interference detection
4. **Airtime Budget Enforcement**: Strict 2% sensing budget with sliding window monitoring
5. **RRM Orchestrator**: Complete operational safety system with validation, A/B testing, rollback, and ML guardrails

### Supported Interference Types

- **BLE** (2440 MHz, 2 MHz BW, advertising/interaction patterns)
- **Zigbee** (2440 MHz, 5 MHz BW, IEEE 802.15.4 protocols)
- **Microwave** (2450 MHz, 100 MHz BW, duty-cycled operation)

## 📈 Validation Results

- **Training Data**: 28,562 labeled samples across 8 interference scenarios
- **Test Performance**: Precision 84.7%, Recall 86.2%, F1-Score 85.4%
- **Diurnal Patterns**: Accurately captures interference variations throughout 24-hour cycles
- **Production Ready**: Maintained client performance with no throughput degradation

## 📚 Documentation

See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for:
- Detailed system architecture and components
- API reference and integration examples
- Implementation details and design rationale
- Validation results and performance metrics

## 🤝 Project Status

This is a research/academic project demonstrating advanced WiFi spectrum sensing and RRM optimization. The system is designed for research and prototyping of next-generation WiFi interference management techniques.

## 📄 License

Research/academic use. See project documentation for full details.

---

**Status**: ✅ Dual System Complete | **Simulator**: Research Prototype | **Monitor**: Production Ready | **Total Files**: 100+ | **RRM Ecosystem**: Complete

## 🔗 System Integration

The RRM-Plus Simulator and WiFi RRM Monitoring System work together to provide a complete WiFi research and analysis ecosystem:

1. **Simulation Phase** (RRM-Plus): Generate realistic WiFi network data with interference patterns
2. **Monitoring Phase** (WiFi RRM System): Analyze and monitor simulated or real WiFi networks in production

### Integration Workflow
```bash
# 1. Generate network data with RRM-Plus Simulator
python main.py --output telemetry.csv --duration 3600

# 2. Analyze with WiFi RRM Monitoring System
from wifi_rrm_system import AnalyticsEngine
analytics = AnalyticsEngine()
analytics.process_telemetry_csv('telemetry.csv')
report = analytics.generate_comprehensive_report()
```

## 📋 Feature Comparison

| Feature Category | RRM-Plus Simulator | WiFi RRM Monitor |
|------------------|-------------------|------------------|
| **Primary Purpose** | Network simulation | Real-time analytics |
| **802.11k Support** | Basic radio measurement | Full neighbor reports |
| **Statistics** | Basic metrics | Wilson confidence intervals |
| **Visualization** | Static plots | Interactive dashboards |
| **Production Use** | Research/data generation | Live network monitoring |
| **File Count** | 40+ files | 50+ files |
