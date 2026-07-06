# WiFi RRM System API Documentation

This document provides comprehensive API reference for the WiFi RRM monitoring system.

## 📚 Table of Contents

- [Event Models](#event-models)
- [Analytics Engine](#analytics-engine)
- [Configuration](#configuration)
- [Visualization](#visualization)
- [Data Generation](#data-generation)
- [Utilities](#utilities)

## 📊 Event Models

### AcceptanceEvent

Manages device connection acceptance/rejection events.

```python
from models.events import AcceptanceEvent, AcceptanceStatus, RejectionReason

# Create acceptance event
event = AcceptanceEvent(
    source_device="AP_01",
    client_device="CLIENT_001",
    target_ap="AP_01_BSSID"
)

# Mark as accepted
event.mark_accepted()
event.access_policy = "default"
event.qos_profile = "voice"

# Mark as rejected
event.mark_rejected(RejectionReason.AUTHENTICATION_FAILED, "Invalid credentials")

# Properties
print(event.was_successful)  # True/False
print(event.connection_quality_rating)  # "excellent"/"good"/"fair"/"poor"
print(event.requires_action)  # True if security issue
```

### DiagnosticEvent

Handles performance diagnostics and MCS analysis.

```python
from models.events import DiagnosticEvent

event = DiagnosticEvent(
    source_device="AP_01",
    target_device="CLIENT_001",
    source_ap="AP_01"
)

# Set signal metrics
event.rssi_dbm = -45
event.snr_db = 28
event.noise_floor_dbm = -90

# MCS and performance
event.mcs_index = 7
event.mcs_modulation = "16-QAM"
event.throughput_mbps = 150

# Properties
print(event.connection_quality_score)  # 0.0-1.0
print(event.has_retry_asymmetry)       # True/False
print(event.needs_optimization)        # True/False
```

### NeighborReportEvent

802.11k neighbor report events.

```python
from models.neighbor import NeighborReportEvent, NeighborReport, APNeighbor

# Create neighbor report
report = NeighborReport()
neighbor = APNeighbor(
    bssid="NEIGHBOR_BSSID",
    channel=6,
    rssi_dbm=-55,
    channel_load_percent=40
)
report.add_neighbor(neighbor)

# Create event
event = NeighborReportEvent(
    source_device="AP_01",
    target_device="CLIENT_001",
    reporting_ap="AP_01",
    neighbors=report.neighbors
)

# Properties
print(event.neighbor_count)
print(event.best_neighbor_by_rssi)
```

## 🔧 Analytics Engine

### MetricsEngine

Core statistical analysis engine.

```python
from analytics.metrics import MetricsEngine

engine = MetricsEngine()

# Process events
engine.process_acceptance_event(acceptance_event)
engine.process_diagnostic_event(diagnostic_event)

# Get reports
acceptance_report = engine.get_acceptance_report()
diagnostic_report = engine.get_diagnostic_report()
success_matrix_report = engine.get_success_matrix_report()

# Health score
health_score = engine.get_health_score()  # 0.0-1.0

# Alerts
alerts = engine.get_alerts()
for alert in alerts:
    print(f"{alert['severity']}: {alert['message']}")
```

**Acceptance Report Structure:**
```json
{
  "overall_metrics": {
    "total_attempts": 1000,
    "acceptance_rate": 0.85,
    "wilson_ci_95": [0.82, 0.88],
    "wilson_ci_99": [0.81, 0.89]
  },
  "rejection_breakdown": {
    "authentication_failed": 25,
    "capability_mismatch": 10
  }
}
```

### AnalyticsEngine

Main processing pipeline with caching and concurrency.

```python
from analytics.engine import AnalyticsEngine
from config.settings import Settings

settings = Settings()
analytics = AnalyticsEngine(settings)

# Process events
results = analytics.process_events(event_list)

# Get cached analytics
acceptance_data = analytics.get_acceptance_analytics(cache=True)
diagnostic_data = analytics.get_diagnostic_analytics(cache=True)

# Performance metrics
perf_stats = analytics.get_performance_metrics()
# Includes: pipeline_stats, cache_stats, thread_stats
```

## ⚙️ Configuration

### Settings Class

Main configuration management.

```python
from config.settings import Settings

# Default configuration
config = Settings()

# Custom configuration
config = Settings(
    system_name="Custom WiFi RRM",
    debug_mode=True,
    data={
        'batch_size': 500,
        'max_workers': 8
    },
    ml={
        'model_type': 'xgboost',
        'ranking_weights': {
            'rssi': 0.4,
            'load': 0.4,
            'snr': 0.2
        }
    }
)

# Save/load configuration
config.to_json('my_config.json')
config.from_json('my_config.json')
```

**Complete Configuration Options:**
```python
Settings(
    # System settings
    system_name="WiFi-RRM-Monitor",
    version="1.0.0",
    debug_mode=False,
    log_level="INFO",

    # Monitoring settings
    monitoring_enabled=True,
    collection_interval_seconds=60,
    batch_window_seconds=300,

    # IEEE802.11 compliance
    standards_compliance=['802.11k', '802.11v', '802.11r'],

    # Data pipeline
    data={
        'data_dir': 'data',
        'batch_size': 1000,
        'max_workers': 4,
        'retention_days': 90
    },

    # ML settings
    ml={
        'model_type': 'xgboost',
        'features': ['rssi', 'snr', 'throughput'],
        'ranking_weights': {'rssi': 0.3, 'load': 0.3, 'snr': 0.2, 'qos': 0.2}
    },

    # Visualization
    viz={
        'theme': 'plotly_white',
        'refresh_interval_seconds': 30,
        'max_data_points': 10000
    }
)
```

## 📊 Visualization

### Dashboard Class

Web dashboard with Plotly charts.

```python
from viz.dashboard import Dashboard

dashboard = Dashboard()

# Add custom data
dashboard.add_acceptance_data(acceptance_events)
dashboard.add_diagnostic_data(diagnostic_events)

# Launch dashboard
dashboard.run_server(host='0.0.0.0', port=8050)
```

### Charts Class

Individual chart generation.

```python
from viz.charts import Charts

charts = Charts()

# Create acceptance rate chart
acceptance_chart = charts.create_acceptance_rate_chart(
    timestamps=timestamps,
    acceptance_rates=rates,
    confidence_intervals=ci_data
)

# Create RSSI distribution chart
rssi_chart = charts.create_rssi_distribution_chart(rssi_values)

# Save to HTML
charts.save_dashboard(charts=[acceptance_chart, rssi_chart], filename="dashboard.html")
```

## 🎲 Data Generation

### Event Generator

Generate realistic event data for testing.

```python
from scripts.generate_events import EventGenerator

generator = EventGenerator(seed=42)

# Generate dataset
result = generator.generate_dataset(
    num_events=1000,
    time_range_hours=24,
    output_dir="data"
)

print(f"Files created: {result['json_file']}, {result['csv_file']}")
```

**Generated File Formats:**

**JSON Format:**
```json
[
  {
    "event_id": "uuid",
    "event_type": "acceptance",
    "timestamp": "2025-12-03T14:30:00",
    "source_device": "AP_01",
    "client_device": "CLIENT_001",
    "status": "accepted",
    "signal_strength_dbm": -45,
    "snr_db": 28
  }
]
```

**CSV Format:**
```csv
timestamp,event_type,source_device,target_device,status,rssi_dbm,snr_db,throughput_mbps,packet_loss_rate,channel_utilization_percent
2025-12-03T14:30:00,acceptance,AP_01,CLIENT_001,accepted,-45,28,,,40
```

### Diagnostic Generator

Generate diagnostic test data.

```python
from scripts.generate_diagnostics import DiagnosticGenerator

generator = DiagnosticGenerator(seed=42)

# Generate diagnostic events
events = generator.generate_diagnostic_events(count=500, hours=24)

# Save to files
json_file, csv_file = generator.save_to_files(events, output_dir="data")
```

## 🛠️ Utilities

### WiFi Physics

Radio frequency modeling utilities.

```python
from utils.physics import WiFiPhysics

physics = WiFiPhysics()

# Calculate path loss
rssi = physics.calculate_path_loss_rssi(distance_meters=10, frequency_mhz=2412)
# Returns: ~ -45 dBm

# Calculate SNR
snr = physics.calculate_snr(rssi_dbm=-50, noise_floor_dbm=-90)
# Returns: 40 dB

# Link budget analysis
link_budget = physics.link_budget_analysis(
    tx_power_dbm=20,
    distance_meters=50,
    frequency_mhz=5200
)
```

### Data Validation

Input validation utilities.

```python
from utils.validation import DataValidator

validator = DataValidator()

# Validate RSSI measurements
is_valid = validator.validate_rssi(-50)  # True
is_valid = validator.validate_rssi(-150) # False

# Validate MAC address
is_valid = validator.validate_mac_address("AA:BB:CC:DD:EE:FF")  # True

# Batch validation
invalid_entries = validator.validate_events_batch(event_list, strict_mode=True)
```

### Helpers

General utility functions.

```python
from utils.helpers import DataHelpers

helpers = DataHelpers()

# Calculate Wilson confidence interval
lower, upper = helpers.wilson_confidence_interval(successes=85, total=100, alpha=0.05)
# Returns: (0.78, 0.91)

# Statistical utilities
mean_val = helpers.safe_mean([1, 2, 3, None, 5])  # Ignores None values
outliers = helpers.detect_outliers(data_list, method='iqr')

# Time utilities
time_bucket = helpers.get_time_bucket(datetime.now(), resolution='hour')
```

## 🔧 Neighbor Ranking Algorithms

### Simple Ranking

```python
from models.neighbor import NeighborRanking, RankingAlgorithm

# RSSI only ranking
rssi_ranking = NeighborRanking.rank_by_rssi_only(neighbors)

# RSSI + Load balancing
load_ranking = NeighborRanking.rank_by_rssi_load_balanced(
    neighbors,
    rss_weight=0.5,
    load_weight=0.3
)

# Get top neighbors
top_bssid = rssi_ranking.top_neighbor
top_3 = rssi_ranking.top_neighbors(count=3)
```

### Multi-Metric Ranking

```python
# Advanced ranking with QoS and SNR
weights = {'rssi': 0.3, 'snr': 0.25, 'load': 0.25, 'qos': 0.2}
multi_ranking = NeighborRanking.rank_by_multi_metric(neighbors, weights)

# Get ranking details
print(multi_ranking.ranking_stability_score)  # 0.0-1.0
print(multi_ranking.confidence_intervals)
```

## 📈 Command Line Interface

### Main Entry Points

```bash
# Generate sample data
python main.py --generate-data --events 1000 --hours 24

# Run analytics
python main.py --analyze

# Launch dashboard
python main.py --dashboard

# Help
python main.py --help
```

### Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--generate-data` | flag | - | Generate sample event data |
| `--analyze` | flag | - | Run analytics computations |
| `--dashboard` | flag | - | Launch web dashboard |
| `--events` | int | 1000 | Number of events to generate |
| `--hours` | int | 24 | Time range for generation |
| `--output-dir` | str | 'data' | Output directory path |

## 🚨 Error Handling

### Exception Types

```python
try:
    analytics.process_events(events)
except ValidationError as e:
    print(f"Data validation failed: {e}")
except ProcessingError as e:
    print(f"Analytics processing failed: {e}")
except ConfigurationError as e:
    print(f"Configuration error: {e}")
```

### Error Messages

- `ValidationError`: Invalid input data
- `ProcessingError`: Analytics pipeline failure
- `ConfigurationError`: Invalid settings
- `DataSourceError`: Data loading/saving issues

## 📊 Performance Benchmarks

### Throughput

| Configuration | Events/sec | Memory Usage |
|---------------|------------|-------------|
| Default | ~500 | 256MB |
| High Performance | ~2000 | 512MB |
| Batch Processing | ~10000 | 1GB |

### Latency

- Single event processing: <10ms
- Batch processing (1000 events): <500ms
- Dashboard refresh: <100ms
- Analytics computation: <2s for 10k events

## 🔗 Integration Examples

### External Data Sources

```python
# Integration with SNMP monitoring system
def integrate_snmp_data(snmp_client):
    # Fetch AP data from SNMP
    ap_stats = snmp_client.get_ap_statistics()
    events = []

    for ap_stat in ap_stats:
        event = AcceptanceEvent(
            source_device=ap_stat['hostname'],
            target_ap=ap_stat['bssid'],
            signal_strength_dbm=ap_stat['rssi']
        )
        events.append(event)

    # Process through analytics pipeline
    analytics_engine.process_events(events)
    return analytics_engine.get_acceptance_report()
```

### Alert System Integration

```python
def setup_alerts():
    # Register alert callbacks
    analytics_engine.add_alert_callback(send_email_alert)
    analytics_engine.add_alert_callback(log_to_database)
    analytics_engine.add_alert_callback(trigger_webhook)

def send_email_alert(alerts):
    for alert in alerts:
        if alert['severity'] == 'high':
            print(f"Sending email: {alert['message']}")

# Start monitoring
analytics_engine.start_realtime_processing()
```

