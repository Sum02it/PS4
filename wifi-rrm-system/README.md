# WiFi RRM Monitoring System

A comprehensive WiFi Radio Resource Management (RRM) monitoring and analytics platform with real-time diagnostics, 802.11k neighbor ranking, and device acceptance tracking.

## 🚀 Features

### Core Capabilities
- **Device Acceptance Tracking** - Monitor client onboarding, acceptance rates, rejection analytics
- **802.11k Neighbor Ranking** - Simple RSSI+load and ML-enhanced ranking algorithms
- **Multi-metric Diagnostics** - MCS analysis, ACK timing, retry asymmetry detection
- **Real-time Dashboards** - Interactive visualizations with Plotly
- **Statistical Analytics** - Wilson confidence intervals, comprehensive metrics

### Technical Standards
- IEEE 802.11k/v/r compliance for roaming and measurements
- Statistical rigor with proper confidence intervals
- Performance optimized with batch processing and caching
- Production-ready with comprehensive error handling

## 📦 Installation

```bash
# Clone the repository
git clone <repository-url>
cd wifi-rrm-system/

# Install dependencies
pip install -r requirements.txt
```

## 🎯 Quick Start

### Generate Sample Data
```bash
python main.py --generate-data --events 1000 --hours 24
```

### Run Analytics
```bash
python main.py --analyze
```

### Launch Dashboard
```bash
python main.py --dashboard
```

## 📊 Generated Outputs

The system produces:
- **CSV Logs** - Event data with timestamps and measurements
- **JSON Metrics** - Statistical summaries and analytics
- **HTML Dashboards** - Interactive visualizations
- **Diagnostic Reports** - Performance analysis and recommendations

## 🏗️ System Architecture

```
wifi-rrm-system/
├── config/
│   ├── settings.py       # Configuration management
│   └── __init__.py
├── models/
│   ├── events.py         # Event data models
│   ├── identity.py       # Device identity management
│   ├── neighbor.py       # 802.11k neighbor models
│   └── __init__.py
├── analytics/
│   ├── metrics.py        # Statistical analysis engine
│   ├── engine.py         # Main analytics pipeline
│   └── __init__.py
├── viz/
│   ├── dashboard.py      # Web dashboard
│   ├── charts.py         # Chart generation
│   └── __init__.py
├── utils/
│   ├── validation.py     # Data validation
│   ├── physics.py        # WiFi physics models
│   ├── helpers.py        # Utility functions
│   └── __init__.py
├── scripts/
│   ├── generate_events.py     # Event data generation
│   ├── generate_diagnostics.py # Diagnostic data generation
│   └── __init__.py
├── tests/
│   ├── test_events.py         # Event model tests
│   ├── test_metrics.py        # Metrics calculation tests
│   ├── test_neighors.py       # Neighbor ranking tests
│   ├── test_validation.py     # Validation tests
│   └── __init__.py
├── main.py               # CLI entry point
└── README.md            # This file
```

## 🔧 Configuration

Configure the system via `config/settings.py`:

```python
from config.settings import Settings

config = Settings(
    monitoring_enabled=True,
    collection_interval_seconds=60,
    data={
        'batch_size': 1000,
        'max_workers': 4,
        'retention_days': 90
    }
)
```

## 📈 Analytics Modules

### Acceptance Metrics
```python
from analytics.metrics import MetricsEngine

engine = MetricsEngine()
# Process acceptance events
report = engine.get_acceptance_report()
print(f"Acceptance Rate: {report['overall_metrics']['acceptance_rate']:.2%}")
```

### Neighbor Ranking
```python
from models.neighbor import NeighborRanking

ranking = NeighborRanking.rank_by_multi_metric(neighbors)
top_neighbor = ranking.top_neighbor
```

### Diagnostics
```python
from models.events import DiagnosticEvent

# Check for performance issues
if event.connection_quality_score < 0.7:
    print("Performance optimization needed")
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
python -m pytest tests/
```

### Key Test Coverage
- Event model validation
- Statistical calculations
- Neighbor ranking algorithms
- Data validation utilities
- Performance metrics

## 📋 API Reference

### Core Classes

#### Event Models
- `AcceptanceEvent` - Device connection events
- `NeighborReportEvent` - 802.11k neighbor reports
- `DiagnosticEvent` - Performance diagnostics

#### Analytics
- `MetricsEngine` - Statistical analysis engine
- `AnalyticsEngine` - Main processing pipeline
- `AcceptanceMetrics` - Acceptance rate analytics

#### Configuration
- `Settings` - Main configuration class

## 🔍 Monitoring & Diagnostics

### Key Metrics Tracked
- Device acceptance/rejection rates
- Channel utilization per AP
- Signal quality (RSSI, SNR)
- MCS index distribution
- Retry rates and asymmetry detection
- QoS performance per priority queue

### Alert System
Automatic alerts for:
- Low acceptance rates (<70%)
- High retry asymmetry (>30%)
- Performance issue detection (>40% affected)

## 📊 Data Formats

### Event CSV Format
```csv
timestamp,event_type,source_device,target_device,status,rssi_dbm,snr_db,throughput_mbps,packet_loss_rate,channel_utilization_percent
```

### Metrics JSON Format
```json
{
  "acceptance_rate": 0.85,
  "confidence_intervals": [0.82, 0.88],
  "total_events": 1500,
  "rejection_reasons": {
    "authentication_failed": 25,
    "capability_mismatch": 10
  }
}
```

## 🚀 Performance Optimization

- **Batch Processing** - Events processed in configurable batches
- **Concurrent Execution** - Multi-threaded analytics pipeline
- **Result Caching** - TTL-based caching for repeated queries
- **Memory Management** - Automatic cleanup of expired data

## 🛠️ Development

### Adding New Event Types
1. Define event class in `models/events.py`
2. Add processing logic in `analytics/engine.py`
3. Update configuration in `config/settings.py`
4. Add tests in `tests/`

### Custom Dashboards
1. Extend `viz/charts.py` with new chart types
2. Update `viz/dashboard.py` layout
3. Configure data sources in analytics pipeline

## 📝 License

This project is licensed under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add comprehensive tests
4. Ensure all tests pass
5. Submit a pull request

## 🆘 Troubleshooting

**Dashboard not loading**: Check if port 8050 is available
**Analytics errors**: Verify event data formats
**Memory issues**: Reduce batch sizes in configuration

## 📊 Sample Outputs

The system generates:
- Real-time acceptance rate charts
- Channel utilization heatmaps
- MCS distribution histograms
- Neighbor ranking visualizations
- Performance diagnostic summaries

