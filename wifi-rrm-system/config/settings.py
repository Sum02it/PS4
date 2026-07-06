"""
Configuration settings for WiFi RRM monitoring system.
Provides centralized configuration management with validation and type safety.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path
import json


@dataclass
class DataConfig:
    """Data pipeline and storage configuration."""

    data_dir: str = "data"
    cache_dir: str = "cache"
    output_dir: str = "output"

    # Data formats
    supported_formats: List[str] = field(default_factory=lambda: ['csv', 'json', 'parquet'])

    # Batch processing
    batch_size: int = 1000
    max_workers: int = 4

    # Data retention
    retention_days: int = 90
    compression: str = "gzip"

    # Schema validation
    strict_validation: bool = True
    allow_missing_fields: bool = False

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate_paths()

    def _validate_paths(self):
        """Ensure data directories exist."""
        for path_attr in ['data_dir', 'cache_dir', 'output_dir']:
            path = getattr(self, path_attr)
            if path and not os.path.isabs(path):
                setattr(self, path_attr, os.path.join(os.getcwd(), path))

    @property
    def data_path(self) -> Path:
        """Get data directory as Path object."""
        return Path(self.data_dir)

    @property
    def cache_path(self) -> Path:
        """Get cache directory as Path object."""
        return Path(self.cache_dir)

    @property
    def output_path(self) -> Path:
        """Get output directory as Path object."""
        return Path(self.output_dir)


@dataclass
class MLConfig:
    """Machine learning configuration for neighbor ranking and analytics."""

    # Model settings
    model_type: str = "xgboost"
    model_path: str = "models/wifi_rrm_model.pkl"

    # Feature engineering
    features: List[str] = field(default_factory=lambda: [
        'rssi', 'snr', 'noise_floor', 'channel_utilization',
        'tx_power', 'retry_rate', 'throughput', 'mcs_index',
        'ack_time', 'airtime_percentage'
    ])

    # Training parameters
    train_test_split: float = 0.8
    random_state: int = 42
    cv_folds: int = 5

    # Ranking algorithm parameters
    ranking_weights: Dict[str, float] = field(default_factory=lambda: {
        'rssi': 0.3,
        'channel_load': 0.3,
        'snr': 0.2,
        'stability': 0.2
    })

    # ML model hyperparameters
    hyperparams: Dict[str, Any] = field(default_factory=lambda: {
        'xgboost': {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8
        },
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 2,
            'min_samples_leaf': 1
        }
    })

    # Performance thresholds
    min_model_accuracy: float = 0.85
    max_prediction_time_ms: int = 50


@dataclass
class VisualizationConfig:
    """Dashboard and visualization configuration."""

    # Plot settings
    theme: str = "plotly_white"
    color_palette: str = "viridis"
    width: int = 1200
    height: int = 800

    # Dashboard layout
    dashboard_rows: int = 2
    dashboard_cols: int = 3

    # Real-time updates
    refresh_interval_seconds: int = 30
    max_data_points: int = 10000

    # Export settings
    export_formats: List[str] = field(default_factory=lambda: ['html', 'png', 'svg'])
    include_timestamp: bool = True

    # Chart defaults
    font_family: str = "Arial"
    font_size: int = 12
    show_legend: bool = True

    # Performance
    enable_caching: bool = True
    max_cache_size_mb: int = 500


@dataclass
class Settings:
    """Main configuration class with all subsystems."""

    # System settings
    system_name: str = "WiFi-RRM-Monitor"
    version: str = "1.0.0"
    debug_mode: bool = False
    log_level: str = "INFO"

    # Monitoring settings
    monitoring_enabled: bool = True
    collection_interval_seconds: int = 60
    batch_window_seconds: int = 300

    # IEEE802.11 compliance
    standards_compliance: List[str] = field(default_factory=lambda: ['802.11k', '802.11v', '802.11r'])

    # Data pipeline
    data: DataConfig = field(default_factory=DataConfig)

    # Machine learning
    ml: MLConfig = field(default_factory=MLConfig)

    # Visualization
    viz: VisualizationConfig = field(default_factory=VisualizationConfig)

    # Validation ranges
    validation_ranges: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        'rssi': {'min': -100.0, 'max': -20.0},
        'snr': {'min': 0.0, 'max': 50.0},
        'channel_utilization': {'min': 0.0, 'max': 100.0},
        'throughput': {'min': 0.0, 'max': 10000.0}
    })

    def __post_init__(self):
        """Validate complete configuration."""
        self._validate_settings()

    def _validate_settings(self):
        """Validate all configuration parameters."""
        self._validate_ranges()
        self._validate_ml_config()

    def _validate_ranges(self):
        """Validate validation ranges."""
        required_ranges = ['rssi', 'snr', 'channel_utilization']
        for metric in required_ranges:
            if metric not in self.validation_ranges:
                raise ValueError(f"Missing validation range for {metric}")

            range_config = self.validation_ranges[metric]
            if range_config['min'] >= range_config['max']:
                raise ValueError(f"Invalid range for {metric}: min >= max")

    def _validate_ml_config(self):
        """Validate ML configuration parameters."""
        total_weight = sum(self.ml.ranking_weights.values())
        if not abs(total_weight - 1.0) < 1e-6:
            raise ValueError(f"Ranking weights must sum to 1.0, got {total_weight}")

    @classmethod
    def from_json(cls, config_path: str) -> 'Settings':
        """Load configuration from JSON file."""
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        return cls(**config_data)

    @classmethod
    def from_env(cls) -> 'Settings':
        """Load configuration from environment variables."""
        # Implementation would check environment variables
        # For now, return default configuration
        return cls()

    def to_json(self, config_path: str) -> None:
        """Save configuration to JSON file."""
        config_data = self._to_dict()
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)

    def _to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'system_name': self.system_name,
            'version': self.version,
            'debug_mode': self.debug_mode,
            'log_level': self.log_level,
            'monitoring_enabled': self.monitoring_enabled,
            'collection_interval_seconds': self.collection_interval_seconds,
            'batch_window_seconds': self.batch_window_seconds,
            'standards_compliance': self.standards_compliance,
            'data': {
                'data_dir': self.data.data_dir,
                'cache_dir': self.data.cache_dir,
                'output_dir': self.data.output_dir,
                'supported_formats': self.data.supported_formats,
                'batch_size': self.data.batch_size,
                'max_workers': self.data.max_workers,
                'retention_days': self.data.retention_days,
                'compression': self.data.compression,
                'strict_validation': self.data.strict_validation,
                'allow_missing_fields': self.data.allow_missing_fields
            },
            'ml': {
                'model_type': self.ml.model_type,
                'model_path': self.ml.model_path,
                'features': self.ml.features,
                'train_test_split': self.ml.train_test_split,
                'random_state': self.ml.random_state,
                'cv_folds': self.ml.cv_folds,
                'ranking_weights': self.ml.ranking_weights,
                'hyperparams': self.ml.hyperparams,
                'min_model_accuracy': self.ml.min_model_accuracy,
                'max_prediction_time_ms': self.ml.max_prediction_time_ms
            },
            'viz': {
                'theme': self.viz.theme,
                'color_palette': self.viz.color_palette,
                'width': self.viz.width,
                'height': self.viz.height,
                'dashboard_rows': self.viz.dashboard_rows,
                'dashboard_cols': self.viz.dashboard_cols,
                'refresh_interval_seconds': self.viz.refresh_interval_seconds,
                'max_data_points': self.viz.max_data_points,
                'export_formats': self.viz.export_formats,
                'include_timestamp': self.viz.include_timestamp,
                'font_family': self.viz.font_family,
                'font_size': self.viz.font_size,
                'show_legend': self.viz.show_legend,
                'enable_caching': self.viz.enable_caching,
                'max_cache_size_mb': self.viz.max_cache_size_mb
            },
            'validation_ranges': self.validation_ranges
        }


# Default configuration instance
default_config = Settings()
