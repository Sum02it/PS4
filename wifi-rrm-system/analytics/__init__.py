"""
Analytics engine for WiFi RRM monitoring.

Provides metrics computation, success matrix analysis, and data pipeline
capabilities with statistical rigor and performance optimization.
"""

from .engine import AnalyticsEngine
from .metrics import MetricsEngine

__all__ = ['AnalyticsEngine', 'MetricsEngine']
