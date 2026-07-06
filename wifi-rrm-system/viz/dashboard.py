"""
WiFi RRM Dashboard System.

Provides comprehensive dashboard interfaces for real-time monitoring,
analytics visualization, and interactive exploration of WiFi performance data.
"""

import threading
import time
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
from pathlib import Path
import logging
import json

from .charts import PlotlyEngine
from ..analytics.engine import AnalyticsEngine
from ..config.settings import Settings


class Dashboard:
    """
    Base dashboard class providing common dashboard functionality.

    Handles data updates, refresh cycles, and export capabilities.
    """

    def __init__(self, analytics_engine: AnalyticsEngine,
                 viz_config: 'VisualizationConfig'):
        self.analytics = analytics_engine
        self.config = viz_config
        self.chart_engine = PlotlyEngine(viz_config)
        self.logger = logging.getLogger(__name__)

        # Dashboard state
        self.last_update = datetime.now()
        self.refresh_callbacks: List[Callable] = []
        self.dashboard_data: Dict[str, Any] = {}

        # Real-time updates
        self.real_time_enabled = True
        self.update_thread: Optional[threading.Thread] = None
        self.stop_updates = threading.Event()

    def add_refresh_callback(self, callback: Callable) -> None:
        """Add callback for data refresh events."""
        self.refresh_callbacks.append(callback)

    def remove_refresh_callback(self, callback: Callable) -> None:
        """Remove refresh callback."""
        self.refresh_callbacks.remove(callback)

    def refresh_data(self) -> None:
        """Refresh dashboard data."""
        self._update_data()
        self.last_update = datetime.now()

        # Trigger callbacks
        for callback in self.refresh_callbacks:
            try:
                callback(self.dashboard_data)
            except Exception as e:
                self.logger.error(f"Refresh callback error: {e}")

    def _update_data(self) -> None:
        """Update dashboard data - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _update_data")

    def generate_dashboard_html(self, title: str = "WiFi RRM Dashboard",
                              refresh_interval: int = 30) -> str:
        """
        Generate complete HTML dashboard with embedded charts.

        Returns HTML string that can be saved to file or served directly.
        """
        # Create main dashboard figures
        figures = self._create_dashboard_figures()

        # Build HTML with embedded plots
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            f"<title>{title}</title>",
            "<script src='https://cdn.plot.ly/plotly-latest.min.js'></script>",
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 20px; }",
            ".dashboard-container { max-width: 1400px; margin: 0 auto; }",
            ".chart-container { margin-bottom: 30px; border: 1px solid #ddd; padding: 15px; border-radius: 5px; }",
            ".dashboard-header { text-align: center; margin-bottom: 30px; }",
            ".last-updated { color: #666; font-size: 14px; }",
            "</style>",
            f"<meta http-equiv='refresh' content='{refresh_interval}'>",
            "</head>",
            "<body>",
            "<div class='dashboard-container'>",
            f"<div class='dashboard-header'><h1>{title}</h1>",
            f"<div class='last-updated'>Last updated: {self.last_update.strftime('%Y-%m-%d %H:%M:%S')}</div></div>"
        ]

        # Add charts
        for i, figure in enumerate(figures, 1):
            chart_html = figure.to_html(
                full_html=False,
                include_plotlyjs=False,
                config={'responsive': True}
            )
            html_parts.append(
                f"<div class='chart-container'><div id='chart-{i}'>{chart_html}</div></div>"
            )

        # Add system info
        health_score = self.analytics.get_system_health_score()
        alerts = self.analytics.get_system_alerts()

        html_parts.extend([
            "<div class='chart-container'>",
            "<h3>System Status</h3>",
            f"<p><strong>Health Score:</strong> {health_score:.2%}</p>",
            f"<p><strong>Active Alerts:</strong> {len(alerts)}</p>",
            "<p><strong>Analysis Engine:</strong> Running</p>",
            "</div>",
            "</div>",
            "</body>",
            "</html>"
        ])

        return "\n".join(html_parts)

    def _create_dashboard_figures(self) -> List[Any]:
        """Create dashboard figures - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _create_dashboard_figures")

    def export_dashboard(self, output_path: str,
                        formats: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Export entire dashboard to multiple formats.

        Returns dictionary mapping format names to file paths.
        """
        if formats is None:
            formats = self.config.export_formats

        output_files = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"wifi_rrm_dashboard_{timestamp}"

        # HTML export
        if 'html' in formats:
            html_content = self.generate_dashboard_html(refresh_interval=0)
            html_file = f"{output_path}/{base_filename}.html"

            Path(output_path).mkdir(parents=True, exist_ok=True)
            with open(html_file, 'w', encoding='utf-8') as f:
                f.write(html_content)

            output_files['html'] = html_file

        # Individual chart exports
        figures = self._create_dashboard_figures()
        for i, figure in enumerate(figures, 1):
            chart_title = figure.layout.title.text if figure.layout.title else f"Chart_{i}"
            chart_filename = f"{output_path}/{base_filename}_{i}"

            chart_files = self.chart_engine.export_chart(figure, chart_filename, formats)
            output_files.update({f"{key}_{i}": path for key, path in chart_files.items()})

        return output_files

    def start_auto_refresh(self, interval_seconds: int = None) -> None:
        """Start automatic dashboard refresh."""
        if interval_seconds is None:
            interval_seconds = self.config.refresh_interval_seconds

        if self.update_thread and self.update_thread.is_alive():
            return

        self.stop_updates.clear()
        self.update_thread = threading.Thread(
            target=self._auto_refresh_loop,
            args=(interval_seconds,),
            daemon=True
        )
        self.update_thread.start()

    def stop_auto_refresh(self) -> None:
        """Stop automatic dashboard refresh."""
        self.stop_updates.set()
        if self.update_thread:
            self.update_thread.join(timeout=5)

    def _auto_refresh_loop(self, interval: int) -> None:
        """Automatic refresh loop."""
        while not self.stop_updates.is_set():
            try:
                time.sleep(interval)
                if not self.stop_updates.is_set():
                    self.refresh_data()
            except Exception as e:
                self.logger.error(f"Auto-refresh error: {e}")


class AcceptanceDashboard(Dashboard):
    """
    Device acceptance monitoring dashboard.

    Shows acceptance rates, rejection reasons, channel performance,
    and temporal trends for device onboarding.
    """

    def __init__(self, analytics_engine: AnalyticsEngine,
                 viz_config: 'VisualizationConfig'):
        super().__init__(analytics_engine, viz_config)
        self.refresh_data()

    def _update_data(self) -> None:
        """Update acceptance metrics data."""
        self.dashboard_data.update({
            'acceptance_report': self.analytics.get_acceptance_analytics(cache=False),
            'performance_metrics': self.analytics.get_performance_metrics()
        })

    def _create_dashboard_figures(self) -> List[Any]:
        """Create acceptance dashboard figures."""
        figures = []

        # Acceptance rate trends
        acceptance_data = self.dashboard_data.get('acceptance_report', {})
        trend_chart = self.chart_engine.create_acceptance_rate_chart(acceptance_data)
        figures.append(trend_chart)

        # Channel performance breakdown (if available)
        if 'by_channel' in acceptance_data.get('performance_by_channel', {}):
            channel_data = acceptance_data['performance_by_channel']['by_channel']
            channel_chart = self._create_channel_performance_chart(channel_data)
            figures.append(channel_chart)

        # Additional metrics charts
        metrics_chart = self._create_acceptance_metrics_chart(acceptance_data)
        figures.append(metrics_chart)

        return figures

    def _create_channel_performance_chart(self, channel_data: Dict[str, Any]) -> Any:
        """Create channel performance visualization."""
        # Extract channel performance data
        channels = []
        success_rates = []
        attempt_counts = []

        for channel, metrics in channel_data.items():
            channels.append(f"Channel {channel}")
            success_rates.append(metrics.get('mean', 0) * 100)  # Convert to percentage
            attempt_counts.append(metrics.get('count', 0))

        fig = self.chart_engine.create_histogram_distribution(
            success_rates,
            title="Channel Performance Distribution",
            x_label="Success Rate (%)",
            y_label="Frequency"
        )

        return fig

    def _create_acceptance_metrics_chart(self, acceptance_data: Dict[str, Any]) -> Any:
        """Create comprehensive acceptance metrics chart."""
        # Create subplots for various metrics
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Key Metrics", "Trends"],
            specs=[[{"type": "indicator"}, {"type": "bar"}]]
        )

        # Key metrics indicators
        overall_metrics = acceptance_data.get('overall_metrics', {})
        acceptance_rate = overall_metrics.get('acceptance_rate', 0)

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=acceptance_rate * 100,
                title={"text": "Acceptance Rate"},
                gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "darkblue"}},
                domain={'row': 0, 'column': 0}
            ),
            row=1, col=1
        )

        # Rejection reasons bar chart
        rejection_reasons = acceptance_data.get('rejection_breakdown', {})
        if rejection_reasons:
            reasons = list(rejection_reasons.keys())
            counts = list(rejection_reasons.values())

            fig.add_trace(
                go.Bar(
                    x=reasons,
                    y=counts,
                    name="Rejection Count",
                    marker_color='red'
                ),
                row=1, col=2
            )

        fig.update_layout(
            height=self.config.height,
            width=self.config.width,
            title="Acceptance Metrics Overview"
        )

        return fig


class DiagnosticsDashboard(Dashboard):
    """
    Network diagnostics dashboard.

    Shows MCS analysis, retry patterns, signal quality metrics,
    and performance diagnostics across the network.
    """

    def __init__(self, analytics_engine: AnalyticsEngine,
                 viz_config: 'VisualizationConfig'):
        super().__init__(analytics_engine, viz_config)
        self.refresh_data()

    def _update_data(self) -> None:
        """Update diagnostics data."""
        self.dashboard_data.update({
            'diagnostic_report': self.analytics.get_diagnostic_analytics(cache=False),
            'performance_metrics': self.analytics.get_performance_metrics()
        })

    def _create_dashboard_figures(self) -> List[Any]:
        """Create diagnostics dashboard figures."""
        figures = []

        # Diagnostic heatmap
        diagnostic_data = self.dashboard_data.get('diagnostic_report', {})
        heatmap = self.chart_engine.create_diagnostic_heatmap(diagnostic_data)
        figures.append(heatmap)

        # MCS distribution
        mcs_analysis = diagnostic_data.get('mcs_analysis', {})
        if 'distribution' in mcs_analysis:
            mcs_chart = self._create_mcs_distribution_chart(mcs_analysis['distribution'])
            figures.append(mcs_chart)

        # Performance overview
        perf_metrics = diagnostic_data.get('performance_metrics', {})
        perf_chart = self._create_performance_summary_chart(perf_metrics)
        figures.append(perf_chart)

        return figures

    def _create_mcs_distribution_chart(self, mcs_distribution: Dict[int, int]) -> Any:
        """Create MCS index distribution chart."""
        return self.chart_engine.create_histogram_distribution(
            list(mcs_distribution.values()),
            title="MCS Index Distribution",
            x_label="MCS Index",
            y_label="Frequency"
        )

    def _create_performance_summary_chart(self, perf_metrics: Dict[str, Any]) -> Any:
        """Create performance summary dashboard."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "Signal Quality",
                "Throughput Performance",
                "Error Rates",
                "Connection Stability"
            ]
        )

        # Signal quality gauges
        rssi_stats = perf_metrics.get('rssi_stats', {})
        snr_stats = perf_metrics.get('snr_stats', {})

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=rssi_stats.get('mean', -70),
                title={"text": "Avg RSSI (dBm)"},
                gauge={'axis': {'range': [-90, -30]}},
                domain={'row': 0, 'column': 0}
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=snr_stats.get('mean', 20),
                title={"text": "Avg SNR (dB)"},
                gauge={'axis': {'range': [0, 40]}},
                domain={'row': 0, 'column': 1}
            ),
            row=1, col=2
        )

        # Throughput histogram
        throughput_stats = perf_metrics.get('throughput_stats', {})
        fig.add_trace(
            go.Bar(
                x=["Throughput"],
                y=[throughput_stats.get('mean', 0)],
                name="Avg Throughput (Mbps)",
                marker_color='green'
            ),
            row=2, col=1
        )

        # Error rate indicators
        packet_loss = perf_metrics.get('packet_loss_stats', {}).get('mean', 0)
        retransmission = perf_metrics.get('retransmission_stats', {}).get('mean', 0)

        fig.add_trace(
            go.Bar(
                x=["Packet Loss", "Retransmission"],
                y=[packet_loss * 100, retransmission * 100],
                name="Error Rates (%)",
                marker_color=['orange', 'red']
            ),
            row=2, col=2
        )

        fig.update_layout(height=self.config.height, width=self.config.width)
        return fig


class NeighborRankingDashboard(Dashboard):
    """
    Neighbor ranking and 802.11k monitoring dashboard.

    Shows neighbor AP performance, ranking algorithms, channel diversity,
    and transition success matrices.
    """

    def __init__(self, analytics_engine: AnalyticsEngine,
                 viz_config: 'VisualizationConfig'):
        super().__init__(analytics_engine, viz_config)
        self.refresh_data()

    def _update_data(self) -> None:
        """Update neighbor ranking data."""
        self.dashboard_data.update({
            'neighbor_report': self.analytics.get_success_matrix_analytics(cache=False),
            'performance_metrics': self.analytics.get_performance_metrics()
        })

    def _create_dashboard_figures(self) -> List[Any]:
        """Create neighbor ranking dashboard figures."""
        figures = []

        # Success matrix visualization
        matrix_data = self.dashboard_data.get('neighbor_report', {})
        matrix_chart = self.chart_engine.create_success_matrix_visualization(matrix_data)
        figures.append(matrix_chart)

        # Add placeholder for neighbor rankings (would need actual neighbor data)
        # ranking_chart = self.chart_engine.create_neighbor_ranking_chart({})
        # figures.append(ranking_chart)

        return figures


class SystemHealthDashboard(Dashboard):
    """
    Overall system health dashboard.

    Combines all metrics into a comprehensive view of system performance,
    with alerts, trends, and component status.
    """

    def __init__(self, analytics_engine: AnalyticsEngine,
                 viz_config: 'VisualizationConfig'):
        super().__init__(analytics_engine, viz_config)
        self.system_components = {
            'acceptance_engine': {'status': 'Unknown', 'score': 0.0},
            'diagnostic_engine': {'status': 'Unknown', 'score': 0.0},
            'neighbor_ranking': {'status': 'Unknown', 'score': 0.0},
            'data_pipeline': {'status': 'Unknown', 'score': 0.0}
        }
        self.refresh_data()

    def _update_data(self) -> None:
        """Update system health data."""
        health_score = self.analytics.get_system_health_score()
        alerts = self.analytics.get_system_alerts()
        perf_metrics = self.analytics.get_performance_metrics()

        # Update component status
        acceptance_report = self.analytics.get_acceptance_analytics(cache=False)
        diagnostic_report = self.analytics.get_diagnostic_analytics(cache=False)

        acceptance_rate = acceptance_report.get('overall_metrics', {}).get('acceptance_rate', 0)
        avg_connection_quality = diagnostic_report.get('performance_metrics', {}).get('average_connection_quality', 0)

        self.system_components['acceptance_engine']['score'] = acceptance_rate
        self.system_components['acceptance_engine']['status'] = 'Good' if acceptance_rate > 0.7 else 'Warning' if acceptance_rate > 0.5 else 'Critical'

        self.system_components['diagnostic_engine']['score'] = avg_connection_quality
        self.system_components['diagnostic_engine']['status'] = 'Good' if avg_connection_quality > 0.7 else 'Warning' if avg_connection_quality > 0.5 else 'Critical'

        self.system_components['data_pipeline']['score'] = min(1.0, len(perf_metrics.get('pipeline_stats', {}).get('queue_length', 0)) / 100)
        self.system_components['data_pipeline']['status'] = 'Good' if self.system_components['data_pipeline']['score'] > 0.1 else 'Warning'

        self.dashboard_data.update({
            'overall_score': health_score,
            'components': self.system_components,
            'alerts': alerts,
            'trends': self._generate_trends_data(),
            'performance': perf_metrics
        })

    def _create_dashboard_figures(self) -> List[Any]:
        """Create system health dashboard figures."""
        figures = []

        health_chart = self.chart_engine.create_system_health_dashboard(self.dashboard_data)
        figures.append(health_chart)

        return figures

    def _generate_trends_data(self) -> List[Dict[str, Any]]:
        """Generate historical trends data."""
        # In a real implementation, this would pull from historical data
        # For now, return sample trend data
        trends = []
        base_time = datetime.now() - timedelta(hours=24)

        for i in range(24):
            timestamp = (base_time + timedelta(hours=i)).isoformat()
            # Simulate trending improvement
            score = min(0.9, 0.5 + i * 0.02 + (1 if i > 12 else 0))  # Jump at hour 12

            trends.append({
                'timestamp': timestamp,
                'score': score,
                'alerts': max(0, 5 - i // 5)  # Reduce alerts over time
            })

        return trends
