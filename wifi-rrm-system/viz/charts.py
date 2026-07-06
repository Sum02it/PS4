"""
Chart generation engine for WiFi RRM visualizations.

Provides Plotly-based interactive charts for acceptance metrics, neighbor rankings,
and diagnostic data with statistical visualizations and export capabilities.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
from pathlib import Path
import json

from ..config.settings import VisualizationConfig


class ChartEngine:
    """
    Base chart generation engine providing common functionality.

    Supports multiple chart types and export formats with standardized
    theming and performance optimizations.
    """

    def __init__(self, config: VisualizationConfig):
        self.config = config
        self.theme = self._get_plotly_theme()
        self.template = self._create_template()

    def _get_plotly_theme(self) -> str:
        """Map config theme to Plotly theme."""
        theme_map = {
            "plotly_white": "plotly_white",
            "plotly_dark": "plotly_dark",
            "ggplot2": "ggplot2",
            "seaborn": "seaborn",
            "simple_white": "simple_white",
            "plotly": "plotly",
            "presentation": "presentation"
        }
        return theme_map.get(self.config.theme, "plotly_white")

    def _create_template(self) -> go.layout.Template:
        """Create custom template based on configuration."""
        return go.layout.Template(
            layout=go.Layout(
                font=dict(
                    family=self.config.font_family,
                    size=self.config.font_size,
                    color="black"
                ),
                showlegend=self.config.show_legend,
                title=dict(
                    x=0.5,
                    xanchor="center",
                    font=dict(size=self.config.font_size + 4)
                ),
                margin=dict(l=50, r=50, t=50, b=50),
                paper_bgcolor="white",
                plot_bgcolor="white"
            )
        )

    def add_confidence_interval(self, fig: go.Figure, x_values: List[Any],
                               mean_values: List[float], ci_lower: List[float],
                               ci_upper: List[float], color: str = "blue",
                               name: str = "Confidence Interval") -> go.Figure:
        """
        Add confidence interval bands to a plot.

        Uses filled area plots to show confidence bounds around mean values.
        """
        # Add upper bound
        fig.add_trace(go.Scatter(
            x=x_values + x_values[::-1],
            y=ci_upper + ci_lower[::-1],
            fill='toself',
            fillcolor=f'rgba({self._hex_to_rgb(color)}, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name=f"{name} CI",
            showlegend=True
        ))

        # Add mean line
        fig.add_trace(go.Scatter(
            x=x_values,
            y=mean_values,
            mode='lines',
            line=dict(color=color, width=2),
            name=name
        ))

        return fig

    def _hex_to_rgb(self, hex_color: str) -> str:
        """Convert hex color to RGB string."""
        hex_color = hex_color.lstrip('#')
        if len(hex_color) == 3:
            hex_color = hex_color * 2
        return f"{int(hex_color[0:2], 16)}, {int(hex_color[2:4], 16)}, {int(hex_color[4:6], 16)}"

    def export_chart(self, fig: go.Figure, filename: str,
                    formats: List[str] = None) -> Dict[str, str]:
        """Export chart to multiple formats."""
        if formats is None:
            formats = self.config.export_formats

        output_files = {}
        base_path = Path(filename).parent
        base_name = Path(filename).stem

        base_path.mkdir(parents=True, exist_ok=True)

        for fmt in formats:
            if fmt.lower() == "html":
                output_file = base_path / f"{base_name}.html"
                fig.write_html(str(output_file))
            elif fmt.lower() == "png":
                output_file = base_path / f"{base_name}.png"
                fig.write_image(str(output_file))
            elif fmt.lower() == "svg":
                output_file = base_path / f"{base_name}.svg"
                fig.write_image(str(output_file))
            elif fmt.lower() == "json":
                output_file = base_path / f"{base_name}.json"
                fig.write_json(str(output_file))

            output_files[fmt] = str(output_file)

        return output_files


class PlotlyEngine(ChartEngine):
    """Plotly-specific chart engine with WiFi RRM specific visualizations."""

    def __init__(self, config: VisualizationConfig):
        super().__init__(config)

    def create_acceptance_rate_chart(self, data: Dict[str, Any],
                                   time_range: Optional[timedelta] = None) -> go.Figure:
        """
        Create acceptance rate trend chart with confidence intervals.

        Shows acceptance rate over time with Wilson confidence intervals
        and rejection reason breakdowns.
        """
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=["Acceptance Rate Trends", "Rejection Reasons"],
            row_heights=[0.7, 0.3],
            specs=[[{"secondary_y": False}], [{"type": "bar"}]]
        )

        # Process time series data
        if 'time_series' in data:
            dates = []
            rates = []
            ci_lower = []
            ci_upper = []

            for ts_data in data['time_series']:
                if time_range:
                    timestamp = datetime.fromisoformat(ts_data['timestamp'])
                    if datetime.now() - timestamp > time_range:
                        continue

                dates.append(ts_data['timestamp'])
                rates.append(ts_data.get('acceptance_rate', 0))
                ci_lower.append(ts_data.get('ci_lower', 0))
                ci_upper.append(ts_data.get('ci_upper', 1))

            # Add confidence interval
            if dates and rates:
                fig.add_trace(
                    go.Scatter(
                        x=dates + dates[::-1],
                        y=ci_upper + ci_lower[::-1],
                        fill='toself',
                        fillcolor='rgba(0, 123, 255, 0.2)',
                        line=dict(color='rgba(255,255,255,0)'),
                        name="95% CI"
                    ),
                    row=1, col=1
                )

                # Add trend line
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=rates,
                        mode='lines+markers',
                        line=dict(color='blue', width=2),
                        marker=dict(size=6),
                        name="Acceptance Rate"
                    ),
                    row=1, col=1
                )

        # Add rejection reasons breakdown
        if 'rejection_reasons' in data:
            reasons = list(data['rejection_reasons'].keys())
            counts = list(data['rejection_reasons'].values())

            fig.add_trace(
                go.Bar(
                    x=reasons,
                    y=counts,
                    name="Rejection Count",
                    marker_color='red'
                ),
                row=2, col=1
            )

        fig.update_layout(
            height=self.config.height,
            width=self.config.width,
            template=self.template,
            title="WiFi Device Acceptance Analysis"
        )

        fig.update_xaxes(title_text="Time", row=1, col=1)
        fig.update_yaxes(title_text="Acceptance Rate", row=1, col=1)
        fig.update_xaxes(title_text="Rejection Reason", row=2, col=1)
        fig.update_yaxes(title_text="Count", row=2, col=1)

        return fig

    def create_neighbor_ranking_chart(self, ranking_data: Dict[str, Any],
                                    algorithm: str = "multi_metric") -> go.Figure:
        """
        Create neighbor ranking visualization.

        Shows neighbor AP rankings with signal strength, load metrics,
        and ranking scores using radar or bar charts.
        """
        neighbors = ranking_data.get('rankings', {})

        if not neighbors:
            return go.Figure(layout_title="No neighbor data available")

        # Extract ranking scores
        bssids = []
        scores = []
        rssi_values = []
        load_values = []

        for bssid, info in neighbors.items():
            bssids.append(bssid[:8] + "...")  # Truncate for display
            scores.append(info.get('ranking_score', 0))
            rssi_values.append(info.get('rssi', -90))
            load_values.append(info.get('load', 0))

        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Ranking Scores", "Signal Metrics"],
            specs=[[{"type": "bar"}, {"type": "scatter"}]]
        )

        # Ranking scores bar chart
        fig.add_trace(
            go.Bar(
                x=bssids,
                y=scores,
                name="Ranking Score",
                marker_color='green'
            ),
            row=1, col=1
        )

        # Signal strength vs load scatter plot
        fig.add_trace(
            go.Scatter(
                x=rssi_values,
                y=load_values,
                mode='markers+text',
                text=bssids,
                textposition="top center",
                marker=dict(
                    size=10,
                    color=scores,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Ranking Score")
                ),
                name="Signal vs Load"
            ),
            row=1, col=2
        )

        fig.update_layout(
            height=self.config.height,
            width=self.config.width,
            template=self.template,
            title=f"802.11k Neighbor Ranking - {algorithm}"
        )

        fig.update_xaxes(title_text="Neighbor APs", row=1, col=1)
        fig.update_yaxes(title_text="Ranking Score", row=1, col=1)
        fig.update_xaxes(title_text="RSSI (dBm)", row=1, col=2)
        fig.update_yaxes(title_text="Channel Load (%)", row=1, col=2)

        return fig

    def create_diagnostic_heatmap(self, diagnostic_data: Dict[str, Any]) -> go.Figure:
        """
        Create diagnostic performance heatmap.

        Shows MCS distributions, retry patterns, and connection quality
        metrics in a comprehensive heatmap visualization.
        """
        metrics = []
        devices = []
        values = []

        # Process diagnostic metrics
        for device, device_data in diagnostic_data.items():
            devices.append(device[:12] + "...")  # Truncate device IDs

            # Connection quality score
            metrics.append("Quality Score")
            values.append(device_data.get('connection_quality_score', 0.5))

            # Performance metrics
            metrics.append("Throughput")
            values.append(device_data.get('throughput_mbps', 0) / 100)  # Normalize

            metrics.append("Packet Loss")
            values.append(device_data.get('packet_loss_rate', 0))

            metrics.append("MCS Index")
            values.append(device_data.get('mcs_index', 0) / 10)  # Normalize to 0-1

            metrics.append("Signal Strength")
            rssi = device_data.get('rssi_dbm', -90)
            values.append(max(0, (rssi + 90) / 60))  # Normalize -90dBm to -30dBm

        # Create heatmap data structure
        heatmap_data = []
        unique_metrics = list(set(metrics))
        unique_devices = list(set(devices))

        for metric in unique_metrics:
            row_data = []
            for device in unique_devices:
                # Find corresponding value
                try:
                    idx = metrics.index(metric)  # This is simplistic - needs proper indexing
                    row_data.append(values[idx])
                except:
                    row_data.append(0.0)
            heatmap_data.append(row_data)

        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=unique_devices,
            y=unique_metrics,
            colorscale='RdYlGn',
            text=[[f'{val:.2f}' for val in row] for row in heatmap_data],
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))

        fig.update_layout(
            height=self.config.height * 1.2,
            width=self.config.width,
            template=self.template,
            title="WiFi Diagnostic Performance Heatmap",
            xaxis_title="Devices",
            yaxis_title="Metrics"
        )

        return fig

    def create_success_matrix_visualization(self, matrix_data: Dict[str, Any]) -> go.Figure:
        """
        Create success matrix transition visualization.

        Shows success rates between AP transitions using chord diagram
        or matrix heatmap representation.
        """
        matrix = matrix_data.get('matrix', {})

        if not matrix:
            return go.Figure(layout_title="No transition data available")

        # Extract APs and success rates
        source_aps = list(matrix.keys())
        target_aps = list(set(target for sources in matrix.values()
                             for target in sources.keys()))

        # Create success rate matrix
        success_matrix = []
        for source in source_aps:
            row = []
            for target in target_aps:
                if source in matrix and target in matrix[source]:
                    success_rate = matrix[source][target].get('success_rate', 0)
                    row.append(success_rate * 100)  # Convert to percentage
                else:
                    row.append(0)
            success_matrix.append(row)

        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=success_matrix,
            x=[ap[:8] + "..." for ap in target_aps],
            y=[ap[:8] + "..." for ap in source_aps],
            colorscale='Blues',
            text=[[f'{val:.1f}%' for val in row] for row in success_matrix],
            texttemplate='%{text}',
            textfont={"size": 8},
            hoverongaps=False
        ))

        fig.update_layout(
            height=self.config.height,
            width=self.config.width,
            template=self.template,
            title="AP Transition Success Matrix",
            xaxis_title="Target AP",
            yaxis_title="Source AP"
        )

        return fig

    def create_system_health_dashboard(self, health_data: Dict[str, Any]) -> go.Figure:
        """
        Create comprehensive system health dashboard.

        Combines multiple metrics in a single dashboard view with KPIs,
        trends, and alert indicators.
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "System Health Score",
                "Component Status",
                "Active Alerts",
                "Trend Analysis"
            ],
            specs=[
                [{"type": "indicator"}, {"type": "table"}],
                [{"type": "bar"}, {"type": "scatter"}]
            ]
        )

        # Health score gauge
        health_score = health_data.get('overall_score', 0.5)
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=health_score * 100,
                title={"text": "System Health"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ),
            row=1, col=1
        )

        # Component status table
        components = health_data.get('components', {})
        if components:
            component_names = list(components.keys())
            statuses = [components[name].get('status', 'Unknown') for name in component_names]
            scores = [components[name].get('score', 0) for name in component_names]

            fig.add_trace(
                go.Table(
                    header=dict(values=['Component', 'Status', 'Score'],
                              fill_color='paleturquoise',
                              align='left'),
                    cells=dict(values=[component_names, statuses, scores],
                             fill_color='lavender',
                             align='left')
                ),
                row=1, col=2
            )

        # Alerts chart
        alerts = health_data.get('alerts', [])
        if alerts:
            severities = [alert.get('severity', 'low') for alert in alerts]
            severity_counts = {}
            for sev in severities:
                severity_counts[sev] = severity_counts.get(sev, 0) + 1

            fig.add_trace(
                go.Bar(
                    x=list(severity_counts.keys()),
                    y=list(severity_counts.values()),
                    marker_color=['green', 'yellow', 'orange', 'red'],
                    name="Alert Count"
                ),
                row=2, col=1
            )

        # Trend analysis
        trends = health_data.get('trends', [])
        if trends:
            timestamps = [t['timestamp'] for t in trends if 'timestamp' in t]
            scores = [t.get('score', 0) for t in trends]

            fig.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=scores,
                    mode='lines+markers',
                    line=dict(color='blue'),
                    name="Health Trend"
                ),
                row=2, col=2
            )

        fig.update_layout(
            height=self.config.height * 1.2,
            width=self.config.width * 1.5,
            template=self.template,
            title="WiFi RRM System Health Dashboard"
        )

        return fig

    def create_histogram_distribution(self, data: List[float],
                                    title: str = "Distribution",
                                    x_label: str = "Value",
                                    y_label: str = "Frequency",
                                    bins: int = 20) -> go.Figure:
        """Create histogram with distribution curve."""
        fig = go.Figure()

        # Add histogram
        fig.add_trace(go.Histogram(
            x=data,
            nbinsx=bins,
            name="Frequency",
            opacity=0.7,
            marker_color='lightblue'
        ))

        # Add distribution curve if enough data
        if len(data) >= 10:
            # Kernel density estimation would be ideal, but use simple approximation
            hist, bin_edges = np.histogram(data, bins=bins, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            fig.add_trace(go.Scatter(
                x=bin_centers,
                y=hist,
                mode='lines',
                line=dict(color='blue', width=2),
                name="Density Curve"
            ))

        fig.update_layout(
            height=self.config.height,
            width=self.config.width,
            template=self.template,
            title=title,
            xaxis_title=x_label,
            yaxis_title=y_label
        )

        return fig
