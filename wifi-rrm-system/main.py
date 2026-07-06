"""
Main entry point for WiFi RRM monitoring system.

Provides command-line interface for data generation, analysis, and reporting.
"""

import argparse
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from scripts.generate_events import EventGenerator
from analytics.engine import AnalyticsEngine
from config.settings import Settings
from viz.dashboard import Dashboard


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(description="WiFi RRM Monitoring System")
    parser.add_argument('--generate-data', action='store_true', help='Generate sample data')
    parser.add_argument('--analyze', action='store_true', help='Run analytics')
    parser.add_argument('--dashboard', action='store_true', help='Launch dashboard')
    parser.add_argument('--events', type=int, default=1000, help='Number of events')
    parser.add_argument('--hours', type=int, default=24, help='Time range in hours')
    parser.add_argument('--output-dir', type=str, default='data', help='Output directory')

    args = parser.parse_args()

    if args.generate_data:
        print("Generating WiFi RRM event data...")
        generator = EventGenerator()
        result = generator.generate_dataset(args.events, args.hours, args.output_dir)
        print(f"Data generated: {result}")

    elif args.analyze:
        print("Running WiFi RRM analytics...")
        settings = Settings()
        engine = AnalyticsEngine(settings)
        print("Analytics engine initialized")
        print(f"System health score: {engine.get_system_health_score():.2f}")

    elif args.dashboard:
        print("Launching WiFi RRM dashboard...")
        dashboard = Dashboard()
        dashboard.run_server()

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
