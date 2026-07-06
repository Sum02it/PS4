"""
Main entry point for RRM-Plus simulator.
"""
import os
import sys
import pandas as pd

from config import (
    DEFAULT_SIM_DURATION_S, DEFAULT_SAMPLE_INTERVAL_S, TELEMETRY_CSV,
    QUICK_TEST_DURATION_S, DEMO_DURATION_S, SPECTROGRAM_FS
)
from simulator import RRMPlusSimulator


def run_example_simulation(output_csv: str = TELEMETRY_CSV, sim_duration: float = None,
                           sample_interval: float = DEFAULT_SAMPLE_INTERVAL_S,
                           num_aps: int = 6, num_clients: int = 200, num_interferers: int = 8):
    """
    Run simulation with configurable duration.

    Command line usage:
        python main.py --quick     # 10 seconds
        python main.py --validate  # 60 seconds (default)
        python main.py --demo      # 300 seconds
    
    Args:
        output_csv: Path to output telemetry CSV file
        sim_duration: Simulation duration in seconds
        sample_interval: Telemetry sampling interval in seconds
        num_aps: Number of access points
        num_clients: Number of clients
        num_interferers: Number of interference sources
    """
    # Determine duration from command line if not provided
    if sim_duration is None:
        if '--quick' in sys.argv:
            sim_duration = QUICK_TEST_DURATION_S
        elif '--demo' in sys.argv:
            sim_duration = DEMO_DURATION_S
        else:
            sim_duration = DEFAULT_SIM_DURATION_S

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    # Create and run simulator
    sim = RRMPlusSimulator(
        duration_s=sim_duration,
        sample_interval_s=sample_interval,
        area=(500, 500),
        num_aps=num_aps,
        num_clients=num_clients,
        num_interferers=num_interferers,
        sensing_airtime_budget_pct=0.02
    )
    
    # Update telemetry logger with custom output path if provided
    if output_csv != TELEMETRY_CSV:
        from telemetry import TelemetryLogger
        sim.telemetry_logger = TelemetryLogger(output_csv)
    
    print("Starting RRM-Plus simulation...")
    print(f"  Duration: {sim_duration}s")
    print(f"  Sampling Rate: {SPECTROGRAM_FS/1e6:.0f} MHz")
    print(f"  Sample Interval: {sample_interval}s")
    print(f"  Sensing Budget: 2%")
    print(f"  APs={num_aps}, Clients={num_clients}, Interferers={num_interferers}")
    
    sim.run()
    
    # Quick summary stats
    try:
        df = pd.read_csv(output_csv)
        print("\nSimulation Summary:")
        print(f"Telemetry rows: {len(df)}")
        try:
            client_rows = df[df['type'] == 'client_measurement']
            if len(client_rows) > 0:
                print(f"Mean client RSSI: {client_rows['rssi_dBm'].dropna().astype(float).mean():.2f} dBm")
                print(f"Mean client PER: {client_rows['per'].dropna().astype(float).mean():.4f}")
        except Exception:
            pass
    except Exception as e:
        print(f"Warning: Could not read telemetry CSV: {e}")
    
    # Print sensing airtime per AP
    print("\nSensing airtime per AP:")
    for ap in sim.ap_list:
        if ap.additional_radio:
            frac = ap.additional_radio.total_sensing_time / max(1e-6, sim_duration)
            print(f"  {ap.ap_id}: {frac:.4f}")
    
    print("\nNote: Spectrogram generation is disabled to save disk space.")


if __name__ == "__main__":
    run_example_simulation(
        output_csv="data/telemetry.csv",
        sim_duration=None,
        sample_interval=0.1,
        num_aps=6,
        num_clients=200,
        num_interferers=8
    )

