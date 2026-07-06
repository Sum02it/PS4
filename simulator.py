"""
RRM-Plus Simulator: Core orchestration for WiFi network simulation with additional radio sensing.

This module provides the main RRMPlusSimulator class that coordinates:
- Network simulation (APs, clients, interference sources)
- Spectrum sensing with additional radio
- Multi-armed bandit optimization
- Telemetry logging
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

import simpy
from simpy import Environment, Process, Resource, Container, Store

from config import *
from telemetry import TelemetryLogger
from models.access_point import AccessPoint
from models.client import Client
from models.interference_source import InterferenceSource
from src.sensing.airtime_monitor import AirtimeMonitor


class RRMPlusSimulator:
    """
    Main simulator class for RRM-Plus system.
    
    Coordinates network simulation, spectrum sensing, and telemetry logging.
    """
    
    def __init__(self, duration_s=DEFAULT_SIM_DURATION_S, sample_interval_s=DEFAULT_SAMPLE_INTERVAL_S,
                 area=(500, 500), num_aps=6, num_clients=200, num_interferers=8,
                 sensing_airtime_budget_pct=0.02, output_csv=TELEMETRY_CSV):
        """
        Initialize simulator.
        
        Args:
            duration_s: Simulation duration in seconds
            sample_interval_s: Telemetry sampling interval
            area: Simulation area (width, height) in meters
            num_aps: Number of access points
            num_clients: Number of clients
            num_interferers: Number of interference sources
            sensing_airtime_budget_pct: Airtime budget for sensing (fraction)
            output_csv: Output CSV file for telemetry
        """
        self.env = Environment()
        self.duration_s = duration_s
        self.sample_interval_s = sample_interval_s
        self.area = area
        self.num_aps = num_aps
        self.num_clients = num_clients
        self.num_interferers = num_interferers
        self.sensing_airtime_budget_pct = sensing_airtime_budget_pct
        
        # Create output directory
        self.output_csv = output_csv
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        
        # Initialize components
        self.telemetry_logger = TelemetryLogger(output_csv)
        self.airtime_monitor = AirtimeMonitor(sensing_airtime_budget_pct)
        
        # Create network entities
        self.ap_list = self._create_access_points()
        self.client_list = self._create_clients()
        self.interference_list = self._create_interference_sources()
        
        # Simulation state
        self.current_time = 0.0
        self.running = False
        
        print(f"RRM-Plus Simulator initialized:")
        print(f"  Duration: {duration_s}s")
        print(f"  Area: {area[0]}x{area[1]}m")
        print(f"  APs: {num_aps}, Clients: {num_clients}, Interferers: {num_interferers}")
        print(f"  Sensing budget: {sensing_airtime_budget_pct*100:.1f}%")
        
    def _create_access_points(self):
        """Create access points with additional radios."""
        ap_list = []
        
        for i in range(self.num_aps):
            ap_id = f"ap_{i:02d}"
            
            # Distribute APs across 2.4GHz and 5GHz bands
            if i < 3:
                band = "2.4GHz"
                channel = [1, 6, 11][i]  # Non-overlapping channels
            else:
                band = "5GHz" 
                channel = [36, 40, 44][i-3]  # 5GHz channels
            
            # Distribute APs spatially
            x = (i % 3 + 1) * self.area[0] / 4
            y = (i // 3 + 1) * self.area[1] / 3
            
            ap = AccessPoint(
                ap_id=ap_id,
                band=band,
                channel=channel,
                position=(x, y),
                env=self.env,
                telemetry_logger=self.telemetry_logger,
                airtime_monitor=self.airtime_monitor
            )
            ap_list.append(ap)
            
        return ap_list
        
    def _create_clients(self):
        """Create clients with diverse device types."""
        client_list = []
        
        for i in range(self.num_clients):
            client_id = f"client_{i:03d}"
            
            # Random position within area
            x = np.random.uniform(0, self.area[0])
            y = np.random.uniform(0, self.area[1])
            
            # Device type affects traffic patterns and sensitivity
            device_types = ['smartphone', 'laptop', 'tablet', 'IoT']
            device_type = np.random.choice(device_types, p=[0.4, 0.3, 0.2, 0.1])
            
            # Associate with closest AP
            distances = [np.sqrt((x - ap.position[0])**2 + (y - ap.position[1])**2) 
                        for ap in self.ap_list]
            closest_ap_idx = np.argmin(distances)
            associated_ap = self.ap_list[closest_ap_idx]
            
            client = Client(
                client_id=client_id,
                position=(x, y),
                device_type=device_type,
                associated_ap=associated_ap,
                env=self.env,
                telemetry_logger=self.telemetry_logger
            )
            client_list.append(client)
            
        return client_list
        
    def _create_interference_sources(self):
        """Create interference sources (BLE, Zigbee, microwave, etc.)."""
        interference_list = []
        
        interference_types = ['BLE', 'Zigbee', 'Microwave', 'Cordless_Phone']
        
        for i in range(self.num_interferers):
            source_id = f"interference_{i:02d}"
            
            # Random position
            x = np.random.uniform(0, self.area[0])
            y = np.random.uniform(0, self.area[1])
            
            # Random interference type
            int_type = np.random.choice(interference_types)
            
            # Random transmission pattern
            tx_pattern = np.random.choice(['continuous', 'bursty', 'periodic'])
            
            source = InterferenceSource(
                source_id=source_id,
                position=(x, y),
                interference_type=int_type,
                tx_pattern=tx_pattern,
                env=self.env,
                ap_list=self.ap_list
            )
            interference_list.append(source)
            
        return interference_list
        
    def run(self):
        """Run the simulation."""
        print("\nStarting simulation...")
        self.running = True
        start_time = time.time()
        
        # Start simulation processes
        for ap in self.ap_list:
            self.env.process(ap.run())
            
        for client in self.client_list:
            self.env.process(client.run())
            
        for interference in self.interference_list:
            self.env.process(interference.run())
            
        # Telemetry sampling process
        self.env.process(self._telemetry_sampling_process())
        
        # Stop condition
        self.env.process(self._simulation_control_process())
        
        # Run simulation
        self.env.run(until=self.duration_s)
        
        # Cleanup
        self.running = False
        elapsed = time.time() - start_time
        
        print(f"\nSimulation completed in {elapsed:.2f}s")
        
        # Final telemetry flush
        self.telemetry_logger.flush()
        
    def _telemetry_sampling_process(self):
        """Process to collect telemetry at regular intervals."""
        while self.running and self.env.now < self.duration_s:
            # Sample telemetry from all components
            for ap in self.ap_list:
                ap.collect_telemetry(self.env.now)
                
            for client in self.client_list:
                client.collect_telemetry(self.env.now)
                
            # Update airtime monitoring
            self.airtime_monitor.update(self.env.now)
            
            # Wait for next sample
            yield self.env.timeout(self.sample_interval_s)
            
    def _simulation_control_process(self):
        """Control simulation lifecycle."""
        yield self.env.timeout(self.duration_s)
        self.running = False
