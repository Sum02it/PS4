"""
Interference source model with duty-cycled waveform generation.
"""
import random
from typing import Tuple

import simpy


class InterferenceSource:
    """Duty-cycled non-WiFi interferer with waveform generation."""
    
    def __init__(self, env: simpy.Environment, name: str, center_freq_mhz: float,
                 bandwidth_mhz: float, duty_cycle: float, power_dbm: float, pos: Tuple[float, float] = (0, 0)):
        self.env = env
        self.name = name
        self.center_freq = center_freq_mhz
        self.bandwidth = bandwidth_mhz
        self.duty_cycle = duty_cycle
        self.power_dbm = power_dbm
        self.pos = pos
        self.active = False
        env.process(self._toggle_loop())

    def _toggle_loop(self):
        """Toggle active/inactive states based on duty cycle."""
        while True:
            # active period (burst)
            self.active = True
            active_duration = random.uniform(0.05, 0.25)
            yield self.env.timeout(active_duration)
            # inactive
            self.active = False
            inactive_duration = max(0.05, active_duration * (1.0/self.duty_cycle - 1.0)) if self.duty_cycle > 0 else 1.0
            inactive_duration = min(inactive_duration, 2.0)
            yield self.env.timeout(inactive_duration)

