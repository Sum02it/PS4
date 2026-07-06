"""
Access Point model for WiFi network simulation.
"""
from typing import List, Tuple, Optional

import simpy

from models.additional_radio import AdditionalRadio


class AccessPoint:
    """Access Point entity with associated clients and optional additional radio for sensing."""
    
    def __init__(self, env: simpy.Environment, ap_id: str, channel: int, width: int,
                 tx_power_dbm: float, pos: Tuple[float, float] = (0, 0), band: str = "2.4GHz",
                 has_additional_radio: bool = True, interferer_list: Optional[List] = None):
        self.env = env
        self.ap_id = ap_id
        self.channel = channel
        self.width = width
        self.tx_power_dbm = tx_power_dbm
        self.pos = pos
        self.band = band
        self.associated_clients: List['Client'] = []
        self.has_additional_radio = has_additional_radio
        self.additional_radio: Optional[AdditionalRadio] = (
            AdditionalRadio(env, owner=self, interferer_list=interferer_list) if has_additional_radio else None
        )

    def center_freq_mhz(self) -> float:
        """Calculate center frequency in MHz based on channel and band."""
        if self.band == "2.4GHz":
            return 2412 + (self.channel - 1) * 5
        return 5000 + self.channel * 5

