"""
Client/Station model for WiFi network simulation.
"""
import random
from typing import List, Dict, Tuple, Optional

import numpy as np
import simpy

from utils import hash_mac, euclid
from waveforms import path_loss_rssi


class Client:
    """Client/Station entity that can associate with Access Points."""
    
    def __init__(self, env: simpy.Environment, client_id: str, device_class: str,
                 chipset: str, pos: Tuple[float, float] = (0, 0), mobility: str = "Stationary",
                 traffic_type: str = "Web"):
        self.env = env
        self.client_id = client_id
        self.hashed_id = hash_mac(client_id)
        self.device_class = device_class
        self.chipset = chipset
        self.pos = pos
        self.mobility = mobility
        self.traffic_type = traffic_type
        self.associated_ap: Optional['AccessPoint'] = None
        self.packet_size = self._get_packet_size()
        self.packet_interval_ms = self._get_packet_interval()
        env.process(self._mobility_loop())

    def _get_packet_size(self) -> int:
        """Get packet size in bytes based on traffic type."""
        sizes = {"VoIP": 160, "Video": 1500, "Web": 512, "Background": 256}
        return sizes.get(self.traffic_type, 512)

    def _get_packet_interval(self) -> int:
        """Get packet interval in milliseconds based on traffic type."""
        intervals = {"VoIP": 20, "Video": 8, "Web": 100, "Background": 1000}
        return intervals.get(self.traffic_type, 100)

    def _mobility_loop(self):
        """Handle client mobility if configured as mobile."""
        while True:
            if self.mobility == "Mobile":
                dx = random.uniform(-1.0, 1.0)
                dy = random.uniform(-1.0, 1.0)
                self.pos = (
                    min(max(0.0, self.pos[0] + dx), 500.0),
                    min(max(0.0, self.pos[1] + dy), 500.0)
                )
            yield self.env.timeout(1.0)

    def reply_11k_measurement(self, ap: 'AccessPoint', ap_list: List['AccessPoint']) -> Dict:
        """
        Generate 802.11k measurement report response.
        Requires ap_list to be passed in for neighbor discovery.
        """
        from models.access_point import AccessPoint
        
        d = euclid(self.pos, ap.pos)
        rssi = path_loss_rssi(ap.tx_power_dbm, ap.center_freq_mhz(), d)
        noise_floor = -95.0 + random.gauss(0, 2.0)
        neighbor_list = []
        
        for other_ap in ap_list:
            if other_ap.ap_id == ap.ap_id:
                continue
            dist = euclid(self.pos, other_ap.pos)
            if dist < 200.0:
                neighbor_list.append({
                    "ap_id": other_ap.ap_id,
                    "channel": other_ap.channel,
                    "rssi": path_loss_rssi(other_ap.tx_power_dbm, other_ap.center_freq_mhz(), dist)
                })
        
        uplink_noise = noise_floor + random.gauss(0, 1.0)
        downlink_noise = noise_floor + random.gauss(0, 1.0)
        asymmetry = np.clip((rssi - downlink_noise) - (rssi - uplink_noise), -10, 10)
        
        return {
            "hashed_client_id": self.hashed_id,
            "client_device_class": self.device_class,
            "client_chipset": self.chipset,
            "rssi_dBm": rssi,
            "noise_floor_dBm": noise_floor,
            "neighbor_list": neighbor_list,
            "uplink_downlink_asymmetry_dB": float(asymmetry)
        }

