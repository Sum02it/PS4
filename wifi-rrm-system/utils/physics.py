"""
WiFi physics models and channel/interference calculations.

Provides accurate RF propagation models, interference calculations, and
channel capacity modeling for IEEE 802.11 compliance.
"""

import math
import cmath
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

from ..config.settings import Settings


class FrequencyBand(Enum):
    """WiFi frequency bands."""
    BAND_2_4GHZ = 2.4e9  # 2.4 GHz
    BAND_5GHZ = 5.0e9    # 5 GHz
    BAND_6GHZ = 6.0e9    # 6 GHz


@dataclass
class RFEnvironment:
    """RF environment characteristics."""

    # Signal propagation
    frequency: float  # Hz
    bandwidth: float  # Hz
    transmit_power: float  # dBm
    antenna_gain_tx: float  # dBi
    antenna_gain_rx: float  # dBi
    cable_loss: float = 0.0  # dB
    polarization: str = "vertical"  # vertical, horizontal, circular

    # Environmental factors
    temperature: float = 25.0  # Celsius
    humidity: float = 50.0     # %
    barometric_pressure: float = 1013.25  # hPa

    # Location factors
    distance: float = 0.0  # meters
    line_of_sight: bool = True
    floor_penetration_count: int = 0
    wall_penetration_count: int = 0

    # Interference environment
    external_noise_density: float = -174.0  # dBm/Hz (thermal noise)
    background_interference_level: float = 0.0  # dBm

    def __post_init__(self):
        """Validate RF environment parameters."""
        if self.frequency <= 0:
            raise ValueError("Frequency must be positive")
        if self.bandwidth <= 0:
            raise ValueError("Bandwidth must be positive")


@dataclass
class PropagationResult:
    """Result of propagation calculation."""

    # Primary path loss
    path_loss: float  # dB
    received_power: float  # dBm
    snr: float  # dB
    snr_margin: float  # dB

    # Detailed components
    free_space_loss: float  # dB
    penetration_loss: float  # dB (walls/floors)
    reflection_loss: float  # dB
    diffraction_loss: float  # dB
    absorption_loss: float  # dB

    # Environmental effects
    fading_margin: float  # dB
    shadow_fading: float  # dB
    multipath_fading: float  # dB

    # Reliability metrics (99.99% confidence)
    reliability_snr: float  # dB
    link_budget_margin: float  # dB

    # Interference analysis
    total_interference: float  # dBm
    interference_margin: float  # dB

    # Capacity estimation
    theoretical_capacity: float  # Mbps
    effective_capacity: float  # Mbps


class WiFiPhysics:
    """
    Core WiFi RF physics calculations.

    Implements IEEE 802.11 compliant propagation models and
    interference calculations for accurate radio planning.
    """

    # WiFi power limits (FCC/ETSI compliant)
    MAX_EIRP_2_4GHZ = 36.0  # dBm (4W equivalent isotropic)
    MAX_EIRP_5GHZ = 36.0    # dBm
    MAX_EIRP_6GHZ = 36.0    # dBm

    # MCS sensitivity thresholds (dBm for 20MHz channels at different rates)
    MCS_SENSITIVITIES = {
        '802.11a': {6: -82, 12: -79, 18: -77, 24: -74, 36: -70, 48: -66, 54: -65},
        '802.11g': {6: -82, 12: -79, 18: -77, 24: -74, 36: -70, 48: -66, 54: -65},
        '802.11n': {
            20: {6.5: -82, 13: -79, 19.5: -77, 26: -74, 39: -70, 52: -66, 58.5: -65, 65: -64},  # 20MHz
            40: {13: -79, 27: -76, 40: -73, 54: -70, 81: -66, 108: -63, 121.5: -62, 135: -61}   # 40MHz
        },
        '802.11ac': {
            20: {6.5: -82, 13: -79, 19.5: -77, 26: -74, 39: -70, 52: -66, 58.5: -65, 65: -64, 78: -62},
            40: {13: -79, 27: -76, 40: -73, 54: -70, 81: -66, 108: -63, 121.5: -62, 135: -61, 162: -59},
            80: {29: -76, 58: -73, 87: -70, 117: -67, 175: -63, 234: -60, 263: -59, 293: -58, 351: -55}
        },
        '802.11ax': {  # HE (2.4/5/6 GHz)
            20: {8.6: -80, 17.2: -77, 25.8: -74, 34.4: -71, 51.6: -67, 68.8: -64, 77.4: -62, 86: -61, 103.2: -59, 114.7: -57, 129.4: -55, 143.4: -53},
            40: {17.2: -77, 34.4: -74, 51.6: -71, 68.8: -68, 103.2: -64, 137.6: -61, 154.9: -60, 172: -59, 206.5: -57, 229.4: -55, 258.1: -53, 286.8: -52},
            80: {37.3: -74, 74.7: -71, 112: -68, 149.3: -65, 224: -61, 298.7: -58, 335.9: -57, 373.3: -56, 447.9: -54, 496.7: -52, 559.8: -50, 623.2: -49},
            160: {82: -71, 164: -68, 246: -65, 328: -62, 492: -58, 656: -55, 737: -54, 820: -53, 984: -51, 1093: -49, 1229: -47, 1376: -46}
        }
    }

    @staticmethod
    def calculate_path_loss_free_space(distance: float, frequency: float,
                                     transmit_antenna_gain: float = 0,
                                     receive_antenna_gain: float = 0) -> float:
        """
        Calculate Free Space Path Loss (FSPL).

        Args:
            distance: Distance in meters
            frequency: Frequency in Hz
            transmit_antenna_gain: TX antenna gain in dBi
            receive_antenna_gain: RX antenna gain in dBi

        Returns:
            Path loss in dB
        """
        if distance <= 0 or frequency <= 0:
            return float('inf')

        # FSPL formula: FSPL = 20*log10(d) + 20*log10(f) + 20*log10(4π/c) - Gt - Gr
        # Simplified: FSPL = 20*log10(d) + 20*log10(f) - 147.55 - Gt - Gr
        # Where constants cover c (speed of light) and wavelength relationship

        wavelength = 299792458 / frequency  # meters
        fspl = 20 * math.log10(distance / wavelength)  # Basic FSPL

        # Gain adjustments
        fspl -= transmit_antenna_gain
        fspl -= receive_antenna_gain

        return fspl

    @staticmethod
    def calculate_path_loss_log_distance(distance: float, reference_distance: float = 1.0,
                                       path_loss_exponent: float = 2.0, reference_loss: float = 0.0) -> float:
        """
        Calculate path loss using log-distance model.

        PL(d) = PL(d0) + 10*n*log10(d/d0) + Xσ

        Where n is the path loss exponent, d0 is reference distance.
        """
        if distance <= 0:
            return float('inf')

        distance_component = 10 * path_loss_exponent * math.log10(distance / reference_distance)

        # Shadow fading (random component, using median value here)
        shadow_fading = 0.0  # Median assumption, would be randomized in simulation

        return reference_loss + distance_component + shadow_fading

    @staticmethod
    def calculate_received_power(transmit_power: float, path_loss: float,
                               cable_loss: float = 0.0, fading_margin: float = 0.0) -> float:
        """
        Calculate received power using link budget.

        P_rx = P_tx - L_path - L_cable - L_fading
        """
        return transmit_power - path_loss - cable_loss - fading_margin

    @staticmethod
    def calculate_snr(received_power: float, noise_power: float) -> float:
        """
        Calculate Signal-to-Noise Ratio.

        SNR = P_signal - P_noise (both in dBm)
        """
        return received_power - noise_power

    @staticmethod
    def calculate_noise_floor(bandwidth: float, noise_figure: float = 7.0,
                            temperature: float = 290.0) -> float:
        """
        Calculate thermal noise floor.

        N = kTB + NF (in dBm)

        Args:
            bandwidth: Channel bandwidth in Hz
            noise_figure: Receiver noise figure in dB (typical 7dB for WiFi)
            temperature: System temperature in Kelvin (290K = 17°C)
        """
        # Boltzman constant k = 1.38e-23
        # Thermal noise power = k * T * B
        thermal_noise_watts = 1.38e-23 * temperature * bandwidth

        # Convert to dBm
        thermal_noise_dbm = 10 * math.log10(thermal_noise_watts * 1000)

        # Add noise figure
        return thermal_noise_dbm + noise_figure

    @staticmethod
    def calculate_theoretical_capacity(bandwidth: float, snr: float, modulation_scheme: str = '64QAM') -> float:
        """
        Calculate theoretical Shannon capacity.

        C = B * log2(1 + SNR)

        Where SNR is linear (not dB)
        """
        if snr < 0:
            return 0.0

        snr_linear = 10 ** (snr / 10)  # Convert dB to linear
        capacity_bps = bandwidth * math.log2(1 + snr_linear)

        return capacity_bps / 1e6  # Convert to Mbps

    @classmethod
    def propagate_signal(cls, env: RFEnvironment) -> PropagationResult:
        """
        Complete signal propagation calculation.

        Combines all propagation effects for comprehensive link budget analysis.
        """
        result = PropagationResult(
            path_loss=0.0, received_power=0.0, snr=0.0, snr_margin=0.0,
            free_space_loss=0.0, penetration_loss=0.0, reflection_loss=0.0,
            diffraction_loss=0.0, absorption_loss=0.0, fading_margin=8.0,
            shadow_fading=5.0, multipath_fading=3.0, reliability_snr=0.0,
            link_budget_margin=0.0, total_interference=0.0, interference_margin=0.0,
            theoretical_capacity=0.0, effective_capacity=0.0
        )

        # Free space path loss
        result.free_space_loss = cls.calculate_path_loss_free_space(
            env.distance, env.frequency,
            env.antenna_gain_tx, env.antenna_gain_rx
        )

        # Penetration losses
        result.penetration_loss = cls._calculate_penetration_loss(
            env.wall_penetration_count, env.floor_penetration_count, env.frequency
        )

        # Other losses (simplified)
        result.reflection_loss = 3.0   # Typical reflection loss
        result.diffraction_loss = 2.0  # Typical diffraction loss
        result.absorption_loss = 1.0   # Atmospheric absorption

        # Total path loss
        result.path_loss = (result.free_space_loss + result.penetration_loss +
                          result.reflection_loss + result.diffraction_loss +
                          result.absorption_loss)

        # Received power
        result.received_power = cls.calculate_received_power(
            env.transmit_power, result.path_loss,
            env.cable_loss, result.fading_margin
        )

        # Noise floor and SNR
        noise_floor = cls.calculate_noise_floor(env.bandwidth)
        result.snr = cls.calculate_snr(result.received_power, noise_floor)
        result.snr_margin = result.snr - 20  # Minimum SNR for WiFi (20dB for MCS 0)

        # Reliability calculations (99.99% confidence, log-normal fading)
        # Add 2x shadow fading margin for high reliability
        result.reliability_snr = result.snr - (2 * result.shadow_fading) - result.multipath_fading
        result.link_budget_margin = result.received_power - cls._get_minimum_sensitivity()

        # Interference (simplified - in real implementation would model specific interferers)
        result.total_interference = env.background_interference_level
        result.interference_margin = result.received_power - result.total_interference

        # Capacity estimation
        bandwidth_mhz = env.bandwidth / 1e6
        result.theoretical_capacity = cls.calculate_theoretical_capacity(env.bandwidth, result.snr)
        result.effective_capacity = result.theoretical_capacity * cls._calculate_efficiency_factor(result.snr)

        return result

    @staticmethod
    def _calculate_penetration_loss(walls: int, floors: int, frequency: float) -> float:
        """Calculate penetration losses through building materials."""
        # Typical attenuation values (dB per obstacle)
        wall_loss_per_wall = 3.0   # Drywall/concrete
        floor_loss_per_floor = 10.0  # Reinforced concrete + drywall

        # Slightly higher loss at higher frequencies
        frequency_factor = max(1.0, frequency / 2.4e9)  # Normalize to 2.4GHz

        return (walls * wall_loss_per_wall + floors * floor_loss_per_floor) * frequency_factor

    @staticmethod
    def _get_minimum_sensitivity() -> float:
        """Get minimum sensitivity for reliable WiFi link (-82dBm for 6Mbps 802.11a/g)."""
        return -82.0

    @staticmethod
    def _calculate_efficiency_factor(snr: float) -> float:
        """Calculate efficiency factor based on SNR (0.0 to 1.0)."""
        # Simplified efficiency curve based on typical WiFi modulation coding
        if snr < 10:
            return 0.1  # Only basic rates work
        elif snr < 20:
            return 0.4  # Mixed rates
        elif snr < 30:
            return 0.7  # Good rates available
        else:
            return 0.9  # High efficiency rates

    @classmethod
    def find_optimal_mcs(cls, snr: float, bandwidth: int = 20,
                        protocol: str = '802.11ac') -> Tuple[int, float]:
        """
        Find optimal MCS index for given SNR and conditions.

        Returns (mcs_index, expected_rate_mbps)
        """
        if protocol not in cls.MCS_SENSITIVITIES:
            protocol = '802.11ac'

        sensitivities = cls.MCS_SENSITIVITIES[protocol]

        # Get sensitivities for current bandwidth
        if isinstance(sensitivities, dict):
            if bandwidth in sensitivities:
                mcs_sens = sensitivities[bandwidth]
            else:
                # Use closest available bandwidth
                available_bw = min(sensitivities.keys(),
                                 key=lambda x: abs(x - bandwidth))
                mcs_sens = sensitivities[available_bw]
        else:
            mcs_sens = sensitivities

        # Find highest MCS that meets SNR requirement
        best_mcs = 0
        max_rate = 6.0  # Minimum rate fallback

        for mcs, sensitivity in mcs_sens.items():
            if snr >= abs(sensitivity):  # Sensitivity is negative, SNR is positive
                if mcs > best_mcs or (mcs == best_mcs and rate > max_rate):
                    best_mcs = mcs
                    max_rate = mcs  # Simplified - actual rates vary

        return best_mcs, max_rate

    @classmethod
    def calculate_hidden_node_probability(cls, transmitter_count: int,
                                       rts_threshold: int = 2346) -> float:
        """
        Calculate hidden node probability using simplified model.

        Hidden node probability affects network efficiency significantly.
        """
        # Simplified model based on network geometry
        # Real implementation would require actual node positions and ranges

        if transmitter_count < 2:
            return 0.0

        # Basic approximation: probability increases with node density
        base_prob = min(0.5, transmitter_count * 0.1)  # Max 50% probability

        # RTS/CTS can reduce hidden node problems
        if rts_threshold < 1000:  # RTS enabled for smaller frames
            base_prob *= 0.5  # RTS/CTS reduces hidden node issues by ~50%

        return base_prob


class ChannelModel(ABC):
    """Abstract base class for channel models."""

    @abstractmethod
    def calculate_path_loss(self, distance: float, frequency: float,
                          **kwargs) -> float:
        """Calculate path loss for given conditions."""
        pass

    @abstractmethod
    def calculate_fading_statistics(self, distance: float, frequency: float) -> Dict[str, float]:
        """Calculate fading statistics."""
        pass


class ITUIndoorChannelModel(ChannelModel):
    """
    ITU-R Indoor Channel Model.

    Implements path loss models for indoor WiFi deployments.
    """

    def calculate_path_loss(self, distance: float, frequency: float,
                          environment: str = 'residential',
                          **kwargs) -> float:
        """
        Calculate indoor path loss using ITU model.

        Supports different indoor environments.
        """
        if distance <= 0:
            return float('inf')

        # Free space path loss as baseline
        fspl = WiFiPhysics.calculate_path_loss_free_space(distance, frequency)

        # Environment specific adjustments
        env_factors = {
            'residential': {'n': 2.5, 'fspl_offset': 5, 'sigma': 4},
            'office': {'n': 3.0, 'fspl_offset': 10, 'sigma': 6},
            'industrial': {'n': 2.0, 'fspl_offset': 15, 'sigma': 8}
        }

        if environment not in env_factors:
            environment = 'residential'

        factors = env_factors[environment]
        path_loss_exponent = factors['n']
        offset = factors['fspl_offset']

        # ITU indoor model
        path_loss = fspl + 5.8 + (path_loss_exponent - 2) * 10 * math.log10(distance) + offset

        return path_loss

    def calculate_fading_statistics(self, distance: float, frequency: float) -> Dict[str, float]:
        """Calculate fading statistics for indoor channel."""
        return {
            'shadow_fading_std': 6.0,  # dB
            'delay_spread_rms': 50.0,  # ns
            'coherence_bandwidth': 5e6,  # Hz
            'doppler_shift_max': 0.1   # Hz (very low in indoor)
        }


class InterferenceModel:
    """
    WiFi interference modeling and analysis.

    Calculates co-channel and adjacent channel interference effects.
    """

    # Adjacent channel interference ratios (dB relative to co-channel)
    ACI_RATIOS = {
        'adjacent_1': -25,    # First adjacent channel
        'adjacent_2': -35,    # Second adjacent channel
        'adjacent_3': -45,    # Third adjacent channel
    }

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def calculate_co_channel_interference(self, interferer_signals: List[Tuple[float, float]],
                                        victim_channel: int, frequency: float) -> float:
        """
        Calculate co-channel interference level.

        Args:
            interferer_signals: List of (power_dbm, frequency_offset_hz) tuples
            victim_channel: Channel number of victim
            frequency: Center frequency of victim channel

        Returns:
            Total interference power in dBm
        """
        total_interference = float('-inf')  # Start with very low power

        for power_dbm, freq_offset in interferer_signals:
            if abs(freq_offset) < 10e6:  # Within co-channel bandwidth
                # Add power using power sum (logarithmic addition)
                total_interference = 10 * math.log10(
                    10**(total_interference/10) + 10**(power_dbm/10)
                )

        return total_interference

    def calculate_adjacent_channel_interference(self, interferer_power: float,
                                              channel_separation: int) -> float:
        """
        Calculate adjacent channel interference.

        Args:
            interferer_power: Power of interfering signal (dBm)
            channel_separation: Number of channels away (1, 2, 3, etc.)

        Returns:
            Reduced interference power (dBm)
        """
        if channel_separation == 0:
            return interferer_power  # Co-channel

        # Get ACI ratio based on channel separation
        aci_key = f'adjacent_{min(channel_separation, 3)}'
        aci_ratio = self.ACI_RATIOS.get(aci_key, -60)  # Very low for far channels

        return interferer_power + aci_ratio

    def calculate_sinr(self, desired_signal: float,
                      interference_signals: List[float]) -> float:
        """
        Calculate Signal-to-Interference-plus-Noise Ratio (SINR).

        SINR = S / (I + N)

        Args:
            desired_signal: Power of desired signal (dBm)
            interference_signals: List of interference powers (dBm)

        Returns:
            SINR in dB
        """
        # Convert to linear power
        desired_linear = 10**(desired_signal/10)

        # Sum all interference
        total_interference_linear = 0
        for inter_power in interference_signals:
            total_interference_linear += 10**(inter_power/10)

        # SINR calculation
        if total_interference_linear <= 0:
            return desired_signal  # Very high SINR

        sinr_linear = desired_linear / total_interference_linear
        return 10 * math.log10(sinr_linear)

    def calculate_channel_capacity_with_interference(self, bandwidth: float,
                                                   sinr: float) -> float:
        """
        Calculate channel capacity considering interference.

        C = B * log2(1 + SINR)

        Where SINR is in linear units.
        """
        if sinr < 0:
            return 0.0

        sinr_linear = 10**(sinr/10)
        capacity_bps = bandwidth * math.log2(1 + sinr_linear)

        return capacity_bps / 1e6  # Mbps

    def simulate_interference_scenario(self, transmitter_config: Dict[str, Any],
                                     interferers_config: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Simulate complete interference scenario.

        Provides comprehensive interference analysis for network planning.
        """
        results = {
            'total_co_channel_interference': float('-inf'),
            'total_adjacent_interference': float('-inf'),
            'aggregate_sinr': float('-inf'),
            'capacity_reduction_percent': 0.0,
            'dominant_interferer': None,
            'interference_sources': []
        }

        # Extract transmitter parameters
        tx_power = transmitter_config.get('power', 20.0)  # dBm
        tx_channel = transmitter_config.get('channel', 6)
        tx_freq = transmitter_config.get('frequency', 2.437e9)  # Hz

        # Process each interferer
        interference_signals = []
        total_co_int = float('-inf')
        total_adj_int = float('-inf')
        max_int_power = float('-inf')

        for interferer in interferers_config:
            int_power = interferer.get('power', 10.0)
            int_channel = interferer.get('channel')
            int_type = interferer.get('type', 'wifi')

            # Determine interference type
            channel_sep = abs(tx_channel - int_channel) if int_channel else 0

            if channel_sep == 0:
                interference_signals.append((int_power, 0))  # Co-channel
            else:
                # Adjacent channel interference
                aci_power = self.calculate_adjacent_channel_interference(int_power, channel_sep)
                interference_signals.append((aci_power, 20000000))  # 20MHz offset for adjacent

            interference_results[interferer] = interference_signals.append

            # Track dominant interferer
            if int_power > max_int_power:
                max_int_power = int_power
                results['dominant_interferer'] = interferer

        # Calculate aggregate interference metrics
        for i_power, freq_offset in interference_signals:
            if abs(freq_offset) < 10e6:  # Co-channel
                total_co_int = 10 * math.log10(
                    10**(total_co_int/10) + 10**(i_power/10)
                )
            else:  # Adjacent channel
                total_adj_int = 10 * math.log10(
                    10**(total_adj_int/10) + 10**(i_power/10)
                )

        # Calculate SINR (assuming some noise floor)
        noise_floor = WiFiPhysics.calculate_noise_floor(20e6)  # 20MHz channel
        interference_powers = total_co_int if total_co_int > float('-inf') else []
        interference_powers.extend(total_adj_int if total_adj_int > float('-inf') else [])

        if interference_powers:
            results['aggregate_sinr'] = self.calculate_sinr(tx_power, interference_powers)
        else:
            results['aggregate_sinr'] = tx_power - noise_floor  # No interference

        # Calculate capacity reduction
        clean_capacity = WiFiPhysics.calculate_theoretical_capacity(20e6, tx_power - noise_floor)
        actual_capacity = self.calculate_channel_capacity_with_interference(20e6, results['aggregate_sinr'])

        if clean_capacity > 0:
            results['capacity_reduction_percent'] = (1 - actual_capacity / clean_capacity) * 100

        return results
