"""
World Model

Predicts PER, retries, and throughput under hypothetical configurations.
Simplified implementation for operational plan.
"""

from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class WorldModelPrediction:
    """World model prediction output"""
    predicted_per: float
    predicted_retries: float
    predicted_throughput_Mbps: float
    r2: float
    mae: float
    prediction_confidence: float
    training_mae: float = 0.05


class SimpleWorldModel:
    """
    Simplified world model for operational plan.
    
    In production, this would be a trained ML model (e.g., XGBoost, Neural Network)
    that predicts network performance under different configurations.
    """
    
    def __init__(self):
        """Initialize world model"""
        self.training_mae = 0.05  # Mean absolute error from training
        self.r2 = 0.75  # R² score (would come from training)
    
    def predict(self,
                current_config: Dict,
                candidate_config: Dict,
                ap_state: Dict) -> WorldModelPrediction:
        """
        Predict performance under candidate configuration
        
        Args:
            current_config: Current AP configuration
            candidate_config: Proposed configuration
            ap_state: Current AP state (clients, interference, etc.)
            
        Returns:
            WorldModelPrediction
        """
        # Simplified prediction logic
        # In real system, would use trained model
        
        # Base predictions from current state
        base_per = ap_state.get('current_per', 0.02)
        base_retries = ap_state.get('current_retries', 0.05)
        base_throughput = ap_state.get('current_throughput_Mbps', 50.0)
        
        # Estimate impact of configuration change
        channel_change = candidate_config.get('channel') != current_config.get('channel')
        power_change = candidate_config.get('tx_power_dBm') != current_config.get('tx_power_dBm')
        width_change = candidate_config.get('channel_width_MHz') != current_config.get('channel_width_MHz')
        
        # Simplified heuristics
        if channel_change:
            # Channel change might improve if moving away from interference
            interference = ap_state.get('detected_nonwifi_conf', 0.0)
            if interference > 0.1:
                # Moving away from interference
                predicted_per = base_per * 0.8  # 20% improvement
                predicted_retries = base_retries * 0.8
                predicted_throughput = base_throughput * 1.1  # 10% improvement
            else:
                # Neutral change
                predicted_per = base_per
                predicted_retries = base_retries
                predicted_throughput = base_throughput
        
        if power_change:
            # Power increase -> better SNR -> better performance
            power_delta = candidate_config.get('tx_power_dBm', 20) - current_config.get('tx_power_dBm', 20)
            if power_delta > 0:
                snr_improvement = power_delta * 0.5  # Rough SNR improvement
                predicted_per = base_per * (1 - snr_improvement * 0.1)
                predicted_retries = base_retries * (1 - snr_improvement * 0.1)
                predicted_throughput = base_throughput * (1 + snr_improvement * 0.05)
        
        if width_change:
            # Wider channel -> more capacity
            width_ratio = candidate_config.get('channel_width_MHz', 20) / current_config.get('channel_width_MHz', 20)
            predicted_throughput = base_throughput * min(width_ratio, 2.0)  # Cap at 2x
        
        # Ensure predictions are reasonable
        predicted_per = max(0.0, min(1.0, predicted_per))
        predicted_retries = max(0.0, min(1.0, predicted_retries))
        predicted_throughput = max(0.0, predicted_throughput)
        
        # Calculate confidence based on model quality and input certainty
        confidence = min(0.9, self.r2 * 0.9)  # Scale R² to confidence
        
        return WorldModelPrediction(
            predicted_per=predicted_per,
            predicted_retries=predicted_retries,
            predicted_throughput_Mbps=predicted_throughput,
            r2=self.r2,
            mae=self.training_mae,
            prediction_confidence=confidence,
            training_mae=self.training_mae
        )


def create_world_model() -> SimpleWorldModel:
    """Factory function to create world model"""
    return SimpleWorldModel()

