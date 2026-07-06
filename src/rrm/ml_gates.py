"""
ML Gates

Implements safety gates for ML models (classifier and world model).
"""

from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class MLGateDecision(Enum):
    """ML gate decision"""
    AUTO_APPLY = "AUTO_APPLY"
    REQUIRE_AB = "REQUIRE_AB"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    BLOCK = "BLOCK"


@dataclass
class ClassifierGateConfig:
    """Classifier gate configuration"""
    low_confidence_threshold: float = 0.5
    medium_confidence_threshold: float = 0.7
    high_confidence_threshold: float = 0.8


@dataclass
class WorldModelGateConfig:
    """World model gate configuration"""
    min_r2: float = 0.7
    max_mae_threshold: float = 0.05  # Site-dependent
    min_prediction_confidence: float = 0.6
    medium_confidence_threshold: float = 0.5
    drift_error_multiplier: float = 2.0
    drift_duration_hours: int = 24


@dataclass
class ClassifierOutput:
    """Classifier output"""
    predicted_class: str  # "WiFi" or "Non-WiFi"
    confidence: float  # 0-1
    features: Dict


@dataclass
class WorldModelOutput:
    """World model output"""
    predicted_per: float
    predicted_retries: float
    predicted_throughput_Mbps: float
    r2: float
    mae: float
    prediction_confidence: float
    training_mae: float


class MLGates:
    """
    ML safety gates for classifier and world model.
    
    Implements decision logic based on model confidence and performance.
    """
    
    def __init__(self,
                 classifier_config: Optional[ClassifierGateConfig] = None,
                 world_model_config: Optional[WorldModelGateConfig] = None):
        """
        Initialize ML gates
        
        Args:
            classifier_config: Classifier gate configuration
            world_model_config: World model gate configuration
        """
        self.classifier_config = classifier_config or ClassifierGateConfig()
        self.world_model_config = world_model_config or WorldModelGateConfig()
        
        # Drift tracking
        self.world_model_errors: Dict[str, list] = {}  # ap_id -> list of errors
        self.world_model_drift_start: Dict[str, float] = {}  # ap_id -> drift start time
    
    def check_classifier(self, classifier_output: ClassifierOutput) -> Tuple[MLGateDecision, str]:
        """
        8.1 Non-WiFi Classifier Gate
        
        Args:
            classifier_output: Classifier prediction
            
        Returns:
            (decision, reason)
        """
        confidence = classifier_output.confidence
        
        if confidence < self.classifier_config.low_confidence_threshold:
            return MLGateDecision.BLOCK, f"Low classifier confidence {confidence:.3f} < {self.classifier_config.low_confidence_threshold} - treat as uncertain, avoid channel switch"
        
        if confidence < self.classifier_config.medium_confidence_threshold:
            return MLGateDecision.REQUIRE_AB, f"Medium classifier confidence {confidence:.3f} - schedule extra sensing"
        
        return MLGateDecision.AUTO_APPLY, f"High classifier confidence {confidence:.3f}"
    
    def check_world_model(self,
                         world_model_output: WorldModelOutput,
                         ap_id: str,
                         current_time: Optional[float] = None) -> Tuple[MLGateDecision, str]:
        """
        8.2 World Model Gate
        
        Args:
            world_model_output: World model prediction
            ap_id: Access point ID
            current_time: Current time (for drift tracking)
            
        Returns:
            (decision, reason)
        """
        # Check R²
        if world_model_output.r2 < self.world_model_config.min_r2:
            return MLGateDecision.MANUAL_REVIEW, f"World model R² {world_model_output.r2:.3f} < {self.world_model_config.min_r2}"
        
        # Check MAE
        if world_model_output.mae > self.world_model_config.max_mae_threshold:
            return MLGateDecision.MANUAL_REVIEW, f"World model MAE {world_model_output.mae:.3f} > {self.world_model_config.max_mae_threshold}"
        
        # Check prediction confidence
        confidence = world_model_output.prediction_confidence
        
        if confidence >= self.world_model_config.min_prediction_confidence:
            # High confidence - auto-apply allowed
            return MLGateDecision.AUTO_APPLY, f"World model confidence {confidence:.3f} >= {self.world_model_config.min_prediction_confidence}"
        
        if confidence >= self.world_model_config.medium_confidence_threshold:
            # Medium confidence - require A/B
            return MLGateDecision.REQUIRE_AB, f"World model confidence {confidence:.3f} in medium range - require A/B"
        
        # Low confidence - manual review
        return MLGateDecision.MANUAL_REVIEW, f"World model confidence {confidence:.3f} < {self.world_model_config.medium_confidence_threshold} - manual review required"
    
    def check_drift(self,
                   world_model_output: WorldModelOutput,
                   measured_per: float,
                   ap_id: str,
                   current_time: Optional[float] = None) -> Tuple[bool, str]:
        """
        8.3 Drift Monitoring
        
        Args:
            world_model_output: World model prediction
            measured_per: Measured PER
            ap_id: Access point ID
            current_time: Current time
            
        Returns:
            (is_drift, reason)
        """
        if current_time is None:
            import time
            current_time = time.time()
        
        # Calculate error
        error = abs(measured_per - world_model_output.predicted_per)
        threshold = self.world_model_config.drift_error_multiplier * world_model_output.training_mae
        
        if error > threshold:
            # Track drift
            if ap_id not in self.world_model_errors:
                self.world_model_errors[ap_id] = []
                self.world_model_drift_start[ap_id] = current_time
            
            self.world_model_errors[ap_id].append({
                'error': error,
                'threshold': threshold,
                'time': current_time
            })
            
            # Check duration
            drift_duration = current_time - self.world_model_drift_start[ap_id]
            drift_duration_hours = drift_duration / 3600
            
            if drift_duration_hours >= self.world_model_config.drift_duration_hours:
                return True, f"Drift detected: error {error:.3f} > {threshold:.3f} for {drift_duration_hours:.1f}h - disable auto-apply and retrain"
        else:
            # Reset drift tracking if error is acceptable
            if ap_id in self.world_model_errors:
                del self.world_model_errors[ap_id]
            if ap_id in self.world_model_drift_start:
                del self.world_model_drift_start[ap_id]
        
        return False, "No drift detected"
    
    def is_auto_apply_disabled(self, ap_id: str) -> bool:
        """Check if auto-apply is disabled due to drift"""
        return ap_id in self.world_model_errors and len(self.world_model_errors[ap_id]) > 0


def create_ml_gates(classifier_config: Optional[ClassifierGateConfig] = None,
                   world_model_config: Optional[WorldModelGateConfig] = None) -> MLGates:
    """Factory function to create ML gates"""
    return MLGates(classifier_config=classifier_config, world_model_config=world_model_config)

