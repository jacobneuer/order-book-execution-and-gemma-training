"""
Wrapper for using trained DNN model for real-time trading decisions.
"""

import numpy as np
import os
from dnn_model import DNNTrainer
from dnn_data_generator import JaxLOBDataGenerator


class DNNExecutionPredictor:
    """Use trained DNN to predict EXECUTE/HOLD decisions."""
    
    def __init__(self, model_path: str = "results/dnn_model.pkl"):
        self.model_path = model_path
        self.trainer = None
        self.generator = JaxLOBDataGenerator()
        
        if os.path.exists(model_path):
            self.load(model_path)
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
    
    def load(self, model_path: str):
        """Load trained model."""
        self.trainer = DNNTrainer()
        self.trainer.load(model_path)
        print(f"✓ Loaded model from {model_path}")
    
    def predict_from_orderbook(
        self,
        orderbook: np.ndarray,
        step: int,
        orders_done: int = 0,
        return_confidence: bool = False
    ):
        """Predict decision from orderbook snapshot.
        
        Args:
            orderbook: LOBSTER orderbook array
            step: Current timestep
            orders_done: Number of orders completed
            return_confidence: Also return confidence
            
        Returns:
            Decision (0=HOLD, 1=EXECUTE) or (decision, confidence)
        """
        # Extract features
        features = self.generator.extract_orderbook_features(orderbook, step)
        features = features.reshape(1, -1)  # Add batch dimension
        
        # Get prediction
        decision = int(self.trainer.predict(features)[0])
        
        if return_confidence:
            confidence = float(self.trainer.predict_proba(features)[0])
            return decision, confidence
        
        return decision
    
    def predict_batch(
        self,
        orderbook: np.ndarray,
        steps: np.ndarray,
        return_confidence: bool = False
    ) -> np.ndarray:
        """Batch predict for multiple timesteps.
        
        Args:
            orderbook: LOBSTER orderbook
            steps: Array of timestep indices
            return_confidence: Also return confidences
            
        Returns:
            (n_steps,) array of decisions
        """
        features_list = []
        for step in steps:
            features = self.generator.extract_orderbook_features(orderbook, step)
            features_list.append(features)
        
        features = np.array(features_list)
        decisions = self.trainer.predict(features)
        
        if return_confidence:
            confidences = self.trainer.predict_proba(features)
            return decisions, confidences
        
        return decisions


if __name__ == "__main__":
    # Test predictor
    try:
        predictor = DNNExecutionPredictor("results/dnn_model.pkl")
        
        # Create dummy orderbook
        dummy_ob = np.random.randn(100, 40).astype(np.float32)
        
        # Single prediction
        decision = predictor.predict_from_orderbook(dummy_ob, step=10)
        print(f"Decision at step 10: {decision} (0=HOLD, 1=EXECUTE)")
        
        # With confidence
        decision, conf = predictor.predict_from_orderbook(
            dummy_ob, step=10, return_confidence=True
        )
        print(f"Decision: {decision}, Confidence: {conf:.4f}")
        
    except FileNotFoundError as e:
        print(f"Model not trained yet. Run: python train_dnn.py")
