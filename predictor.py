# utils/predictor.py
import numpy as np
import pandas as pd
import pickle
from tensorflow.keras.models import load_model
import os
import joblib

class ThermalPredictor:
    def __init__(self, model_path='model.h5', scaler_path='scaler.pkl'):
        """
        Initialize predictor with trained model and scaler
        """
        # Check if files exist
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        
        # Load model and scaler
        self.model = load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        
        # Feature columns used during training
        self.feature_cols = ['cpu_utilization', 'memory_utilization', 
                              'tasks_last_30min', 'time_since_cooldown',
                              'x_position', 'y_position', 'cooling_active', 'hotspot']
        
    def predict_temperature(self, server_history):
        """
        Predict temperature 30 minutes ahead
        
        Args:
            server_history: DataFrame with last 24 timesteps for a server
                           (must contain self.feature_cols)
        
        Returns:
            predicted_temperature: float
        """
        if len(server_history) < 24:
            return None
        
        # Get last 24 steps
        recent_data = server_history[self.feature_cols].iloc[-24:].values
        
        # Scale
        scaled_data = self.scaler.transform(recent_data)
        
        # Reshape for model: (1, 24, n_features)
        input_sequence = scaled_data.reshape(1, 24, -1)
        
        # Predict
        pred_temp = self.model.predict(input_sequence, verbose=0)[0][0]
        
        return round(pred_temp, 2)
    
    def predict_batch(self, servers_data):
        """
        Predict temperatures for multiple servers
        
        Args:
            servers_data: DataFrame with all servers' recent history
        
        Returns:
            dict: {server_id: predicted_temperature}
        """
        predictions = {}
        
        for server_id in servers_data['server_id'].unique():
            server_history = servers_data[servers_data['server_id'] == server_id]
            pred = self.predict_temperature(server_history)
            if pred is not None:
                predictions[server_id] = pred
        
        return predictions
    
    def detect_hotspots(self, predictions, threshold=32):
        """
        Identify servers predicted to exceed threshold
        
        Args:
            predictions: dict from predict_batch()
            threshold: temperature threshold for hotspot
        
        Returns:
            list: server_ids predicted to be hotspots
        """
        return [server for server, temp in predictions.items() if temp > threshold]