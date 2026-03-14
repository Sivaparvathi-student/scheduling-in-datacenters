# utils/scheduler.py
import numpy as np
import pandas as pd

class WorkloadScheduler:
    def __init__(self, predictor):
        """
        Initialize scheduler with a ThermalPredictor instance
        """
        self.predictor = predictor
        self.placement_history = []  # Track where tasks were placed
        
    def find_coolest_servers(self, current_data, n_servers=3):
        """
        Find n servers with lowest predicted temperatures
        
        Args:
            current_data: DataFrame with recent data for all servers
            n_servers: number of coolest servers to return
        
        Returns:
            list: [(server_id, predicted_temp), ...] sorted by temp ascending
        """
        # Get predictions for all servers
        predictions = self.predictor.predict_batch(current_data)
        
        if not predictions:
            return []
        
        # Sort by temperature (coolest first)
        sorted_servers = sorted(predictions.items(), key=lambda x: x[1])
        
        return sorted_servers[:n_servers]
    
    def schedule_task(self, current_data, task_size='medium'):
        """
        Schedule a new task to the coolest available server
        
        Args:
            current_data: DataFrame with recent data
            task_size: 'small', 'medium', or 'large' (affects server selection)
        
        Returns:
            dict: selected server info or None
        """
        coolest = self.find_coolest_servers(current_data, n_servers=5)
        
        if not coolest:
            return None
        
        # Simple logic: pick the coolest server
        selected_server, predicted_temp = coolest[0]
        
        # Get server details
        server_info = current_data[current_data['server_id'] == selected_server].iloc[0]
        
        # Record placement
        placement = {
            'timestamp': pd.Timestamp.now(),
            'server_id': selected_server,
            'predicted_temp': predicted_temp,
            'task_size': task_size
        }
        self.placement_history.append(placement)
        
        return {
            'server_id': selected_server,
            'row': server_info['row'],
            'rack': server_info['rack'],
            'predicted_temp': predicted_temp,
            'current_cpu': server_info['cpu_utilization'],
            'current_temp': server_info['temperature_c']
        }
    
    def get_placement_stats(self):
        """
        Return statistics about task placements
        """
        if not self.placement_history:
            return "No placements yet"
        
        df = pd.DataFrame(self.placement_history)
        stats = {
            'total_tasks': len(df),
            'avg_predicted_temp': df['predicted_temp'].mean(),
            'most_used_server': df['server_id'].mode()[0] if not df.empty else None
        }
        return stats
    
    def simulate_workload(self, current_data, n_tasks=5):
        """
        Simulate placing multiple tasks
        """
        results = []
        for i in range(n_tasks):
            task_size = np.random.choice(['small', 'medium', 'large'])
            result = self.schedule_task(current_data, task_size)
            if result:
                results.append(result)
        return results