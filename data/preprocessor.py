import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple

class DataPreprocessor:
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series data."""
        sequences = []
        targets = []
        
        for i in range(len(data) - self.window_size - 1):
            seq = data[i:i + self.window_size]
            target = data[i + self.window_size]  # Next time step
            
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def normalize_features(self, data: np.ndarray, fit: bool = False) -> np.ndarray:
        """Normalize feature data."""
        original_shape = data.shape
        
        # Reshape for scaling
        if len(original_shape) == 3:  # [samples, timesteps, features]
            data_2d = data.reshape(-1, original_shape[-1])
        else:
            data_2d = data
        
        # Fit or transform
        if fit:
            scaled_data = self.scaler.fit_transform(data_2d)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            scaled_data = self.scaler.transform(data_2d)
        
        # Reshape back
        scaled_data = scaled_data.reshape(original_shape)
        
        return scaled_data
    
    def preprocess_for_training(self, train_data: np.ndarray, test_data: np.ndarray) -> Tuple:
        """Preprocess training and testing data."""
        # Normalize training data and fit scaler
        train_normalized = self.normalize_features(train_data, fit=True)
        
        # Normalize testing data with same scaler
        test_normalized = self.normalize_features(test_data, fit=False)
        
        # Create sequences
        X_train, y_train = self.create_sequences(train_normalized)
        X_test, y_test = self.create_sequences(test_normalized)
        
        print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
        
        return X_train, y_train, X_test, y_test