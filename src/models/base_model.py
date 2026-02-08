import pandas as pd
import numpy as np
import json
import time
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime
from abc import ABC, abstractmethod 

from ..preprocessor import Preprocessor


class BaseModel(ABC): # by using ABC we ensure that all models inherit from this class and implement the abstract methods
    """
    This class contains a base implementation for all the models we will want to train on our dataset.
    Provides common interface and utilities for training, prediction, evaluation, and persistence.
    All model implementations (XGBoost, EBM, which are my targets) should inherit from this class.
    """
    
    def __init__(self, preprocessor: Preprocessor, hyperparameters: dict = None, model_name: str = "BaseModel"):
        """
        Initialize the base model.
        
        Args:
            preprocessor: Fitted preprocessor instance
            hyperparameters: Dictionary of model-specific hyperparameters
            model_name: Name identifier for the model
        """
        self.preprocessor = preprocessor
        self.hyperparameters = hyperparameters or {}
        self.model_name = model_name
        self.model = None  
        
        # training metadata
        self.is_fitted = False
        self.training_time = None
        self.training_history = {
            'train_metrics': [],
            'val_metrics': [],
            'timestamps': []
        }
        
        # feature importance (if supported by model)
        self.feature_importance_ = None
        self.feature_names_ = None
        
        # best hyperparameters (after tuning)
        self.best_hyperparameters_ = None
        
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, 
            X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
            verbose: bool = True) -> 'BaseModel':
        """
        Train the model on the provided data.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Optional validation features for early stopping
            y_val: Optional validation target
            verbose: Whether to print training progress
            
        Returns:
            self: Fitted model instance
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict on
            
        Returns:
            predictions: Numpy array of predictions
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    def evaluate(self, X: pd.DataFrame, y_true: pd.Series, dataset_name: str = "test") -> dict:
        """
        Evaluate model performance using multiple regression metrics.
        
        Args:
            X: Features
            y_true: True target values
            dataset_name: Name of dataset for logging (e.g., "train", "val", "test")
            
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError(f"{self.model_name} is not fitted yet. Call fit() first.")
        
        # get predictions
        y_pred = self.predict(X)
        
        # calculate metrics
        metrics = self._calculate_metrics(y_true, y_pred)
        metrics['dataset'] = dataset_name
        metrics['model_name'] = self.model_name
        metrics['timestamp'] = datetime.now().isoformat()
        
        return metrics
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> dict:
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            metrics: Dictionary with RMSE, MAE, R², MAPE, etc.
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        # Convert to numpy arrays for consistency
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Core metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100  # Mean Absolute Percentage Error
        median_ae = np.median(np.abs(y_true - y_pred))  # Median Absolute Error
        max_error = np.max(np.abs(y_true - y_pred))  # Maximum error
        
        # Residual statistics
        residuals = y_true - y_pred
        residual_std = np.std(residuals)
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'r2': float(r2),
            'mape': float(mape),
            'median_absolute_error': float(median_ae),
            'max_error': float(max_error),
            'residual_std': float(residual_std),
            'n_samples': len(y_true)
        } # these are common regression metrics 

    @abstractmethod
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path where model should be saved
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    @abstractmethod
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to saved model
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance scores (if supported by model).
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with features and importance scores
        """
        if self.feature_importance_ is None:
            raise ValueError(f"{self.model_name} does not support feature importance or not fitted yet.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': self.feature_importance_
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df
    
    def save_metadata(self, filepath: str):
        """
        Save model metadata (hyperparameters, training history, metrics).
        Very important for reproducibility and tracking experiments.
        
        Args:
            filepath: Path to save metadata JSON
        """
        metadata = {
            'model_name': self.model_name,
            'hyperparameters': self.hyperparameters,
            'best_hyperparameters': self.best_hyperparameters_,
            'is_fitted': self.is_fitted,
            'training_time': self.training_time,
            'training_history': self.training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        # Convert numpy types to native Python types for JSON serialization
        metadata = self._convert_to_serializable(metadata)
        
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"✓ Metadata saved to {filepath}")
    
    def load_metadata(self, filepath: str):
        """
        Load model metadata from JSON file.
        
        Args:
            filepath: Path to metadata JSON
        """
        with open(filepath, 'r') as f:
            metadata = json.load(f)
        
        self.model_name = metadata.get('model_name', self.model_name)
        self.hyperparameters = metadata.get('hyperparameters', {})
        self.best_hyperparameters_ = metadata.get('best_hyperparameters')
        self.is_fitted = metadata.get('is_fitted', False)
        self.training_time = metadata.get('training_time')
        self.training_history = metadata.get('training_history', {})
        
        print(f"✓ Metadata loaded from {filepath}")
    
    def _convert_to_serializable(self, obj: Any) -> Any:
        """
        Recursively convert numpy types to native Python types for JSON serialization.
        
        Args:
            obj: Object to convert
            
        Returns:
            Converted object
        """
        if isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    def log_training_step(self, epoch: int, train_metric: float, val_metric: Optional[float] = None):
        """
        Log metrics during training for monitoring and visualization.
        
        Args:
            epoch: Current epoch/iteration number
            train_metric: Training metric value (e.g., RMSE)
            val_metric: Optional validation metric value
        """
        self.training_history['train_metrics'].append(train_metric)
        if val_metric is not None:
            self.training_history['val_metrics'].append(val_metric)
        self.training_history['timestamps'].append(datetime.now().isoformat())
    
    def get_training_summary(self) -> str:
        """
        Get a formatted summary of model training.
        
        Returns:
            summary: String with training information
        """
        summary = f"\n{'='*60}\n"
        summary += f"{self.model_name} Training Summary\n"
        summary += f"{'='*60}\n"
        summary += f"Status: {'Fitted ✓' if self.is_fitted else 'Not fitted ✗'}\n"
        summary += f"Training time: {self.training_time:.2f}s\n" if self.training_time else "Training time: N/A\n"
        summary += f"Hyperparameters: {len(self.hyperparameters)} parameters\n"
        
        if self.training_history['train_metrics']:
            summary += f"\nTraining progress:\n"
            summary += f"  Initial train metric: {self.training_history['train_metrics'][0]:.4f}\n"
            summary += f"  Final train metric: {self.training_history['train_metrics'][-1]:.4f}\n"
            
            if self.training_history['val_metrics']:
                summary += f"  Initial val metric: {self.training_history['val_metrics'][0]:.4f}\n"
                summary += f"  Final val metric: {self.training_history['val_metrics'][-1]:.4f}\n"
        
        summary += f"{'='*60}\n"
        return summary
    
    def __repr__(self) -> str:
        """String representation of the model."""
        return f"{self.model_name}(fitted={self.is_fitted}, n_params={len(self.hyperparameters)})"
    
    def __str__(self) -> str:
        """User-friendly string representation."""
        return self.get_training_summary()
