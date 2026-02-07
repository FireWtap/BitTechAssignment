import pandas as pd
import numpy as np
import pickle
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from .base_model import BaseModel
from ..preprocessor import Preprocessor

from interpret.glassbox import ExplainableBoostingRegressor

class ExplainableBoosterModel(BaseModel):
    """
    Explainable Boosting Machine (EBM) implementation for machinery price prediction.
    Inherits from BaseModel and implements EBM-specific functionality using the interpret library.
    """
    
    def __init__(self, preprocessor: Preprocessor, hyperparameters: dict = None):
        """
        Initialize EBM model with default or custom hyperparameters.
        
        Args:
            preprocessor: Fitted preprocessor instance
            hyperparameters: Dictionary of EBM hyperparameters
        """
        # Default hyperparameters based on typical EBM defaults
        default_params = {
            'max_bins': 256,
            'max_interaction_bins': 32,
            'interactions': 10,
            'outer_bags': 8,
            'inner_bags': 0,
            'learning_rate': 0.01,
            'validation_size': 0.15,
            'early_stopping_rounds': 50,
            'early_stopping_tolerance': 1e-4,
            'max_rounds': 5000,
            'min_samples_leaf': 2,
            'max_leaves': 3,
            'n_jobs': -1,
            'random_state': 42,
        }
        
        # Merge with provided hyperparameters
        if hyperparameters:
            default_params.update(hyperparameters)
            
        super().__init__(preprocessor, default_params, model_name="EBM")
        
        # EBM-specific attributes
        self.global_explanation_ = None
        self.local_explanation_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
            verbose: bool = True) -> 'ExplainableBoosterModel':
        """
        Train the EBM model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Optional validation features (EBM handles validation internally usually, but we can pass it if we want to be explicit)
            y_val: Optional validation target
            verbose: Whether to print training progress
            
        Returns:
            self: Fitted model instance
        """
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        print(f"Training samples: {len(X_train):,}")
        if X_val is not None:
            print(f"Validation samples: {len(X_val):,}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Hyperparameters: {len(self.hyperparameters)}")
        print(f"{'='*60}\n")
        
        # Start timer
        start_time = time.time()
        
        # Store feature names
        self.feature_names_ = X_train.columns.tolist()
        
        # Initialize EBM model
        self.model = ExplainableBoostingRegressor(**self.hyperparameters)
        
        # Train
        # Note: EBM has built-in validation split if validation_size > 0 in init.
        # However, since we have explicit validation sets, we might want to use them?
        # EBM's fit doesn't readily accept a separate validation set in the same way XGBoost does with eval_set.
        # It usually splits internally from X_train. 
        # For consistency with the pipeline, we'll feed it X_train and let it split internally 
        # OR we could merge X_train and X_val if we wanted to use all data, but let's stick to X_train 
        # to carry out the same protocol as other models (where dev set is separate).
        # We can simulate the validation by just training on X_train.
        
        print("Training model...")
        self.model.fit(X_train, y_train)
            
        # Extract feature importance (global explanation)
        self.global_explanation_ = self.model.explain_global()
        self.feature_importance_ = self.global_explanation_.data()['scores']
        # EBM feature importance/scores might be different in length/structure (includes interactions)
        # We'll normalize or handle this in get_feature_importance if needed.
        
        # Calculate training time
        self.training_time = time.time() - start_time
        self.is_fitted = True
        
        print(f"\n✓ Training completed in {self.training_time:.2f}s")
        
        # Evaluate on training set
        train_metrics = self.evaluate(X_train, y_train, "train")
        print(f"\nTraining Metrics:")
        print(f"  RMSE: ${train_metrics['rmse']:,.2f}")
        print(f"  MAE:  ${train_metrics['mae']:,.2f}")
        print(f"  R²:   {train_metrics['r2']:.4f}")
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val, "validation")
            print(f"\nValidation Metrics:")
            print(f"  RMSE: ${val_metrics['rmse']:,.2f}")
            print(f"  MAE:  ${val_metrics['mae']:,.2f}")
            print(f"  R²:   {val_metrics['r2']:.4f}")
        
        print(f"{'='*60}\n")
        
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained EBM model.
        
        Args:
            X: Features to predict on
            
        Returns:
            predictions: Numpy array of predictions
        """
        if not self.is_fitted:
            raise ValueError(f"{self.model_name} is not fitted yet. Call fit() first.")
        
        return self.model.predict(X)

    def save_model(self, filepath: str):
        """
        Save the trained EBM model and metadata.
        
        Args:
            filepath: Path where model should be saved (without extension)
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted model. Train the model first.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model using pickle (EBM standard)
        model_path = filepath.with_suffix('.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {model_path}")
        
        # Save metadata
        metadata_path = filepath.with_suffix('.metadata.json')
        self.save_metadata(str(metadata_path))
        
        # Save preprocessor
        preprocessor_path = filepath.with_suffix('.preprocessor.pkl')
        self.preprocessor.save(str(preprocessor_path))

    def load_model(self, filepath: str):
        """
        Load a trained EBM model from disk.
        
        Args:
            filepath: Path to saved model (without extension)
        """
        filepath = Path(filepath)
        
        # Load model
        model_path = filepath.with_suffix('.pkl')
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✓ Model loaded from {model_path}")
        
        # Load metadata
        metadata_path = filepath.with_suffix('.metadata.json')
        if metadata_path.exists():
            self.load_metadata(str(metadata_path))
            
        self.is_fitted = True
        
        # Load global explanation if possible (re-generate)
        try:
             self.global_explanation_ = self.model.explain_global()
             self.feature_importance_ = self.global_explanation_.data()['scores']
        except:
            print("Warning: Could not regenerate global explanation on load.")

        # Load preprocessor if available
        preprocessor_path = filepath.with_suffix('.preprocessor.pkl')
        if preprocessor_path.exists():
            self.preprocessor = Preprocessor.load(str(preprocessor_path))
        else:
             print(f"Warning: Preprocessor file not found at {preprocessor_path}. Using empty/dummy preprocessor.")

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance based on EBM's global explanation.
        """
        if self.model is None or not self.is_fitted:
             raise ValueError("Model not fitted")
             
        # EBM provides importance for features + interactions
        # We can extract them from global_explanation_
        if self.global_explanation_ is None:
            self.global_explanation_ = self.model.explain_global()
            
        data = self.global_explanation_.data()
        names = data['names']
        scores = data['scores']
        
        importance_df = pd.DataFrame({
            'feature': names,
            'importance': scores
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df

    def tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series,
                        n_trials: int = 50,
                        timeout: int = 3600) -> Dict[str, Any]:
        """
        Hyperparameter tuning using Optuna.
        """
        import optuna
        from optuna.samplers import TPESampler
        
        print(f"\n{'='*60}")
        print(f"Hyperparameter Tuning for {self.model_name}")
        print(f"{'='*60}")
        print(f"Trials: {n_trials}")
        print(f"Timeout: {timeout}s ({timeout/60:.1f} minutes)")
        print(f"{'='*60}\n")
        
        def objective(trial):
            """Optuna objective function."""
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1, log=True),
                'max_bins': trial.suggest_int('max_bins', 64, 512),
                'max_interaction_bins': trial.suggest_int('max_interaction_bins', 16, 64),
                'interactions': trial.suggest_int('interactions', 0, 20),
                'outer_bags': 4, # Reduce for speed during tuning
                'inner_bags': 0,
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_leaves': trial.suggest_int('max_leaves', 2, 5),
                'random_state': 42,
                'n_jobs': -1
            }
            
            # Train model
            model = ExplainableBoostingRegressor(**params)
            # EBM doesn't natively use eval_set in fit for early stopping in the same way as XGBoost
            # It uses validation_size in init. We can simulate this by passing X_train and letting it split,
            # BUT we want to optimize for performance on OUR X_val.
            # So we fit on X_train and evaluate on X_val.
            
            model.fit(X_train, y_train)
            
            # Return validation RMSE
            y_pred = model.predict(X_val)
            rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))
            
            return rmse
        
        # Create and run study
        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
        
        # Get best parameters
        best_params = study.best_params
        best_params.update({
            'outer_bags': 8, # Restore to default/higher for final model
            'inner_bags': 0,
            'random_state': 42,
            'n_jobs': -1,
            'validation_size': 0.15 # Restore validation size
        })
        
        self.best_hyperparameters_ = best_params
        
        print(f"\n{'='*60}")
        print(f"Best RMSE: ${study.best_value:,.2f}")
        print(f"\nBest Hyperparameters:")
        for param, value in best_params.items():
            if param not in ['random_state', 'n_jobs']:
                print(f"  {param}: {value}")
        print(f"{'='*60}\n")
        
        return best_params

    def retrain_with_best_params(self, X_train: pd.DataFrame, y_train: pd.Series,
                                 X_val: pd.DataFrame, y_val: pd.Series) -> 'ExplainableBoosterModel':
        """
        Retrain model using best hyperparameters from tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (not strictly used during fit for EBM in this wrapper, but kept for signature consistency)
            y_val: Validation target
            
        Returns:
            self: Retrained model instance
        """
        if self.best_hyperparameters_ is None:
            raise ValueError("No best hyperparameters found. Run tune_hyperparameters() first.")
        
        print("\nRetraining with best hyperparameters...")
        self.hyperparameters = self.best_hyperparameters_
        return self.fit(X_train, y_train, X_val, y_val)
