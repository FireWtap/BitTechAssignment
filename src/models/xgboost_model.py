import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from .base_model import BaseModel
from ..preprocessor import Preprocessor


class XGBoostModel(BaseModel):
    """
    XGBoost Regressor implementation for machinery price prediction.
    Inherits from BaseModel and implements XGBoost-specific functionality.
    """
    
    def __init__(self, preprocessor: Preprocessor, hyperparameters: dict = None):
        """
        Initialize XGBoost model with default or custom hyperparameters.
        
        Args:
            preprocessor: Fitted preprocessor instance
            hyperparameters: Dictionary of XGBoost hyperparameters
        """
        # Default hyperparameters (good starting point for regression)
        default_params = {
            'objective': 'reg:squarederror',
            'learning_rate': 0.1,
            'max_depth': 6,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'n_estimators': 100,
            'random_state': 42,
            'n_jobs': -1,
            'early_stopping_rounds': 50
        }
        
        # merge with provided hyperparameters
        if hyperparameters:
            default_params.update(hyperparameters)
        
        super().__init__(preprocessor, default_params, model_name="XGBoost")
        
        # XGBoost-specific attributes
        self.best_iteration_ = None
        self.eval_results_ = {}
        
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
        verbose: bool = True) -> 'XGBoostModel':
        """
        Train the XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Optional validation features for early stopping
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
        
        # Initialize XGBoost model
        self.model = xgb.XGBRegressor(**self.hyperparameters)
        
        # Prepare evaluation sets
        eval_set = [(X_train, y_train)]
        
        # Train with or without validation
        if X_val is not None and y_val is not None:
            print("Training with early stopping...")
            eval_set.append((X_val, y_val))
            
            # Simple fit - early_stopping_rounds is already in constructor
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=verbose
            )
            
            # Get best iteration
            if hasattr(self.model, 'best_iteration'):
                self.best_iteration_ = self.model.best_iteration
                print(f"\n✓ Best iteration: {self.best_iteration_}")
        else:
            print("Training without early stopping...")
            # Remove early_stopping_rounds for training without validation
            params_no_early_stop = {k: v for k, v in self.hyperparameters.items() 
                                    if k != 'early_stopping_rounds'}
            self.model = xgb.XGBRegressor(**params_no_early_stop)
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=verbose
            )
        
        # Store evaluation results
        self.eval_results_ = self.model.evals_result()
        
        # Extract feature importance
        self.feature_importance_ = self.model.feature_importances_
        
        # Log training metrics
        # XGBoost uses different keys: validation_0, validation_1, etc.
        if self.eval_results_:
            first_eval_key = list(self.eval_results_.keys())[0]
            if first_eval_key in self.eval_results_:
                metric_name = list(self.eval_results_[first_eval_key].keys())[0]
                train_metrics = self.eval_results_[first_eval_key][metric_name]
                
                for i, metric in enumerate(train_metrics):
                    val_metric = None
                    if len(self.eval_results_) > 1:
                        second_eval_key = list(self.eval_results_.keys())[1]
                        val_metrics = self.eval_results_[second_eval_key][metric_name]
                        if i < len(val_metrics):
                            val_metric = val_metrics[i]
                    self.log_training_step(i, metric, val_metric)
        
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
        Make predictions using the trained XGBoost model.
        
        Args:
            X: Features to predict on
            
        Returns:
            predictions: Numpy array of predictions
        """
        if not self.is_fitted:
            raise ValueError(f"{self.model_name} is not fitted yet. Call fit() first.")
        
        # Use best iteration if early stopping was used
        if self.best_iteration_ is not None:
            predictions = self.model.predict(
                X,
                iteration_range=(0, self.best_iteration_)
            )
        else:
            predictions = self.model.predict(X)
        
        return predictions
    
    def save_model(self, filepath: str):
        """
        Save the trained XGBoost model and metadata.
        
        Args:
            filepath: Path where model should be saved (without extension)
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted model. Train the model first.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model using XGBoost's native format (more efficient)
        model_path = filepath.with_suffix('.json')
        self.model.save_model(str(model_path))
        print(f"✓ Model saved to {model_path}")
        
        # Save metadata
        metadata_path = filepath.with_suffix('.metadata.json')
        self.save_metadata(str(metadata_path))
        
        # Save feature importance
        if self.feature_importance_ is not None:
            importance_path = filepath.with_suffix('.importance.csv')
            importance_df = self.get_feature_importance(top_n=len(self.feature_names_))
            importance_df.to_csv(importance_path, index=False)
            print(f"✓ Feature importance saved to {importance_path}")
            
        # Save preprocessor
        preprocessor_path = filepath.with_suffix('.preprocessor.pkl')
        self.preprocessor.save(str(preprocessor_path))
    
    def load_model(self, filepath: str):
        """
        Load a trained XGBoost model from disk.
        
        Args:
            filepath: Path to saved model (without extension)
        """
        filepath = Path(filepath)
        
        # Load model
        model_path = filepath.with_suffix('.json')
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = xgb.XGBRegressor()
        self.model.load_model(str(model_path))
        print(f"✓ Model loaded from {model_path}")
        
        # Load metadata
        metadata_path = filepath.with_suffix('.metadata.json')
        if metadata_path.exists():
            self.load_metadata(str(metadata_path))
        
        # Extract feature importance from loaded model
        self.feature_importance_ = self.model.feature_importances_
        
        self.is_fitted = True
        
        # Load preprocessor if available
        preprocessor_path = filepath.with_suffix('.preprocessor.pkl')
        if preprocessor_path.exists():
            self.preprocessor = Preprocessor.load(str(preprocessor_path))
        else:
             print(f"Warning: Preprocessor file not found at {preprocessor_path}. Using empty/dummy preprocessor.")
    
    
    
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
                'objective': 'reg:squarederror',
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
                'n_estimators': 1000,
                'early_stopping_rounds': 50,  # In constructor
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': 0
            }
            
            # Train model
            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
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
            'objective': 'reg:squarederror',
            'n_estimators': 1000,
            'early_stopping_rounds': 50,
            'random_state': 42,
            'n_jobs': -1
        })
        
        self.best_hyperparameters_ = best_params
        
        print(f"\n{'='*60}")
        print(f"Best RMSE: ${study.best_value:,.2f}")
        print(f"\nBest Hyperparameters:")
        for param, value in best_params.items():
            if param not in ['objective', 'random_state', 'n_jobs', 'early_stopping_rounds']:
                print(f"  {param}: {value}")
        print(f"{'='*60}\n")
        
        return best_params


    
    def retrain_with_best_params(self, X_train: pd.DataFrame, y_train: pd.Series,
                                 X_val: pd.DataFrame, y_val: pd.Series) -> 'XGBoostModel':
        """
        Retrain model using best hyperparameters from tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            self: Retrained model instance
        """
        if self.best_hyperparameters_ is None:
            raise ValueError("No best hyperparameters found. Run tune_hyperparameters() first.")
        
        print("\nRetraining with best hyperparameters...")
        self.hyperparameters = self.best_hyperparameters_
        return self.fit(X_train, y_train, X_val, y_val)
    
    def plot_learning_curves(self, save_path: Optional[str] = None):
        """
        Plot training and validation learning curves.
        
        Args:
            save_path: Optional path to save the plot
        """
        import matplotlib.pyplot as plt
        
        if not self.eval_results_:
            print("No evaluation results available. Train the model first.")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # XGBoost uses validation_0 (first eval set), validation_1 (second eval set), etc.
        print(f"Debug: eval_results keys = {list(self.eval_results_.keys())}")  # Debug
        
        plotted_something = False
        
        # Plot training curve (validation_0)
        if 'validation_0' in self.eval_results_:
            # Get metric name (usually 'rmse')
            metric_name = list(self.eval_results_['validation_0'].keys())[0]
            train_metric = self.eval_results_['validation_0'][metric_name]
            ax.plot(train_metric, label=f'Training {metric_name.upper()}', linewidth=2, color='#1f77b4')
            plotted_something = True
        
        # Plot validation curve (validation_1)
        if 'validation_1' in self.eval_results_:
            metric_name = list(self.eval_results_['validation_1'].keys())[0]
            val_metric = self.eval_results_['validation_1'][metric_name]
            ax.plot(val_metric, label=f'Validation {metric_name.upper()}', linewidth=2, color='#ff7f0e')
            plotted_something = True
            
            # Mark best iteration
            if self.best_iteration_ is not None:
                ax.axvline(x=self.best_iteration_, color='red', linestyle='--', 
                        linewidth=2, label=f'Best Iteration ({self.best_iteration_})')
        
        if not plotted_something:
            print("Warning: No data found to plot. Check eval_results structure.")
            print(f"Available keys: {list(self.eval_results_.keys())}")
            plt.close()
            return
        
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('RMSE ($)', fontsize=12)
        ax.set_title(f'{self.model_name} Learning Curves', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Add text box with final metrics
        if 'validation_1' in self.eval_results_:
            metric_name = list(self.eval_results_['validation_1'].keys())[0]
            final_train = self.eval_results_['validation_0'][metric_name][-1]
            final_val = self.eval_results_['validation_1'][metric_name][-1]
            
            textstr = f'Final Training {metric_name.upper()}: ${final_train:,.2f}\nFinal Validation {metric_name.upper()}: ${final_val:,.2f}'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Learning curves saved to {save_path}")
        
        plt.show()

    
    def plot_feature_importance(self, top_n: int = 20, save_path: Optional[str] = None):
        """
        Plot feature importance as horizontal bar chart.
        
        Args:
            top_n: Number of top features to plot
            save_path: Optional path to save the plot
        """
        import matplotlib.pyplot as plt
        
        importance_df = self.get_feature_importance(top_n=top_n)
        
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        
        ax.barh(range(len(importance_df)), importance_df['importance'])
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'{self.model_name} - Top {top_n} Features', fontsize=14, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature importance plot saved to {save_path}")
        
        plt.show()

    def evaluate_detailed(self, X: pd.DataFrame, y_true: pd.Series, output_dir: str, dataset_name: str = "test"):
        """
        Perform detailed evaluation: metrics, prediction CSVs, and plots.
        
        Args:
            X: Features
            y_true: True values
            output_dir: Directory to save outputs
            dataset_name: Name of dataset (e.g. "test")
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nRunning detailed evaluation on {dataset_name} set...")
        
        # 1. Get Predictions
        y_pred = self.predict(X)
        
        # 2. Calculate Metrics
        metrics = self.evaluate(X, y_true, dataset_name)
        print(f"Metrics: RMSE=${metrics['rmse']:,.2f}, MAE=${metrics['mae']:,.2f}, MAPE={metrics['mape']:.2f}%, R²={metrics['r2']:.4f}")
        
        # 3. Save Predictions CSV
        results_df = pd.DataFrame({
            'Actual_Price': y_true,
            'Predicted_Price': y_pred,
            'Error': y_true - y_pred,
            'Abs_Error': np.abs(y_true - y_pred)
        })
        
        csv_path = output_dir / f"{dataset_name}_predictions.csv"
        results_df.to_csv(csv_path, index=True)
        print(f"✓ Predictions saved to {csv_path}")
        
        # 4. Plot: Actual vs Predicted
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.5)
        
        # Ideal line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Prediction')
        
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title(f'Actual vs Predicted Prices ({dataset_name})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = output_dir / f"{dataset_name}_actual_vs_predicted.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"✓ Actual vs Predicted plot saved to {plot_path}")
        
        # 5. Plot: Residuals
        residuals = y_true - y_pred
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=y_pred, y=residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price')
        plt.ylabel('Residuals (Actual - Predicted)')
        plt.title(f'Residual Plot ({dataset_name})')
        plt.grid(True, alpha=0.3)
        
        resid_path = output_dir / f"{dataset_name}_residuals.png"
        plt.savefig(resid_path, dpi=300)
        plt.close()
        print(f"✓ Residual plot saved to {resid_path}")
        
        # 6. Plot: Error Distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(residuals, kde=True, bins=50)
        plt.xlabel('Residual Error')
        plt.title(f'Distribution of Residuals ({dataset_name})')
        
        hist_path = output_dir / f"{dataset_name}_error_distribution.png"
        plt.savefig(hist_path, dpi=300)
        plt.close()
        print(f"✓ Error distribution plot saved to {hist_path}")
