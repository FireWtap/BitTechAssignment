import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from src.data_loader import DataLoader
from src.preprocessor import Preprocessor
from src.models.xgboost_model import XGBoostModel
from src.models.explainable_booster_model import ExplainableBoosterModel


SEED = 42
RAW_DATASET_PATH = "./data/raw/BIT_AI_assignment_data (2).csv"
PROCESSED_DATA_DIR = "./data/processed"
MODELS_DIR = "./outputs/models"
FIGURES_DIR = "./outputs/figures"


def preprocess_data():
    """
    Load raw data, split, preprocess, and save processed datasets.
    """
    print("\n" + "="*70)
    print("DATA PREPROCESSING PIPELINE")
    print("="*70 + "\n")
    
    # Setting a seed for reproducibility
    np.random.seed(SEED)
    
    # Load the dataset
    print("Step 1: Loading raw data...")
    dataset_raw = DataLoader(filepath=RAW_DATASET_PATH)
    dataset_raw.load_data()
    
    # Split into train, dev, and test (80-10-10 split)
    print("\nStep 2: Splitting data...")
    train, dev, test = dataset_raw.split_data(
        test_size=0.1, 
        val_size=0.1, 
        random_state=SEED
    )
    
    # Initialize preprocessor and fit on training data
    print("\nStep 3: Preprocessing...")
    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train)
    
    # Using the statistics from the training set, transform dev and test sets
    X_dev, y_dev = preprocessor.transform(dev)
    X_test, y_test = preprocessor.transform(test)
    
    # Save the preprocessed datasets
    print("\nStep 4: Saving preprocessed data...")
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    X_train.to_csv(f"{PROCESSED_DATA_DIR}/X_train.csv", index=False)
    y_train.to_csv(f"{PROCESSED_DATA_DIR}/y_train.csv", index=False, header=True)
    X_dev.to_csv(f"{PROCESSED_DATA_DIR}/X_dev.csv", index=False)
    y_dev.to_csv(f"{PROCESSED_DATA_DIR}/y_dev.csv", index=False, header=True)
    X_test.to_csv(f"{PROCESSED_DATA_DIR}/X_test.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DATA_DIR}/y_test.csv", index=False, header=True)
    
    print(f"\n✓ Preprocessed data saved to {PROCESSED_DATA_DIR}/")
    print(f"\nDataset sizes:")
    print(f"  Train: {X_train.shape}")
    print(f"  Dev:   {X_dev.shape}")
    print(f"  Test:  {X_test.shape}")
    
    # Save the fitted preprocessor
    preprocessor_path = Path(PROCESSED_DATA_DIR) / "preprocessor.pkl"
    preprocessor.save(str(preprocessor_path))
    
    print("\n" + "="*70 + "\n")
    
    return preprocessor


def load_preprocessed_data():
    """
    Load preprocessed datasets from disk.
    
    Returns:
        Tuple of (X_train, y_train, X_dev, y_dev, X_test, y_test)
    """
    print("\n" + "="*70)
    print("LOADING PREPROCESSED DATA")
    print("="*70 + "\n")
    
    # Check if preprocessed data exists
    required_files = [
        'X_train.csv', 'y_train.csv',
        'X_dev.csv', 'y_dev.csv',
        'X_test.csv', 'y_test.csv'
    ]
    
    for file in required_files:
        filepath = Path(PROCESSED_DATA_DIR) / file
        if not filepath.exists():
            raise FileNotFoundError(
                f"Preprocessed data not found: {filepath}\n"
                f"Please run preprocessing first: python main.py --preprocess"
            )
    
    # Load data
    X_train = pd.read_csv(f"{PROCESSED_DATA_DIR}/X_train.csv")
    y_train = pd.read_csv(f"{PROCESSED_DATA_DIR}/y_train.csv").squeeze()
    X_dev = pd.read_csv(f"{PROCESSED_DATA_DIR}/X_dev.csv")
    y_dev = pd.read_csv(f"{PROCESSED_DATA_DIR}/y_dev.csv").squeeze()
    X_test = pd.read_csv(f"{PROCESSED_DATA_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{PROCESSED_DATA_DIR}/y_test.csv").squeeze()
    
    print(f"✓ Loaded preprocessed data from {PROCESSED_DATA_DIR}/")
    print(f"\nDataset sizes:")
    print(f"  Train: {X_train.shape}")
    print(f"  Dev:   {X_dev.shape}")
    print(f"  Test:  {X_test.shape}")
    print("\n" + "="*70 + "\n")
    
    return X_train, y_train, X_dev, y_dev, X_test, y_test


def train_xgboost(tune: bool = False, n_trials: int = 50):
    """
    Train XGBoost model.
    
    Args:
        tune: Whether to perform hyperparameter tuning
        n_trials: Number of tuning trials (if tune=True)
    """
    print("\n" + "="*70)
    print("TRAINING XGBOOST MODEL")
    print("="*70 + "\n")
    
    # Load preprocessed data
    X_train, y_train, X_dev, y_dev, X_test, y_test = load_preprocessed_data()
    
    # Create output directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    
    # Load the fitted preprocessor
    preprocessor_path = Path(PROCESSED_DATA_DIR) / "preprocessor.pkl"
    if preprocessor_path.exists():
        print(f"Loading fitted preprocessor from {preprocessor_path}...")
        preprocessor = Preprocessor.load(str(preprocessor_path))
    else:
        print("Warning: Preprocessor file not found. Initializing unfitted preprocessor.")
        print("Note: Model saving may fail or result in incomplete artifact.")
        preprocessor = Preprocessor()
    
    # Initialize XGBoost model
    xgb_model = XGBoostModel(preprocessor)
    
    # Train baseline model
    print("Training baseline XGBoost model...\n")
    xgb_model.fit(X_train, y_train, X_dev, y_dev, verbose=True)
    
    # Save baseline model
    baseline_path = Path(MODELS_DIR) / "xgboost_baseline"
    xgb_model.save_model(str(baseline_path))
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    xgb_model.plot_learning_curves(
        save_path=f"{FIGURES_DIR}/xgboost_baseline_learning_curves.png"
    )
    xgb_model.plot_feature_importance(
        top_n=15,
        save_path=f"{FIGURES_DIR}/xgboost_baseline_feature_importance.png"
    )
    
    # Hyperparameter tuning if requested
    if tune:
        print("\n" + "="*70)
        print("HYPERPARAMETER TUNING")
        print("="*70 + "\n")
        
        best_params = xgb_model.tune_hyperparameters(
            X_train, y_train, X_dev, y_dev,
            n_trials=n_trials,
            timeout=3600  # 1 hour max
        )
        
        # Retrain with best parameters
        print("\nRetraining with best hyperparameters...")
        xgb_model.retrain_with_best_params(X_train, y_train, X_dev, y_dev)
        
        # Save tuned model
        tuned_path = Path(MODELS_DIR) / "xgboost_tuned"
        xgb_model.save_model(str(tuned_path))
        
        # Generate visualizations for tuned model
        print("\nGenerating visualizations for tuned model...")
        xgb_model.plot_learning_curves(
            save_path=f"{FIGURES_DIR}/xgboost_tuned_learning_curves.png"
        )
        xgb_model.plot_feature_importance(
            top_n=15,
            save_path=f"{FIGURES_DIR}/xgboost_tuned_feature_importance.png"
        )
    
    # Final evaluation on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70 + "\n")
    
    test_metrics = xgb_model.evaluate(X_test, y_test, "test")
    
    print(f"Test Set Performance:")
    print(f"  RMSE:  ${test_metrics['rmse']:,.2f}")
    print(f"  MAE:   ${test_metrics['mae']:,.2f}")
    print(f"  R²:    {test_metrics['r2']:.4f}")
    print(f"  MAPE:  {test_metrics['mape']:.2f}%")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70 + "\n")
    
    print(f"Models saved to: {MODELS_DIR}/")
    print(f"Figures saved to: {FIGURES_DIR}/")
    print("\n")


def train_ebm(tune: bool = False, n_trials: int = 50):
    """
    Train EBM (Explainable Boosting Machine) model.
    
    Args:
        tune: Whether to perform hyperparameter tuning
        n_trials: Number of tuning trials (if tune=True)
    """
    print("\n" + "="*70)
    print("TRAINING EBM MODEL")
    print("="*70 + "\n")
    
    # Load preprocessed data
    X_train, y_train, X_dev, y_dev, X_test, y_test = load_preprocessed_data()
    
    # Create output directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    
    # Load the fitted preprocessor
    preprocessor_path = Path(PROCESSED_DATA_DIR) / "preprocessor.pkl"
    if preprocessor_path.exists():
        print(f"Loading fitted preprocessor from {preprocessor_path}...")
        preprocessor = Preprocessor.load(str(preprocessor_path))
    else:
        print("Warning: Preprocessor file not found. Initializing unfitted preprocessor.")
        preprocessor = Preprocessor()
    
    # Initialize EBM model
    ebm_model = ExplainableBoosterModel(preprocessor)
    
    # Train model
    print("Training EBM model...\n")
    ebm_model.fit(X_train, y_train, X_dev, y_dev, verbose=True)
    
    # Save model
    model_path = Path(MODELS_DIR) / "ebm_baseline"
    ebm_model.save_model(str(model_path))

    # Hyperparameter tuning if requested
    if tune:
        print("\n" + "="*70)
        print("HYPERPARAMETER TUNING")
        print("="*70 + "\n")
        
        best_params = ebm_model.tune_hyperparameters(
            X_train, y_train, X_dev, y_dev,
            n_trials=n_trials,
            timeout=3600  # 1 hour max
        )
        
        # Retrain with best parameters
        print("\nRetraining with best hyperparameters...")
        ebm_model.retrain_with_best_params(X_train, y_train, X_dev, y_dev)
        
        # Save tuned model
        tuned_path = Path(MODELS_DIR) / "ebm_tuned"
        ebm_model.save_model(str(tuned_path))
    
    # Final evaluation on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70 + "\n")
    
    test_metrics = ebm_model.evaluate(X_test, y_test, "test")
    
    print(f"Test Set Performance:")
    print(f"  RMSE:  ${test_metrics['rmse']:,.2f}")
    print(f"  MAE:   ${test_metrics['mae']:,.2f}")
    print(f"  R²:    {test_metrics['r2']:.4f}")
    print(f"  MAPE:  {test_metrics['mape']:.2f}%")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70 + "\n")
    
    print(f"Models saved to: {MODELS_DIR}/")


def main():
    """
    Main entry point with CLI argument parsing.
    """
    parser = argparse.ArgumentParser(
        description="Machinery Price Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (preprocess + train)
  python main.py
  
  # Only preprocess data
  python main.py --preprocess
  
  # Train XGBoost (assumes data is preprocessed)
  python main.py --train xgboost --skip-preprocessing
  
  # Train XGBoost with hyperparameter tuning
  python main.py --train xgboost --skip-preprocessing --tune --trials 100
  
  # Train EBM
  python main.py --train ebm --skip-preprocessing
        """
    )
    
    # Main arguments
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Run data preprocessing pipeline'
    )
    
    parser.add_argument(
        '--skip-preprocessing',
        action='store_true',
        help='Skip preprocessing and load existing preprocessed data'
    )
    
    parser.add_argument(
        '--train',
        type=str,
        choices=['xgboost', 'ebm', 'all'],
        help='Train specified model(s)'
    )
    
    # Training options
    parser.add_argument(
        '--tune',
        action='store_true',
        help='Perform hyperparameter tuning'
    )
    
    parser.add_argument(
        '--trials',
        type=int,
        default=50,
        help='Number of hyperparameter tuning trials (default: 50)'
    )
    
    parser.add_argument(
        '--evaluate',
        type=str,
        default=None,
        help='Name of model to evaluate (e.g. xgboost_tuned)'
    )
    
    parser.add_argument(
        '--save-predictions',
        action='store_true',
        help='Save predictions and plots (implied by --evaluate)'
    )
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    np.random.seed(SEED)
    
    # Determine workflow based on arguments
    
    # Case 1: Only preprocessing requested
    if args.preprocess and not args.train:
        preprocess_data()
        return
    
    # Case 2: Training requested
    if args.train:
        # Preprocess first unless skip flag is set
        if not args.skip_preprocessing:
            print("Preprocessing data before training...")
            preprocess_data()
        
        # Train requested model(s)
        if args.train == 'xgboost':
            train_xgboost(tune=args.tune, n_trials=args.trials)
        
        elif args.train == 'ebm':
            train_ebm(tune=args.tune, n_trials=args.trials)
        
        elif args.train == 'all':
            train_xgboost(tune=args.tune, n_trials=args.trials)
            train_ebm(tune=args.tune, n_trials=args.trials)
        
        return
    
    # Case 3: No arguments (default behavior: preprocess + train baseline XGBoost)
    if not any([args.preprocess, args.train, args.skip_preprocessing, args.evaluate]):
        print("Running default pipeline: Preprocessing + Baseline XGBoost Training")
        preprocess_data()
        train_xgboost(tune=False)
        return
    
    # Case 4: Evaluation mode
    if args.evaluate:
        # Load preprocessed data
        X_train, y_train, X_dev, y_dev, X_test, y_test = load_preprocessed_data()
        
        # Load model
        model_name = args.evaluate
        model_path = Path(MODELS_DIR) / model_name
        
        # Initialize with an empty preprocessor; load_model will try to replace it with the saved one
        # Initialize with an empty preprocessor; load_model will try to replace it with the saved one
        if 'ebm' in model_name.lower():
            model = ExplainableBoosterModel(Preprocessor())
        else:
            model = XGBoostModel(Preprocessor())
        
        try:
            model.load_model(str(model_path))
        except FileNotFoundError:
            print(f"Error: Model {model_name} not found in {MODELS_DIR}")
            return
            
        # Verify preprocessor is fitted
        if not model.preprocessor.is_fitted:
            print("Error: Loaded model does not have a fitted preprocessor. Prediction impossible.")
            return

        # Perform detailed evaluation
        analysis_dir = Path("./outputs/analysis")
        if args.save_predictions:
            print("Predictions and plots will be saved (implied by evaluate_detailed).")
        
        if hasattr(model, 'evaluate_detailed'):
            model.evaluate_detailed(X_test, y_test, output_dir=analysis_dir, dataset_name="test")
        else:
            print(f"Detailed evaluation not available for {model.model_name}. Running basic evaluation.")
            metrics = model.evaluate(X_test, y_test, "test")
            print(f"Metrics: RMSE=${metrics['rmse']:,.2f}, R²={metrics['r2']:.4f}")
        return
    
    # Case 5: Invalid combination
    parser.print_help()


if __name__ == "__main__":
    main()
