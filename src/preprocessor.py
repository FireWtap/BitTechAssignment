import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Dict
import pickle
from pathlib import Path

class Preprocessor:
    """
    Preprocessor. It handles all the preprocessing steps for the dataset, including:
        - Feature engineering (date features, missing indicators)
        - Imputation (numerical and categorical)
        - Encoding (one-hot for low-cardinality, frequency for high-cardinality)
        - Outlier handling (IQR-based clipping)
        - Scaling (StandardScaler for numerical features)
    Some of the information used here come from the preliminary exploratory analysis notebook (look it up if needed), but the logic is now encapsulated in a reusable class that can be used in a pipeline.
    """
    
    def __init__(self):
        # we will need it to scale numerical features, and we want to store the fitted scaler to apply the same transformation to dev/test
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # we will store the names of the numerical features after fitting, to ensure we only scale those and to maintain alignment between train and test sets.
        self.numerical_features = []
        self.final_columns = []
        
        # we store the column names for different encoding strategies to ensure consistency between train and test
        self.low_cardinality_cols = []
        self.high_cardinality_cols = []
        
        self.frequency_maps = {}  
        self.median_values = {}
        
        # we also store the list of categorical columns that were imputed, to apply the same 'Unknown' filling in transform
        self.cat_fill_cols = []

        # For outlier handling, we will store the calculated bounds for each numerical feature during fit, so we can apply the same clipping to dev/test sets.
        self.outlier_bounds = {} 
        
        # features to drop (based on EDA and domain knowledge, we can adjust this list as needed)
        self.drop_features = [
            'Sales ID', 'Machine ID', 'Model ID', 'Usage Band', 'Model Series', 
            'Model Descriptor', 'Touchpad Type', 'Version', 'Turbo Charged',
            'Extra features', 'Machine Width', 'Clean Room', 'Engine Horsepower', 
            'Push Block', 'Scarifier', 'Tip Control', 'Couple System', 
            'Grouser Tracks', 'Hydraulics Flow', 'Tupper Type', 'Screen Size.1',
            'Stick Length', 'Thumb', 'Pattern Changer', 'Grouser Type', 
            'Backhoe Mounting', 'Blade Type', 'Travel Possibilities', 
            'Differential Type', 'Steering Controls'
        ]
        # same as above but those with moderate missing values, for which we will create missing indicators
        self.moderate_missing_features = [
            'Auctioneer ID', 'MachineHours CurrentMeter', 'Secondary Description', 
            'Machine Size', 'Hydraulics', 'Coupler', 'Control', 'Transmission', 
            'Control Type', 'Driver System', 'Ripper', 'Screen Size', 'Enclosure'
        ]
    
    def fit_transform(self, train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit the preprocessor on the training data and return the transformed features and target.
        """
        print("Fitting and transforming training data...")
        df = train_df.copy()
        
        y_train = df['Sales Price'].copy()
        df = df.drop('Sales Price', axis=1)
        
        df = self._drop_features(df)
        df = self._engineer_date_features(df)
        df = self._create_missing_indicators(df)
        df = self._fit_impute_missing(df)     
        df = self._fit_encode_categorical(df) 
        df = self._fit_handle_outliers(df)
        
        # Store column names BEFORE scaling to ensure alignment matches
        self.final_columns = df.columns.tolist()
        
        X_train = self._fit_transform_scaling(df)
        
        self.is_fitted = True
        print(f"✓ Training data preprocessed: {X_train.shape}")
        return X_train, y_train
    
    def transform(self, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform the dev/test data using the fitted preprocessor. 
        It is crucial that we apply the same transformations in the same order, and that we use the statistics (like medians for imputation, frequency maps for encoding, outlier bounds, and scaling parameters) calculated from the training data to prevent data leakage.
        """
        
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        print("Transforming test data...")
        df = test_df.copy()
        
        y_test = df['Sales Price'].copy() if 'Sales Price' in df.columns else None
        if 'Sales Price' in df.columns:
            df = df.drop('Sales Price', axis=1)
        
        df = self._drop_features(df)
        df = self._engineer_date_features(df)
        df = self._create_missing_indicators(df)
        df = self._transform_impute_missing(df) 
        df = self._transform_encode_categorical(df) 
        df = self._transform_handle_outliers(df) 
        
        df = self._align_columns(df)
        
        X_test = self._transform_scaling(df)
        print(f"✓ Test data preprocessed: {X_test.shape}")
        return X_test, y_test
    
    def _drop_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop features that we have identified as not useful based on EDA and domain knowledge.
        """
        existing_drops = [col for col in self.drop_features if col in df.columns]
        return df.drop(columns=existing_drops)
    
    def _engineer_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer date-related features from the 'Sales date' column.
        """
        df = df.copy()
        df['Sales date'] = pd.to_datetime(df['Sales date'], errors='coerce')
        
        if 'Sales date' in df.columns:
            df['Sale_Year'] = df['Sales date'].dt.year
            df['Sale_Month'] = df['Sales date'].dt.month
            df['Sale_Quarter'] = df['Sales date'].dt.quarter
            df['Sale_DayOfWeek'] = df['Sales date'].dt.dayofweek
            
            # Handle potential NaNs in Year Made before calculation
            df['Year Made'] = df['Year Made'].replace(1000, np.nan)
            df['Machine_Age'] = df['Sale_Year'] - df['Year Made']
            
            df = df.drop(['Sales date', 'Year Made'], axis=1)
        return df
    
    def _create_missing_indicators(self, df: pd.DataFrame) -> pd.DataFrame: 
        """
        This pre-processing technique is know as "missingness indicators". 
        For features with a moderate amount of missing values, we create a new binary feature that indicates whether the original value was missing or not. 
        This can help the model learn patterns related to missingness, which can be informative in some cases.
        """
        df = df.copy()
        for col in self.moderate_missing_features:
            if col in df.columns:
                # Optimized check for nan or empty string
                is_missing = df[col].isna() | (df[col].astype(str).str.strip() == '')
                df[f'{col}_missing'] = is_missing.astype(int)
        return df
    
    def _fit_impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the imputation strategy on the training data and apply it. 
        For numerical features, we will use median imputation, and for categorical features, we will fill missing values with 'Unknown'. We also store the median values for numerical features to apply the same imputation to dev/test sets without data leakage.
        This technique is often paired with the above missingness indicators.
        """
        df = df.copy()
        # Clean weird strings first
        df = df.replace(r'^\s*$', np.nan, regex=True)
        
        numerical_cols = ['MachineHours CurrentMeter', 'Auctioneer ID', 'Machine_Age']
        for col in numerical_cols:
            if col in df.columns:
                self.median_values[col] = df[col].median()
                df[col] = df[col].fillna(self.median_values[col])
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        # Store which cols were categorical during fit
        self.cat_fill_cols = categorical_cols 
        df[categorical_cols] = df[categorical_cols].fillna('Unknown')
        
        return df
    
    def _transform_impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.replace(r'^\s*$', np.nan, regex=True)
        
        for col, median_val in self.median_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(median_val)
        
        # Use the categorical columns identified during fit
        for col in self.cat_fill_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown')
        
        return df
    
    def _fit_encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # we decide strategy ONLY in fit and store the column names to avoid schema mismatch in transform
        for col in categorical_cols:
            n_unique = df[col].nunique()
            if n_unique < 10:
                self.low_cardinality_cols.append(col)
            else:
                self.high_cardinality_cols.append(col)
        
        # One-hot encode
        if self.low_cardinality_cols:
            df = pd.get_dummies(df, columns=self.low_cardinality_cols, drop_first=True, dtype=int)
        
        # Frequency encode
        for col in self.high_cardinality_cols:
            freq = df[col].value_counts()
            self.frequency_maps[col] = freq
            df[f'{col}_freq'] = df[col].map(freq)
            df = df.drop(col, axis=1)
            
        return df
    
    def _transform_encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # we use stored lists from fit, we do not re-evaluate cardinality on test data
        
        # handle One-Hot: 
        # since we are using get_dummies, we rely on _align_columns later to fix missing cols.
        if self.low_cardinality_cols:
             # Only try to encode columns that actually exist in test
            present_cols = [c for c in self.low_cardinality_cols if c in df.columns]
            df = pd.get_dummies(df, columns=present_cols, drop_first=True, dtype=int)
        
        # handle Frequency
        for col in self.high_cardinality_cols:
            if col in df.columns and col in self.frequency_maps:
                df[f'{col}_freq'] = df[col].map(self.frequency_maps[col]).fillna(0)
                df = df.drop(col, axis=1)
            elif col in df.columns:
                # Fallback if map missing (shouldn't happen if logic is correct)
                df = df.drop(col, axis=1)

        return df
    
    def _fit_handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate and Store bounds, then clip."""
        df = df.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            # needed otherwise some feature get turned into constants
            if IQR == 0:
                continue

            lower = Q1 - 3 * IQR
            upper = Q3 + 3 * IQR
            
            # we store the bounds so we can use them in transform
            self.outlier_bounds[col] = (lower, upper)
            
            df[col] = df[col].clip(lower=lower, upper=upper)
        return df

    def _transform_handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply stored bounds to clip."""
        df = df.copy()
        # we only apply clipping to columns we have bounds for (and skipped those with IQR=0)
        for col, (lower, upper) in self.outlier_bounds.items():
            if col in df.columns:
                 df[col] = df[col].clip(lower=lower, upper=upper)
        return df
    
    def _fit_transform_scaling(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # ensure we only scale columns that are actually numeric (excluding boolean flags if desired, 
        # but usually scaling everything is safer for linear models/NNs)
        self.numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        df[self.numerical_features] = self.scaler.fit_transform(df[self.numerical_features])
        return df
    
    def _transform_scaling(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # ensure we only try to scale columns that exist and were scaled in training
        valid_cols = [c for c in self.numerical_features if c in df.columns]
        
        if len(valid_cols) != len(self.numerical_features):
            print("Warning: Column mismatch during scaling. Check alignment.")
            
        df[valid_cols] = self.scaler.transform(df[valid_cols])
        return df
    
    def _align_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure test data has same columns as training data."""
        # 1. Add missing columns (fill with 0)
        # this handles cases where One-Hot encoding didn't create a column in Test
        missing_cols = set(self.final_columns) - set(df.columns)
        for col in missing_cols:
            df[col] = 0
            
        # 2. Remove extra columns
        # this handles cases where Test had a category not seen in Train
        extra_cols = set(df.columns) - set(self.final_columns)
        if extra_cols:
            df = df.drop(columns=list(extra_cols))
            
        # 3. Reorder to match exactly
        df = df[self.final_columns]
        
        return df


    # those two function are useful for saving and loading the preprocessor.
    # since the preprocessor contains the scaler and the frequency maps, we need to save it so that we can then reuse it for future data.
    def save(self, filepath: str):
        """
        Save the fitted preprocessor to disk.
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor.")
            
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"✓ Preprocessor saved to {filepath}")

    @staticmethod
    def load(filepath: str) -> 'Preprocessor':
        """
        Load a fitted preprocessor from disk.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Preprocessor not found at {filepath}")
            
        with open(filepath, 'rb') as f:
            preprocessor = pickle.load(f)
        
        print(f"✓ Preprocessor loaded from {filepath}")
        return preprocessor