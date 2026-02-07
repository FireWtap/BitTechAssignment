import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class DataLoader:
    """
    Handles data loading and train-validation-test splitting.
    """
    
    def __init__(self, filepath: str):
        """
        Initialize with path to CSV file.
        
        Args:
            filepath: Path to the CSV file
        """
        self.filepath = filepath
        self.data = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load CSV file into DataFrame.
        """
        print(f"Loading data from {self.filepath}...")
        self.data = pd.read_csv(self.filepath, low_memory=False, header=0, index_col=0) # the low_memory isn't really doing anything anymore but avoids a warning about mixed types.
        print(f"✓ Loaded {len(self.data)} rows and {len(self.data.columns)} columns")
        
        return self.data
    
    def split_data(self, 
                   test_size: float = 0.2,
                   val_size: Optional[float] = None,
                   random_state: int = 42) -> Tuple[pd.DataFrame, ...]:
        """
        Split data into train, validation (optional), and test sets.
        
        Two splitting strategies:
        1. Two-way split: train/test only (when val_size=None)
        2. Three-way split: train/val/test (when val_size is specified)
        
        Args:
            test_size: Proportion for test set (default 0.2 = 20%)
            val_size: Proportion for validation set (default None)
                     If None, returns (train, test)
                     If specified, returns (train, val, test)
            random_state: Random seed for reproducibility
            
        Returns:
            If val_size is None: (train_df, test_df)
            If val_size is set: (train_df, val_df, test_df)
            
        Examples:
            # Two-way split: 80% train, 20% test
            train_df, test_df = loader.split_data(test_size=0.2)
            
            # Three-way split: 60% train, 20% val, 20% test
            train_df, val_df, test_df = loader.split_data(test_size=0.2, val_size=0.2)
            
            # Three-way split: 70% train, 15% val, 15% test
            train_df, val_df, test_df = loader.split_data(test_size=0.15, val_size=0.15)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Validate split proportions
        if val_size is not None:
            if not (0 < test_size < 1 and 0 < val_size < 1):
                raise ValueError("test_size and val_size must be between 0 and 1")
            if test_size + val_size >= 1:
                raise ValueError("test_size + val_size must be less than 1")
        
        if val_size is None:
            # Two-way split: train/test only
            train_df, test_df = train_test_split(
                self.data,
                test_size=test_size,
                random_state=random_state
            )
            
            print(f"✓ Two-way split:")
            print(f"  Train: {len(train_df)} rows ({len(train_df)/len(self.data)*100:.1f}%)")
            print(f"  Test:  {len(test_df)} rows ({len(test_df)/len(self.data)*100:.1f}%)")
            
            return train_df, test_df
        
        else:
            # Three-way split: train/val/test
            # First split: separate test set
            train_val_df, test_df = train_test_split(
                self.data,
                test_size=test_size,
                random_state=random_state
            )
            
            # Second split: separate validation from remaining data
            # Adjust val_size to be relative to train_val_df
            val_size_adjusted = val_size / (1 - test_size)
            
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_size_adjusted,
                random_state=random_state
            )
            
            print(f"✓ Three-way split:")
            print(f"  Train: {len(train_df)} rows ({len(train_df)/len(self.data)*100:.1f}%)")
            print(f"  Val:   {len(val_df)} rows ({len(val_df)/len(self.data)*100:.1f}%)")
            print(f"  Test:  {len(test_df)} rows ({len(test_df)/len(self.data)*100:.1f}%)")
            
            return train_df, val_df, test_df
    
    def get_data_info(self) -> dict:
        """
        Get basic information about the loaded data.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        return {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'missing_count': self.data.isnull().sum().sum(),
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024**2
        }
