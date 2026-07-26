"""
Phase 4: Data Preprocessing Module
Handles timestamp parsing, feature extraction, categorical encoding, and data cleaning.
All encoders are saved for consistent transformation during inference.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
from typing import Dict, List, Tuple, Optional
import os
from datetime import datetime


class DataPreprocessor:
    """
    Preprocesses raw event data for machine learning models.
    
    Features:
    - Parses timestamps and extracts temporal features
    - Encodes categorical variables using LabelEncoder
    - Saves encoders for consistent inference
    - Handles missing values and data validation
    
    Attributes:
        encoders: Dictionary of fitted LabelEncoders for each categorical column
        processed_cols: List of columns expected after preprocessing
    """

    def __init__(self):
        """Initialize the preprocessor with empty encoder storage."""
        self.encoders: Dict[str, LabelEncoder] = {}
        self.processed_cols: List[str] = []
        self._categorical_cols: List[str] = [
            "entity_id",
            "employee_name",
            "department",
            "role",
            "privilege",
            "entity_type",
            "office_city",
            "country",
            "timezone",
            "source_ip",
            "device_fingerprint",
            "device",
            "auth_method",
            "resource_accessed",
            "resource_sensitivity",
            "command_sequence",
            "attack_type",
        ]

    def parse_timestamps(self, df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame:
        """
        Parse timestamp column and extract temporal features.
        
        Extracted features:
        - year, month, day, hour, weekday, dayofyear
        
        Args:
            df: DataFrame containing timestamp column
            col: Name of timestamp column (default: 'timestamp')
        
        Returns:
            DataFrame with additional temporal feature columns
        """
        print(" Parsing timestamps...")
        
        # Convert to datetime
        df["timestamp"] = pd.to_datetime(df[col])
        
        # Extract temporal features
        df["year"] = df["timestamp"].dt.year
        df["month"] = df["timestamp"].dt.month
        df["day"] = df["timestamp"].dt.day
        df["hour"] = df["timestamp"].dt.hour
        df["weekday"] = df["timestamp"].dt.weekday  # Monday=0, Sunday=6
        
        print(f"    Temporal features extracted: year, month, day, hour, weekday")
        print(f"    Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df

    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical columns using LabelEncoder.
        
        Args:
            df: DataFrame with categorical columns
            fit: If True, fit new encoders. If False, use existing encoders.
        
        Returns:
            DataFrame with encoded categorical columns
        """
        print(" Encoding categorical variables...")
        
        for col in self._categorical_cols:
            if col not in df.columns:
                print(f"    Column '{col}' not found, skipping...")
                continue
            
            if fit:
                # Fit new encoder
                encoder = LabelEncoder()
                df[f"{col}_encoded"] = encoder.fit_transform(df[col].astype(str))
                self.encoders[col] = encoder
                print(f"    Encoded '{col}' ({len(encoder.classes_)} unique values)")
            else:
                # Use existing encoder
                if col not in self.encoders:
                    raise ValueError(f"No fitted encoder found for column '{col}'")
                encoder = self.encoders[col]
                # Handle unseen categories
                df[f"{col}_encoded"] = df[col].astype(str).apply(
                    lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
                )

        return df

    def save_encoders(self, filepath: str = "models/saved_models/encoders.pkl") -> None:
        """
        Save all fitted encoders to disk.
        
        Args:
            filepath: Path to save the encoders pickle file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.encoders, filepath)
        print(f" Saved {len(self.encoders)} encoders → {filepath}")

    def load_encoders(self, filepath: str = "models/saved_models/encoders.pkl") -> None:
        """
        Load fitted encoders from disk.
        
        Args:
            filepath: Path to load the encoders from
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Encoder file not found: {filepath}")
        self.encoders = joblib.load(filepath)
        print(f" Loaded {len(self.encoders)} encoders from {filepath}")

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate the dataset.
        
        Handles:
        - Missing values
        - Duplicate events
        - Invalid timestamps
        - Data type conversions
        """
        print(" Cleaning data...")
        
        initial_count = len(df)
        
        # Remove duplicates based on event_id if present
        if "event_id" in df.columns:
            duplicates = df["event_id"].duplicated(keep="first").sum()
            if duplicates > 0:
                df = df.drop_duplicates(subset=["event_id"], keep="first")
                print(f"    Removed {duplicates} duplicate event IDs")
        
        # Handle missing values
        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
        if not missing_cols.empty:
            print(f"    Missing values found: {missing_cols.to_dict()}")
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if col in missing_cols.index:
                    df[col] = df[col].fillna(df[col].median())
            # Fill categorical columns with mode
            cat_cols = df.select_dtypes(include=["object"]).columns
            for col in cat_cols:
                if col in missing_cols.index:
                    df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "unknown")
            print(f"    Missing values handled")
        
        print(f"    Initial: {initial_count} rows → Final: {len(df)} rows")
        
        return df

    def prepare_features(self, df: pd.DataFrame, fit_encoders: bool = True) -> pd.DataFrame:
        """
        Complete preprocessing pipeline.
        
        Args:
            df: Raw event DataFrame
            fit_encoders: Whether to fit new encoders (True for training)
        
        Returns:
            Preprocessed DataFrame with encoded features
        """
        print("\n" + "=" * 60)
        print(" PREPROCESSING PIPELINE")
        print("=" * 60)
        
        # Step 1: Clean data
        df = self.clean_data(df)
        
        # Step 2: Parse timestamps
        df = self.parse_timestamps(df)
        
        # Step 3: Encode categorical variables
        df = self.encode_categorical(df, fit=fit_encoders)
        
        # Step 4: Save encoders if fitting
        if fit_encoders:
            self.save_encoders()
        
        print("=" * 60)
        print(f" Preprocessing complete: {len(df)} rows, {len(df.columns)} columns")
        print("=" * 60)
        
        return df


def save_processed_data(df: pd.DataFrame, filepath: str = "data/processed/processed_events.csv") -> None:
    """Save preprocessed data to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f" Saved processed data → {filepath}")


if __name__ == "__main__":
    # Load raw data
    print(" Loading raw events...")
    df = pd.read_csv("data/raw/final_events.csv")
    print(f"   Loaded {len(df)} events")
    
    # Preprocess
    preprocessor = DataPreprocessor()
    processed_df = preprocessor.prepare_features(df, fit_encoders=True)
    
    # Save
    save_processed_data(processed_df, "data/processed/processed_events.csv")

