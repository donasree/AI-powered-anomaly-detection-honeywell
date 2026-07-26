"""
Phase 6: Anomaly Detection Model (Isolation Forest)
Trains an Isolation Forest model on normal behavioral data to detect anomalies.
Uses unsupervised learning to identify events that deviate from normal patterns.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
from typing import Dict, List, Optional, Tuple
import os


class AnomalyDetector:
    """
    Unsupervised anomaly detection using Isolation Forest.
    
    The Isolation Forest algorithm isolates anomalies instead of profiling normal
    points. It works well on high-dimensional datasets and is efficient for
    security applications where anomalies are rare and diverse.
    
    Attributes:
        model: Trained IsolationForest model
        feature_columns: List of feature column names used for training
        contamination: Expected proportion of anomalies in the dataset
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 200,
        max_samples: int = 10000,
        random_state: int = 42,
    ):
        """
        Initialize the anomaly detector.
        
        Args:
            contamination: Expected proportion of outliers (default: 0.1)
            n_estimators: Number of isolation trees (default: 200)
            max_samples: Number of samples to draw for training (default: 10000)
            random_state: Random seed for reproducibility (default: 42)
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,  # Use all CPU cores
            verbose=0,
        )
        self.feature_columns: List[str] = []
        self.is_fitted: bool = False

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Identify feature columns for model training.
        Excludes non-feature columns like IDs, names, timestamps, and labels.
        
        Args:
            df: Input DataFrame
        
        Returns:
            List of feature column names
        """
        exclude_cols = {
            "event_id", "timestamp", "entity_id", "employee_name",
            "attack_type", "risk_label",
        }
        
        # Select numeric columns that are not excluded
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        # Remove encoded columns that leak information
        encoded_exclude = {
            "attack_type_encoded",
        }
        feature_cols = [c for c in feature_cols if c not in encoded_exclude]
        
        return feature_cols

    def train(self, normal_df: pd.DataFrame) -> "AnomalyDetector":
        """
        Train the Isolation Forest model using only normal events.
        
        Args:
            normal_df: DataFrame containing only normal (non-anomalous) events
        
        Returns:
            Self for method chaining
        """
        print("\n" + "=" * 60)
        print(" TRAINING ISOLATION FOREST MODEL")
        print("=" * 60)
        
        # Get feature columns
        self.feature_columns = self._get_feature_columns(normal_df)
        print(f"   Using {len(self.feature_columns)} features: {self.feature_columns}")
        
        # Prepare training data
        X_train = normal_df[self.feature_columns].copy()
        
        # Handle any infinite or NaN values
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_train = X_train.fillna(0)
        
        print(f"   Training samples: {len(X_train)}")
        print(f"   Model parameters: contamination={self.model.contamination}, "
              f"n_estimators={self.model.n_estimators}")
        
        # Train the model
        self.model.fit(X_train)
        self.is_fitted = True
        
        print(f" Isolation Forest training complete")
        print("=" * 60)
        
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict anomalies for all events.
        
        Args:
            df: DataFrame with events to classify
        
        Returns:
            DataFrame with anomaly predictions added
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        print("\n Making anomaly predictions...")
        
        # Prepare features
        X = df[self.feature_columns].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        # Predict: -1 = anomaly, 1 = normal
        raw_predictions = self.model.predict(X)
        
        # Convert to binary: 0 = normal, 1 = anomaly
        df["anomaly_score"] = self.model.score_samples(X)
        df["anomaly_prediction"] = (raw_predictions == -1).astype(int)
        
        # Calculate anomaly statistics
        num_anomalies = df["anomaly_prediction"].sum()
        total = len(df)
        print(f"    Predicted anomalies: {num_anomalies}/{total} "
              f"({num_anomalies/total*100:.2f}%)")
        print(f"    Anomaly score range: {df['anomaly_score'].min():.2f} to "
              f"{df['anomaly_score'].max():.2f}")
        
        return df

    def save_model(self, filepath: str = "models/saved_models/isolation_forest.pkl") -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(model_data, filepath)
        print(f" Model saved → {filepath}")

    def load_model(self, filepath: str = "models/saved_models/isolation_forest.pkl") -> "AnomalyDetector":
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to load the model from
        
        Returns:
            Self for method chaining
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data["model"]
        self.feature_columns = model_data["feature_columns"]
        self.is_fitted = model_data["is_fitted"]
        
        print(f" Model loaded from {filepath}")
        print(f"   Features: {len(self.feature_columns)}")
        print(f"   Trained: {self.is_fitted}")
        
        return self


def save_predictions(df: pd.DataFrame, filepath: str = "data/processed/anomaly_predictions.csv") -> None:
    """Save predictions to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f" Saved predictions → {filepath}")


if __name__ == "__main__":
    # Load featured data
    print(" Loading featured data...")
    df = pd.read_csv("data/processed/featured_events.csv")
    print(f"   Loaded {len(df)} events")
    
    # Split into normal and all events
    normal_df = df[df["attack_type"] == "normal"].copy()
    print(f"   Normal events: {len(normal_df)}")
    
    # Train detector on normal events only
    detector = AnomalyDetector(contamination=0.1)
    detector.train(normal_df)
    
    # Predict for all events
    results_df = detector.predict(df)
    
    # Save model and predictions
    detector.save_model("models/saved_models/isolation_forest.pkl")
    save_predictions(results_df, "data/processed/anomaly_predictions.csv")
    
    # Show detection performance
    print("\n Detection Performance:")
    if "attack_type" in results_df.columns:
        for attack_type in results_df["attack_type"].unique():
            subset = results_df[results_df["attack_type"] == attack_type]
            anomaly_rate = subset["anomaly_prediction"].mean() * 100
            print(f"   {attack_type:25s}: {anomaly_rate:.1f}% flagged as anomalous")

