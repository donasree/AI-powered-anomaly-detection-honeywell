"""
Phase 7: Attack Type Classifier (Random Forest)
Multi-class classification model that identifies specific attack types.
Trained on both normal and attack events with ground truth labels.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from typing import Dict, List, Optional, Tuple
import os


class AttackClassifier:
    """
    Multi-class Random Forest classifier for cyber attack type identification.
    
    Classifies events into:
    - normal
    - brute_force
    - credential_stuffing
    - impossible_travel
    - device_spoofing
    - lateral_movement
    - data_exfiltration
    - insider_threat
    
    Attributes:
        model: Trained RandomForestClassifier
        label_encoder: LabelEncoder for attack type mapping
        feature_columns: List of features used for classification
        class_mapping: Dictionary mapping class indices to attack type names
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 20,
        min_samples_split: int = 5,
        random_state: int = 42,
    ):
        """
        Initialize the attack classifier.
        
        Args:
            n_estimators: Number of trees in the forest (default: 300)
            max_depth: Maximum tree depth (default: 20)
            min_samples_split: Minimum samples to split a node (default: 5)
            random_state: Random seed for reproducibility (default: 42)
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",  # Handle imbalanced classes
            verbose=0,
        )
        self.feature_columns: List[str] = []
        self.class_mapping: Dict[int, str] = {}
        self.is_fitted: bool = False
        self.accuracy: float = 0.0

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Identify feature columns for classification.
        
        Args:
            df: Input DataFrame
        
        Returns:
            List of feature column names
        """
        exclude_cols = {
            "event_id", "timestamp", "entity_id", "employee_name",
            "attack_type", "risk_label", "attack_type_encoded",
        }
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        return feature_cols

    def train(
        self, df: pd.DataFrame, test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Train the Random Forest classifier.
        
        Args:
            df: DataFrame with features and attack_type labels
            test_size: Proportion of data for testing (default: 0.2)
        
        Returns:
            Tuple of (X_test, y_test) for evaluation
        """
        print("\n" + "=" * 60)
        print(" TRAINING ATTACK CLASSIFIER (RANDOM FOREST)")
        print("=" * 60)
        
        # Get feature columns
        self.feature_columns = self._get_feature_columns(df)
        print(f"   Using {len(self.feature_columns)} features")
        
        # Prepare features and target
        X = df[self.feature_columns].copy()
        y = df["attack_type"].copy()
        
        # Handle infinite and NaN values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        # Create class mapping
        self.class_mapping = {
            i: label for i, label in enumerate(sorted(y.unique()))
        }
        print(f"   Classes: {self.class_mapping}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"   Training samples: {len(X_train)}")
        print(f"   Test samples: {len(X_test)}")
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n Model Performance:")
        print(f"   Accuracy: {self.accuracy:.4f} ({self.accuracy*100:.2f}%)")
        print(f"\n   Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)
        
        print("\n Top 10 Most Important Features:")
        for i, row in feature_importance.head(10).iterrows():
            print(f"   {row['feature']:30s}: {row['importance']:.4f}")
        
        print("=" * 60)
        
        return X_test, y_test

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict attack types for events.
        
        Args:
            df: DataFrame with features
        
        Returns:
            DataFrame with predictions and probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        print("\n Classifying attack types...")
        
        # Prepare features
        X = df[self.feature_columns].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        # Predict
        df["predicted_attack"] = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Add confidence score (max probability)
        df["attack_confidence"] = np.max(probabilities, axis=1)
        
        print(f"    Predictions complete")
        
        return df

    def save_model(self, filepath: str = "models/saved_models/attack_classifier.pkl") -> None:
        """
        Save the trained classifier to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "class_mapping": self.class_mapping,
            "is_fitted": self.is_fitted,
            "accuracy": self.accuracy,
        }
        joblib.dump(model_data, filepath)
        print(f" Model saved → {filepath}")

    def load_model(self, filepath: str = "models/saved_models/attack_classifier.pkl") -> "AttackClassifier":
        """
        Load a trained classifier from disk.
        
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
        self.class_mapping = model_data["class_mapping"]
        self.is_fitted = model_data["is_fitted"]
        self.accuracy = model_data.get("accuracy", 0.0)
        
        print(f" Model loaded from {filepath}")
        print(f"   Accuracy: {self.accuracy:.2%}")
        print(f"   Classes: {self.class_mapping}")
        
        return self


if __name__ == "__main__":
    # Load featured data
    print(" Loading featured data...")
    df = pd.read_csv("data/processed/featured_events.csv")
    print(f"   Loaded {len(df)} events")
    
    # Train classifier
    classifier = AttackClassifier()
    X_test, y_test = classifier.train(df)
    
    # Save model
    classifier.save_model("models/saved_models/attack_classifier.pkl")
    
    # Show class distribution
    print("\n Class Distribution:")
    print(df["attack_type"].value_counts())

