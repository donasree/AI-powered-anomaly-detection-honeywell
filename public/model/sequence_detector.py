"""
Phase 6b: Sequence-Aware Anomaly Detection with LSTM Autoencoder
Trains an LSTM-based autoencoder on employee event sequences ordered by timestamp.
Uses a sliding window of previous events to predict whether the next event deviates
from normal behavioral patterns, generating an anomaly probability.

This module satisfies the Honeywell requirement for sequence-aware behavioral analysis
by capturing temporal dependencies that traditional point-based models (e.g., Isolation
Forest) cannot detect. It models the normal flow of employee activity and flags
sequences that deviate from learned behavioral patterns.

Architecture:
    - LSTM Autoencoder with encoder-decoder structure
    - Sliding window: previous 10 events as input
    - Reconstruction error → anomaly score
    - Sigmoid activation on output → anomaly probability
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow warnings
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Input, LSTM, RepeatVector, TimeDistributed, Dense, Dropout
    )
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False

import joblib
from sklearn.preprocessing import StandardScaler


class SequenceDetector:
    """
    LSTM Autoencoder for sequence-aware behavioral anomaly detection.

    Captures temporal patterns in employee event sequences using a sliding window
    approach. The autoencoder learns to reconstruct normal behavioral sequences;
    sequences with high reconstruction error are flagged as anomalous.

    Attributes:
        sequence_length: Number of past events in the sliding window (default: 10)
        feature_columns: List of feature column names used for sequence modeling
        scaler: StandardScaler fitted on training data
        model: Trained LSTM autoencoder model
        threshold: Anomaly threshold based on training reconstruction errors
        is_fitted: Whether the model has been trained
    """

    def __init__(
        self,
        sequence_length: int = 10,
        latent_dim: int = 16,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 50,
        random_state: int = 42,
    ):
        """
        Initialize the LSTM sequence detector.

        Args:
            sequence_length: Number of past events in the sliding window (default: 10)
            latent_dim: Dimensionality of the latent space (default: 16)
            learning_rate: Adam optimizer learning rate (default: 1e-3)
            batch_size: Training batch size (default: 64)
            epochs: Maximum training epochs (default: 50)
            random_state: Random seed for reproducibility (default: 42)
        """
        if not _TF_AVAILABLE:
            raise ImportError(
                "TensorFlow is required for the LSTM Sequence Detector. "
                "Install it with: pip install tensorflow>=2.10.0"
            )

        self.sequence_length = sequence_length
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

        tf.random.set_seed(random_state)
        np.random.seed(random_state)

        self.feature_columns: List[str] = []
        self.scaler = StandardScaler()
        self.model: Optional[Model] = None
        self.threshold: float = 0.0
        self.is_fitted: bool = False
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []

    def _get_sequence_features(self, df: pd.DataFrame) -> List[str]:
        """
        Identify feature columns suitable for sequence-based modeling.
        Selects numeric behavioral features that capture event characteristics.

        Args:
            df: Input DataFrame with engineered features

        Returns:
            List of feature column names for sequence modeling
        """
        # Core behavioral features that capture event patterns
        sequence_features = [
            # Behavioral indicators
            "behavior_score",
            "failed_login_score",
            "privilege_score",
            "resource_sensitivity_score",
            # Flag-based features
            "working_hours_flag",
            "weekend_login",
            "long_session",
            "foreign_login_flag",
            "unknown_device_flag",
            "high_risk_resource_flag",
            # Temporal features
            "hour",
            "weekday",
            # Raw metrics
            "session_duration",
            "failed_attempts",
        ]

        # Only keep features that exist in the dataframe
        valid_features = [f for f in sequence_features if f in df.columns]

        # Add login_success if available
        if "login_success" in df.columns:
            valid_features.append("login_success")

        return valid_features

    def _build_autoencoder(self, n_features: int) -> Model:
        """
        Build the LSTM autoencoder model.

        Architecture:
            - Encoder: LSTM layers compressing the input sequence
            - Latent: Bottleneck representation of the sequence
            - Decoder: LSTM layers reconstructing the original sequence

        Args:
            n_features: Number of features per time step

        Returns:
            Compiled Keras Model
        """
        # Encoder
        input_layer = Input(shape=(self.sequence_length, n_features), name="sequence_input")

        # First LSTM layer with return sequences for deeper encoding
        encoded = LSTM(
            units=self.latent_dim * 2,
            activation="tanh",
            return_sequences=True,
            name="encoder_lstm_1",
        )(input_layer)
        encoded = Dropout(0.2, name="encoder_dropout_1")(encoded)

        # Second LSTM layer compressing to latent space
        encoded = LSTM(
            units=self.latent_dim,
            activation="tanh",
            return_sequences=False,
            name="encoder_lstm_2",
        )(encoded)
        encoded = Dropout(0.2, name="encoder_dropout_2")(encoded)

        # Latent space
        latent = Dense(self.latent_dim, activation="tanh", name="latent_space")(encoded)

        # Decoder
        decoded = RepeatVector(self.sequence_length, name="repeat_vector")(latent)

        decoded = LSTM(
            units=self.latent_dim,
            activation="tanh",
            return_sequences=True,
            name="decoder_lstm_1",
        )(decoded)
        decoded = Dropout(0.2, name="decoder_dropout_1")(decoded)

        decoded = LSTM(
            units=self.latent_dim * 2,
            activation="tanh",
            return_sequences=True,
            name="decoder_lstm_2",
        )(decoded)
        decoded = Dropout(0.2, name="decoder_dropout_2")(decoded)

        # Output layer: reconstruct original sequence
        output_layer = TimeDistributed(
            Dense(n_features, activation="linear"), name="output"
        )(decoded)

        # Build and compile model
        autoencoder = Model(inputs=input_layer, outputs=output_layer, name="LSTM_Autoencoder")
        autoencoder.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss="mse",
            metrics=["mae"],
        )

        return autoencoder

    def _create_sequences(
        self, df: pd.DataFrame, entity_col: str = "entity_id"
    ) -> np.ndarray:
        """
        Create sliding window sequences for each employee.

        For each employee, events are sorted by timestamp and overlapping
        sliding windows of `sequence_length` events are created.

        Args:
            df: DataFrame with features and entity_id column
            entity_col: Column name for entity/employee identifier

        Returns:
            NumPy array of shape (num_sequences, sequence_length, n_features)
        """
        print(f"   Creating sequences (window={self.sequence_length})...")

        df_sorted = df.sort_values(["entity_id", "timestamp"]).copy()
        features = self.feature_columns
        n_features = len(features)

        sequences = []
        entity_ids = []
        timestamps = []  # Timestamp of the LAST event in each sequence (the prediction point)

        for entity_id, group in df_sorted.groupby(entity_col):
            group_values = group[features].values

            if len(group_values) < self.sequence_length + 1:
                continue  # Skip entities with too few events

            for i in range(len(group_values) - self.sequence_length):
                seq = group_values[i : i + self.sequence_length]
                sequences.append(seq)
                entity_ids.append(entity_id)
                timestamps.append(group.iloc[i + self.sequence_length - 1]["timestamp"])

        return np.array(sequences)

    def _calculate_anomaly_probability(
        self, reconstruction_errors: np.ndarray
    ) -> np.ndarray:
        """
        Convert reconstruction errors to anomaly probabilities using min-max scaling.

        Args:
            reconstruction_errors: Per-sequence MSE reconstruction errors

        Returns:
            Array of anomaly probabilities in [0, 1]
        """
        # Clip to handle extreme values
        errors = np.clip(reconstruction_errors, 0, None)

        # If all errors are zero, return zeros
        if errors.max() == 0:
            return np.zeros_like(errors)

        # Min-max normalize to [0, 1]
        probabilities = (errors - errors.min()) / (errors.max() - errors.min())

        # Apply sigmoid-like scaling for better probability distribution
        probabilities = 1.0 / (1.0 + np.exp(-3.0 * (probabilities - 0.5)))

        return probabilities

    def _calculate_confidence(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Calculate confidence score based on how far the probability is from 0.5.

        Confidence = |probability - 0.5| * 2, so:
        - probability ~ 0.0 → confidence ~ 1.0 (confident normal)
        - probability ~ 0.5 → confidence ~ 0.0 (uncertain)
        - probability ~ 1.0 → confidence ~ 1.0 (confident anomaly)

        Args:
            probabilities: Anomaly probabilities in [0, 1]

        Returns:
            Array of confidence scores in [0, 1]
        """
        return np.abs(probabilities - 0.5) * 2.0

    def _calculate_behavior_drift(
        self, probabilities: np.ndarray, window: int = 5
    ) -> np.ndarray:
        """
        Calculate behavior drift as the rate of change in anomaly probabilities.
        Uses a rolling window to smooth and detect gradual behavioral shifts.

        Args:
            probabilities: Anomaly probabilities in [0, 1]
            window: Rolling window size for drift calculation (default: 5)

        Returns:
            Array of drift scores in [0, 1]
        """
        if len(probabilities) < window:
            return np.zeros_like(probabilities)

        # Calculate rolling mean
        rolling_mean = pd.Series(probabilities).rolling(window=window, min_periods=1).mean().values

        # Drift = absolute difference between current probability and rolling mean
        drift = np.abs(probabilities - rolling_mean)

        # Normalize to [0, 1]
        if drift.max() > 0:
            drift = drift / drift.max()

        return drift

    def prepare_sequences(
        self,
        df: pd.DataFrame,
        entity_col: str = "entity_id",
        fit_scaler: bool = True,
    ) -> np.ndarray:
        """
        Prepare sequence data from event dataframe.

        Args:
            df: DataFrame with behavioral features
            entity_col: Column name for entity identifier
            fit_scaler: If True, fit the scaler on this data

        Returns:
            NumPy array of shape (num_sequences, sequence_length, n_features)
        """
        # Identify feature columns if not already set
        if not self.feature_columns:
            self.feature_columns = self._get_sequence_features(df)
            print(f"   Using {len(self.feature_columns)} sequence features: {self.feature_columns}")

        # Scale features
        feature_data = df[self.feature_columns].copy()
        feature_data = feature_data.replace([np.inf, -np.inf], np.nan).fillna(0)

        if fit_scaler:
            scaled_data = self.scaler.fit_transform(feature_data)
        else:
            scaled_data = self.scaler.transform(feature_data)

        # Create a temporary dataframe with scaled values
        scaled_df = df.copy()
        scaled_df[self.feature_columns] = scaled_data

        # Create sequences
        sequences = self._create_sequences(scaled_df, entity_col)

        return sequences

    def train(
        self,
        df: pd.DataFrame,
        entity_col: str = "entity_id",
        validation_split: float = 0.15,
    ) -> "SequenceDetector":
        """
        Train the LSTM autoencoder on normal event sequences.

        Args:
            df: DataFrame containing ONLY normal events for training
            entity_col: Column name for entity identifier
            validation_split: Fraction of sequences for validation

        Returns:
            Self for method chaining
        """
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM training")

        print("\n" + "=" * 60)
        print(" TRAINING LSTM SEQUENCE DETECTOR")
        print("=" * 60)

        # Identify features
        self.feature_columns = self._get_sequence_features(df)
        n_features = len(self.feature_columns)
        print(f"   Using {n_features} sequence features: {self.feature_columns}")

        # Prepare sequences (this fits the scaler)
        sequences = self.prepare_sequences(df, entity_col, fit_scaler=True)
        print(f"   Created {len(sequences)} training sequences")

        if len(sequences) == 0:
            raise ValueError(
                f"No sequences could be created. Ensure each employee has at least "
                f"{self.sequence_length + 1} events."
            )

        # Build the autoencoder
        print(f"   Building LSTM Autoencoder (latent_dim={self.latent_dim})...")
        self.model = self._build_autoencoder(n_features)
        self.model.summary(print_fn=lambda x: print(f"   {x}"))

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=0,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=0,
            ),
        ]

        # Train
        print(f"\n   Training for up to {self.epochs} epochs...")
        history = self.model.fit(
            sequences,
            sequences,  # Autoencoder: input = output
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=0,
            shuffle=True,
        )

        self.train_loss_history = history.history["loss"]
        self.val_loss_history = history.history.get("val_loss", [])

        final_loss = history.history["loss"][-1]
        final_val_loss = (
            history.history["val_loss"][-1] if "val_loss" in history.history else 0
        )
        print(f"   Training complete! Final loss: {final_loss:.6f}, Val loss: {final_val_loss:.6f}")

        # Calculate anomaly threshold from training reconstruction errors
        train_errors = self._compute_reconstruction_errors(sequences)
        # Use 95th percentile as threshold
        self.threshold = np.percentile(train_errors, 95)
        print(f"   Anomaly threshold (95th percentile): {self.threshold:.6f}")

        self.is_fitted = True
        print("=" * 60)

        return self

    def _compute_reconstruction_errors(self, sequences: np.ndarray) -> np.ndarray:
        """
        Compute per-sequence reconstruction error (MSE).

        Args:
            sequences: Input sequences array

        Returns:
            Array of MSE reconstruction errors per sequence
        """
        reconstructions = self.model.predict(sequences, verbose=0, batch_size=self.batch_size)
        # MSE per sequence: mean across time steps and features
        errors = np.mean(np.square(sequences - reconstructions), axis=(1, 2))
        return errors

    def predict(self, df: pd.DataFrame, entity_col: str = "entity_id") -> pd.DataFrame:
        """
        Predict anomalies for all events using the trained LSTM model.

        For each event in the dataframe, creates a sliding window sequence
        ending at that event and computes the reconstruction error.

        Args:
            df: DataFrame with events to classify
            entity_col: Column name for entity identifier

        Returns:
            DataFrame with LSTM anomaly scores added:
            - lstm_anomaly_score: Raw reconstruction error
            - lstm_anomaly_probability: Normalized anomaly probability [0, 1]
            - lstm_confidence: Model confidence in prediction [0, 1]
            - behavior_drift: Rate of behavioral change [0, 1]
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM prediction")

        print("\n" + "=" * 60)
        print(" LSTM SEQUENCE ANOMALY DETECTION")
        print("=" * 60)

        # Initialize columns
        df = df.copy()
        df["lstm_anomaly_score"] = 0.0
        df["lstm_anomaly_probability"] = 0.0
        df["lstm_confidence"] = 0.0
        df["behavior_drift"] = 0.0
        df["lstm_anomaly"] = 0

        # Sort by entity and timestamp
        df_sorted = df.sort_values(["entity_id", "timestamp"]).copy()
        df_sorted["_original_index"] = df_sorted.index

        # Scale features
        feature_data = df_sorted[self.feature_columns].copy()
        feature_data = feature_data.replace([np.inf, -np.inf], np.nan).fillna(0)
        scaled_data = self.scaler.transform(feature_data)

        scaled_df = df_sorted.copy()
        scaled_df[self.feature_columns] = scaled_data

        # Process each employee separately
        all_scores = pd.Series(index=df.index, dtype=float)
        all_probs = pd.Series(index=df.index, dtype=float)
        all_confs = pd.Series(index=df.index, dtype=float)
        all_drifts = pd.Series(index=df.index, dtype=float)
        all_anomaly_flags = pd.Series(index=df.index, dtype=int)

        print(f"   Processing {df_sorted[entity_col].nunique()} employees...")

        employees_processed = 0
        total_sequences = 0

        for entity_id, group in scaled_df.groupby(entity_col):
            group = group.sort_values("timestamp")
            indices = group["_original_index"].values
            values = group[self.feature_columns].values

            if len(values) < self.sequence_length + 1:
                # Not enough events for a sequence; assign default values
                all_scores.loc[indices] = 0.0
                all_probs.loc[indices] = 0.0
                all_confs.loc[indices] = 0.5
                all_drifts.loc[indices] = 0.0
                all_anomaly_flags.loc[indices] = 0
                continue

            # Create sequences for this employee (ending at each event position)
            entity_sequences = []
            valid_indices = []
            for i in range(self.sequence_length - 1, len(values)):
                seq = values[i - self.sequence_length + 1 : i + 1]
                entity_sequences.append(seq)
                valid_indices.append(indices[i])

            if not entity_sequences:
                continue

            entity_sequences = np.array(entity_sequences)

            # Compute reconstruction errors
            errors = self._compute_reconstruction_errors(entity_sequences)

            # Calculate probabilities, confidence, drift
            probabilities = self._calculate_anomaly_probability(errors)
            confidences = self._calculate_confidence(probabilities)
            drifts = self._calculate_behavior_drift(probabilities)

            # Flag anomalies (probability > threshold equivalent)
            anomaly_flags = (errors > self.threshold).astype(int)

            # Store results
            for idx, err, prob, conf, drift, flag in zip(
                valid_indices, errors, probabilities, confidences, drifts, anomaly_flags
            ):
                all_scores.loc[idx] = err
                all_probs.loc[idx] = prob
                all_confs.loc[idx] = conf
                all_drifts.loc[idx] = drift
                all_anomaly_flags.loc[idx] = flag

            employees_processed += 1
            total_sequences += len(entity_sequences)

        # Assign results back to dataframe
        df["lstm_anomaly_score"] = all_scores.fillna(0).values
        df["lstm_anomaly_probability"] = all_probs.fillna(0).values
        df["lstm_confidence"] = all_confs.fillna(0.5).values
        df["behavior_drift"] = all_drifts.fillna(0).values
        df["lstm_anomaly"] = all_anomaly_flags.fillna(0).values

        # Drop temporary index column
        df = df.drop(columns=["_original_index"], errors="ignore")

        # Print summary statistics
        num_anomalies = df["lstm_anomaly"].sum()
        total = len(df)
        print(f"\n   Summary:")
        print(f"   Employees processed: {employees_processed}")
        print(f"   Sequences analyzed: {total_sequences}")
        print(f"   LSTM anomalies detected: {num_anomalies}/{total} ({num_anomalies/total*100:.2f}%)")
        print(f"   LSTM score range: {df['lstm_anomaly_score'].min():.6f} to {df['lstm_anomaly_score'].max():.6f}")
        print(f"   Mean LSTM probability: {df['lstm_anomaly_probability'].mean():.4f}")
        print(f"   Mean confidence: {df['lstm_confidence'].mean():.4f}")
        print(f"   Mean behavior drift: {df['behavior_drift'].mean():.4f}")

        print("=" * 60)

        return df

    def save_model(self, directory: str = "models/saved_models") -> None:
        """
        Save the trained LSTM model, scaler, and configuration to disk.

        Args:
            directory: Directory to save model artifacts
        """
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model")
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow is required for saving")

        os.makedirs(directory, exist_ok=True)

        # Save Keras model
        model_path = os.path.join(directory, "lstm_autoencoder.keras")
        self.model.save(model_path)
        print(f"   LSTM model saved → {model_path}")

        # Save scaler
        scaler_path = os.path.join(directory, "lstm_scaler.pkl")
        joblib.dump(self.scaler, scaler_path)
        print(f"   Scaler saved → {scaler_path}")

        # Save configuration
        config = {
            "feature_columns": self.feature_columns,
            "sequence_length": self.sequence_length,
            "latent_dim": self.latent_dim,
            "threshold": self.threshold,
            "is_fitted": self.is_fitted,
            "train_loss_history": self.train_loss_history,
            "val_loss_history": self.val_loss_history,
        }
        config_path = os.path.join(directory, "lstm_config.pkl")
        joblib.dump(config, config_path)
        print(f"   Config saved → {config_path}")

    def load_model(self, directory: str = "models/saved_models") -> "SequenceDetector":
        """
        Load a trained LSTM model, scaler, and configuration from disk.

        Args:
            directory: Directory containing model artifacts

        Returns:
            Self for method chaining
        """
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow is required for loading")

        model_path = os.path.join(directory, "lstm_autoencoder.keras")
        scaler_path = os.path.join(directory, "lstm_scaler.pkl")
        config_path = os.path.join(directory, "lstm_config.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"LSTM model not found: {model_path}")

        # Load config
        config = joblib.load(config_path)
        self.feature_columns = config["feature_columns"]
        self.sequence_length = config["sequence_length"]
        self.latent_dim = config["latent_dim"]
        self.threshold = config["threshold"]
        self.is_fitted = config["is_fitted"]
        self.train_loss_history = config.get("train_loss_history", [])
        self.val_loss_history = config.get("val_loss_history", [])

        # Load Keras model
        self.model = tf.keras.models.load_model(model_path)

        # Load scaler
        self.scaler = joblib.load(scaler_path)

        print(f"   LSTM model loaded from {directory}")
        print(f"   Features: {len(self.feature_columns)}")
        print(f"   Sequence length: {self.sequence_length}")
        print(f"   Threshold: {self.threshold:.6f}")

        return self


def save_lstm_predictions(
    df: pd.DataFrame,
    filepath: str = "data/processed/lstm_predictions.csv",
) -> None:
    """
    Save LSTM predictions to CSV.

    Args:
        df: DataFrame with LSTM prediction columns
        filepath: Path to save the CSV
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"   Saved LSTM predictions → {filepath}")


if __name__ == "__main__":
    import sys

    # Load featured data
    print("\n Loading featured data...")
    df = pd.read_csv("data/processed/featured_events.csv")
    print(f"   Loaded {len(df)} events")

    # Filter to normal events only for training
    normal_df = df[df["attack_type"] == "normal"].copy()
    print(f"   Normal events for training: {len(normal_df)}")

    # Train LSTM sequence detector
    detector = SequenceDetector(
        sequence_length=10,
        latent_dim=16,
        epochs=30,
        batch_size=64,
    )
    detector.train(normal_df)

    # Predict on all events
    results_df = detector.predict(df)

    # Save model and predictions
    detector.save_model("models/saved_models")
    save_lstm_predictions(results_df, "data/processed/lstm_predictions.csv")

    # Show detection performance
    print("\n LSTM Detection Performance:")
    if "attack_type" in results_df.columns:
        for attack_type in results_df["attack_type"].unique():
            subset = results_df[results_df["attack_type"] == attack_type]
            anomaly_rate = subset["lstm_anomaly"].mean() * 100
            mean_prob = subset["lstm_anomaly_probability"].mean()
            print(f"   {attack_type:25s}: LSTM anomaly={anomaly_rate:.1f}%, mean_prob={mean_prob:.4f}")

