"""
Honeywell Cyber Anomaly Detection System - Main Pipeline
Orchestrates the entire pipeline from data generation to risk scoring.
Run this script to execute all phases sequentially.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Set project root directory and change working directory
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

from generator.user_profiles import generate_all_profiles, save_profiles
from generator.event_generator import EventGenerator, save_events as save_normal_events
from generator.attack_generator import AttackInjector, save_final_events
from preprocessing.preprocess import DataPreprocessor, save_processed_data
from preprocessing.feature_engineering import FeatureEngineer, save_featured_data
from models.anomaly_detector import AnomalyDetector, save_predictions
from models.sequence_detector import SequenceDetector, save_lstm_predictions
from models.attack_classifier import AttackClassifier
from models.risk_engine import RiskEngine, save_risk_analysis


class Pipeline:
    """
    Main pipeline orchestrator for the Honeywell Cyber Anomaly Detection System.

    Executes all phases in order:
    Phase 1: Employee Profile Generation
    Phase 2: Normal Event Generation
    Phase 3: Attack Injection
    Phase 4: Data Preprocessing
    Phase 5: Feature Engineering
    Phase 6: Anomaly Detection (Isolation Forest)
    Phase 6b: Sequence-Aware Anomaly Detection (LSTM) — NEW
    Phase 7: Attack Classification (Random Forest)
    Phase 8: Risk Scoring (Isolation Forest + LSTM combined)
    """

    def __init__(self, num_employees: int = 300, events_per_employee: int = 100):
        """
        Initialize the pipeline.

        Args:
            num_employees: Number of employee profiles to generate
            events_per_employee: Number of normal events per employee
        """
        self.num_employees = num_employees
        self.events_per_employee = events_per_employee
        self.start_time = None

    def log(self, message: str) -> None:
        """Print a timestamped log message."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{timestamp}] {message}")

    def run_phase1(self) -> pd.DataFrame:
        """Phase 1: Generate employee profiles."""
        self.log("PHASE 1: Generating Employee Profiles")
        profiles_df = generate_all_profiles(self.num_employees)
        save_profiles(profiles_df, "data/raw/user_profiles.csv")
        return profiles_df

    def run_phase2(self, profiles_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 2: Generate normal behavioral events."""
        self.log("PHASE 2: Generating Normal Events")
        generator = EventGenerator(profiles_df)
        normal_df = generator.generate_all_events(self.events_per_employee)
        save_normal_events(normal_df, "data/raw/normal_events.csv")
        return normal_df

    def run_phase3(self, profiles_df: pd.DataFrame, normal_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 3: Inject cyber attacks."""
        self.log("PHASE 3: Injecting Cyber Attacks")
        injector = AttackInjector(profiles_df, normal_df)
        final_df = injector.inject_all_attacks()
        save_final_events(final_df, "data/raw/final_events.csv")
        return final_df

    def run_phase4(self, final_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 4: Preprocess data."""
        self.log("PHASE 4: Preprocessing Data")
        preprocessor = DataPreprocessor()
        processed_df = preprocessor.prepare_features(final_df, fit_encoders=True)
        save_processed_data(processed_df, "data/processed/processed_events.csv")
        return processed_df

    def run_phase5(self, processed_df: pd.DataFrame, profiles_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 5: Feature engineering."""
        self.log("PHASE 5: Engineering Features")
        engineer = FeatureEngineer(profiles_df)
        featured_df = engineer.engineer_all_features(processed_df)
        save_featured_data(featured_df, "data/processed/featured_events.csv")
        return featured_df

    def run_phase6(self, featured_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 6: Train Isolation Forest and detect anomalies."""
        self.log("PHASE 6: Training Anomaly Detector")
        normal_df = featured_df[featured_df["attack_type"] == "normal"].copy()
        print(f"   Training with {len(normal_df)} normal events")

        detector = AnomalyDetector(contamination=0.1)
        detector.train(normal_df)
        results_df = detector.predict(featured_df)
        detector.save_model("models/saved_models/isolation_forest.pkl")
        save_predictions(results_df, "data/processed/anomaly_predictions.csv")
        return results_df

    def run_phase6b(self, featured_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 6b: Train LSTM Sequence Detector and detect anomalies (NEW)."""
        self.log("PHASE 6b: Training LSTM Sequence Detector")
        normal_df = featured_df[featured_df["attack_type"] == "normal"].copy()
        print(f"   Training with {len(normal_df)} normal events")

        detector = SequenceDetector(
            sequence_length=10,
            latent_dim=16,
            epochs=30,
            batch_size=64,
        )
        detector.train(normal_df)
        results_df = detector.predict(featured_df)
        detector.save_model("models/saved_models")
        save_lstm_predictions(results_df, "data/processed/lstm_predictions.csv")
        return results_df

    def run_phase7(self, featured_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 7: Train attack classifier."""
        self.log("PHASE 7: Training Attack Classifier")
        classifier = AttackClassifier()
        _, _ = classifier.train(featured_df)
        classifier.save_model("models/saved_models/attack_classifier.pkl")

        # Add predictions to dataframe
        results_df = classifier.predict(featured_df)
        return results_df

    def run_phase8(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Phase 8: Calculate risk scores."""
        self.log("PHASE 8: Calculating Risk Scores")
        engine = RiskEngine()
        risk_df = engine.calculate_risk(results_df)
        save_risk_analysis(risk_df, "data/processed/risk_analysis.csv")
        return risk_df

    def run_all(self) -> pd.DataFrame:
        """
        Execute the complete pipeline.

        Returns:
            DataFrame with final risk-analyzed results
        """
        print("\n" + "=" * 70)
        print(" HONEYWELL CYBER ANOMALY DETECTION SYSTEM")
        print("   Complete Pipeline Execution")
        print("=" * 70)

        self.start_time = datetime.now()
        print(f"\n Started at: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f" Configuration: {self.num_employees} employees, "
              f"{self.events_per_employee} events/employee")

        # Execute all phases
        profiles_df = self.run_phase1()
        normal_df = self.run_phase2(profiles_df)
        final_df = self.run_phase3(profiles_df, normal_df)
        processed_df = self.run_phase4(final_df)
        featured_df = self.run_phase5(processed_df, profiles_df)

        # Phase 6 and 6b can be run on featured data
        anomaly_df = self.run_phase6(featured_df)

        # Phase 6b: LSTM Sequence-Aware Anomaly Detection
        lstm_df = self.run_phase6b(featured_df)

        # For phase 7, use the anomaly results + original features
        featured_with_anomaly = featured_df.copy()
        featured_with_anomaly["anomaly_prediction"] = anomaly_df["anomaly_prediction"]
        featured_with_anomaly["anomaly_score"] = anomaly_df["anomaly_score"]

        classified_df = self.run_phase7(featured_with_anomaly)

        # Combine all results for risk engine (Isolation Forest + LSTM + Classifier)
        combined_df = anomaly_df.copy()

        # Add LSTM columns
        lstm_columns = [
            "lstm_anomaly_score", "lstm_anomaly_probability",
            "lstm_confidence", "behavior_drift", "lstm_anomaly",
        ]
        for col in lstm_columns:
            if col in lstm_df.columns:
                combined_df[col] = lstm_df[col]

        combined_df["predicted_attack"] = classified_df["predicted_attack"]
        combined_df["attack_confidence"] = classified_df["attack_confidence"]

        risk_df = self.run_phase8(combined_df)

        # Calculate execution time
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        print(f"\n" + "=" * 70)
        print(f" PIPELINE COMPLETE")
        print(f"   Duration: {duration:.2f} seconds ({duration/60:.1f} minutes)")
        print(f"   Final dataset: {len(risk_df)} events")
        print(f"   Features: {len(risk_df.columns)} columns")
        print("=" * 70)

        return risk_df


def main():
    """Main entry point."""
    pipeline = Pipeline(num_employees=300, events_per_employee=100)
    results = pipeline.run_all()

    print("\n Pipeline execution complete! Ready for dashboard visualization.")
    print("   Run: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()

