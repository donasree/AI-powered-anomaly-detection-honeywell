"""
Phase 5: Feature Engineering Module
Generates sophisticated behavioral features for anomaly detection.
Creates features that capture user behavior patterns, security risks, and contextual anomalies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import os


class FeatureEngineer:
    """
    Generates behavioral security features from preprocessed event data.
    
    Features Generated:
    - Working Hours Flag: Whether activity occurs during business hours
    - Weekend Login: Weekend activity indicator
    - Long Session: Sessions exceeding normal duration
    - Failed Login Score: Aggregated failed authentication attempts
    - Behavior Score: Composite measure of behavioral normalcy
    - Resource Sensitivity Score: Level of resource sensitivity accessed
    - Privilege Score: Employee privilege level
    - Foreign Login Flag: Login from unexpected geographic location
    - Unknown Device Flag: Access from unrecognized device
    - High Risk Resource Flag: Access to critical/sensitive resources
    """

    def __init__(self, profiles_df: Optional[pd.DataFrame] = None):
        """
        Initialize feature engineer with optional employee profiles.
        
        Args:
            profiles_df: DataFrame with employee profile data for context
        """
        self.profiles = profiles_df
        self.feature_columns: List[str] = []

    def create_working_hours_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag events occurring outside standard working hours (9 AM - 6 PM).
        Working hours: hour between 9 and 17 (inclusive)
        """
        print(" Creating Working Hours Flag...")
        df["working_hours_flag"] = ((df["hour"] >= 9) & (df["hour"] <= 17)).astype(int)
        non_working = (df["working_hours_flag"] == 0).sum()
        total = len(df)
        print(f"    {non_working}/{total} events outside working hours ({non_working/total*100:.1f}%)")
        return df

    def create_weekend_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag events occurring on weekends (Saturday=5, Sunday=6).
        """
        print(" Creating Weekend Login Flag...")
        df["weekend_login"] = (df["weekday"] >= 5).astype(int)
        weekend_count = df["weekend_login"].sum()
        print(f"    {weekend_count} weekend logins detected")
        return df

    def create_long_session_flag(self, df: pd.DataFrame, threshold_minutes: int = 60) -> pd.DataFrame:
        """
        Flag sessions longer than the specified threshold.
        
        Args:
            threshold_minutes: Session duration threshold in minutes (default: 60)
        """
        print(" Creating Long Session Flag...")
        threshold_seconds = threshold_minutes * 60
        df["long_session"] = (df["session_duration"] > threshold_seconds).astype(int)
        long_count = df["long_session"].sum()
        print(f"    {long_count} long sessions (> {threshold_minutes} min)")
        return df

    def create_failed_login_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate failed login score based on failed_attempts.
        Uses logarithmic scaling to handle the wide range of failed attempts.
        Score: 0 for no failures, increases logarithmically with failures.
        """
        print(" Creating Failed Login Score...")
        # Log scale: 0 failures → 0, 1-3 failures → 1, 4-10 → 2, 11+ → 3
        df["failed_login_score"] = pd.cut(
            df["failed_attempts"],
            bins=[-1, 0, 3, 10, float("inf")],
            labels=[0, 1, 2, 3],
        ).astype(int)
        
        score_dist = df["failed_login_score"].value_counts().sort_index()
        print(f"    Score distribution: {score_dist.to_dict()}")
        return df

    def create_behavior_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite behavior score based on multiple behavioral indicators.
        
        Components:
        - Failed login attempts (weight: 0.3)
        - Working hours violation (weight: 0.25)
        - Weekend activity (weight: 0.15)
        - Session duration anomaly (weight: 0.3)
        
        Returns score normalized to 0-10 scale.
        """
        print(" Creating Behavior Score...")
        
        # Normalize failed attempts (cap at 10)
        failed_norm = np.minimum(df["failed_attempts"] / 10.0, 1.0)
        
        # Inverse of working hours flag (1 if outside hours)
        hours_anomaly = 1 - df["working_hours_flag"]
        
        # Session duration anomaly (z-score approximation)
        session_mean = df["session_duration"].mean()
        session_std = df["session_duration"].std()
        session_anomaly = np.minimum(
            np.abs((df["session_duration"] - session_mean) / (session_std + 1)) / 3.0, 1.0
        )
        
        # Composite score
        df["behavior_score"] = (
            failed_norm * 0.30 +
            hours_anomaly * 0.25 +
            df["weekend_login"] * 0.15 +
            session_anomaly * 0.30
        ) * 10  # Scale to 0-10
        
        print(f"    Mean behavior score: {df['behavior_score'].mean():.2f}")
        print(f"    Score range: {df['behavior_score'].min():.2f} - {df['behavior_score'].max():.2f}")
        
        return df

    def create_resource_sensitivity_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map resource sensitivity to numeric score.
        
        Mapping:
        - low → 1
        - medium → 2
        - high → 3
        - critical → 4
        """
        print(" Creating Resource Sensitivity Score...")
        sensitivity_map = {"low": 1, "medium": 2, "high": 3, "critical": 4}
        df["resource_sensitivity_score"] = df["resource_sensitivity"].map(sensitivity_map).fillna(1)
        
        score_dist = df["resource_sensitivity_score"].value_counts().sort_index()
        print(f"    Score distribution: {score_dist.to_dict()}")
        return df

    def create_privilege_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map employee privilege to numeric score.
        
        Mapping:
        - low → 1
        - medium → 2
        - high → 3
        - critical → 4
        """
        print(" Creating Privilege Score...")
        privilege_map = {"low": 1, "medium": 2, "high": 3, "critical": 4}
        df["privilege_score"] = df["privilege"].map(privilege_map).fillna(1)
        
        score_dist = df["privilege_score"].value_counts().sort_index()
        print(f"    Score distribution: {score_dist.to_dict()}")
        return df

    def create_foreign_login_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag logins from foreign/unexpected locations.
        Compares event location with employee's office location from profile.
        """
        print(" Creating Foreign Login Flag...")
        
        if self.profiles is not None:
            # Merge with profiles to get expected office city
            df = df.merge(
                self.profiles[["entity_id", "office_city"]],
                on="entity_id",
                how="left",
                suffixes=("", "_expected"),
            )
            # Flag if event city differs from office city
            df["foreign_login_flag"] = (
                df["office_city"] != df["office_city_expected"]
            ).astype(int)
            df = df.drop(columns=["office_city_expected"])
        else:
            # Without profiles, flag IPs outside the 10.0.x.x range
            df["foreign_login_flag"] = (
                ~df["source_ip"].str.startswith("10.0", na=False)
            ).astype(int)
        
        foreign_count = df["foreign_login_flag"].sum()
        print(f"    {foreign_count} foreign logins detected")
        
        return df

    def create_unknown_device_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag access from unknown or untrusted devices.
        Checks device fingerprint against pattern, and device name for unknown markers.
        """
        print(" Creating Unknown Device Flag...")
        
        # Flag devices with "UNKNOWN" in name or non-standard fingerprint pattern
        df["unknown_device_flag"] = (
            df["device"].str.contains("UNKNOWN", case=False, na=False) |
            ~df["device_fingerprint"].str.startswith("DEV-", na=False) |
            df["device_fingerprint"].str.contains("SPOOF", case=False, na=False)
        ).astype(int)
        
        unknown_count = df["unknown_device_flag"].sum()
        print(f"    {unknown_count} unknown devices detected")
        
        return df

    def create_high_risk_resource_flag(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag access to high-risk or critical resources.
        High risk = sensitivity level is 'high' or 'critical'.
        """
        print(" Creating High Risk Resource Flag...")
        df["high_risk_resource_flag"] = (
            df["resource_sensitivity"].isin(["high", "critical"])
        ).astype(int)
        
        high_risk_count = df["high_risk_resource_flag"].sum()
        print(f"    {high_risk_count} high-risk resource accesses")
        
        return df

    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute all feature engineering steps.
        
        Args:
            df: Preprocessed DataFrame
        
        Returns:
            DataFrame with all engineered features
        """
        print("\n" + "=" * 60)
        print(" FEATURE ENGINEERING PIPELINE")
        print("=" * 60)
        
        # Execute all feature creation methods
        df = self.create_working_hours_flag(df)
        df = self.create_weekend_flag(df)
        df = self.create_long_session_flag(df)
        df = self.create_failed_login_score(df)
        df = self.create_behavior_score(df)
        df = self.create_resource_sensitivity_score(df)
        df = self.create_privilege_score(df)
        df = self.create_foreign_login_flag(df)
        df = self.create_unknown_device_flag(df)
        df = self.create_high_risk_resource_flag(df)
        
        # Track feature columns
        self.feature_columns = [
            "working_hours_flag", "weekend_login", "long_session",
            "failed_login_score", "behavior_score", "resource_sensitivity_score",
            "privilege_score", "foreign_login_flag", "unknown_device_flag",
            "high_risk_resource_flag",
        ]
        
        print("=" * 60)
        print(f" Feature engineering complete: {len(self.feature_columns)} features created")
        print("=" * 60)
        
        return df


def save_featured_data(df: pd.DataFrame, filepath: str = "data/processed/featured_events.csv") -> None:
    """Save featured data to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f" Saved featured data → {filepath}")


if __name__ == "__main__":
    import os
    
    # Load processed data and profiles
    print(" Loading data...")
    processed_df = pd.read_csv("data/processed/processed_events.csv")
    profiles_df = pd.read_csv("data/raw/user_profiles.csv")
    print(f"   Loaded {len(processed_df)} events, {len(profiles_df)} profiles")
    
    # Engineer features
    engineer = FeatureEngineer(profiles_df)
    featured_df = engineer.engineer_all_features(processed_df)
    
    # Save
    save_featured_data(featured_df, "data/processed/featured_events.csv")

