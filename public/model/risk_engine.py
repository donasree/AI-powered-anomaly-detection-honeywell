"""
Phase 8: Risk Scoring Engine (FIXED)
Calculates composite risk scores (0-100) with proper thresholds.
Normal: 0-20, Low: 21-40, Medium: 41-60, High: 61-80, Critical: 81-100.
Normal events are capped at 20. Attack events get proportional severity scores.
Includes MITRE ATT&CK mapping, SOC response recommendations, and AI explanation generation.

LSTM Integration: The risk engine now accepts LSTM sequence anomaly scores as an
additional input. LSTM captures temporal behavioral patterns that Isolation Forest
(point-based) cannot detect. Both scores are combined for a comprehensive risk assessment.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import os

SENSITIVITY_MAP = {"low": 0.1, "medium": 0.3, "high": 0.7, "critical": 1.0}

ATTACK_TECHNIQUES = {
    "brute_force": "T1110 - Brute Force",
    "credential_stuffing": "T1110.004 - Credential Stuffing",
    "impossible_travel": "T1078 - Valid Accounts (Geographically Impossible)",
    "device_spoofing": "T1550.002 - Device Spoofing / Pass the Hash",
    "lateral_movement": "T1021 - Remote Services / Lateral Movement",
    "data_exfiltration": "T1048 - Exfiltration Over Alternative Protocol",
    "insider_threat": "T1537 - Transfer Data to Cloud Account",
}

SOC_RESPONSES = {
    "brute_force": "Block Source IP | Reset Compromised Password | Enable MFA | Review Failed Logs",
    "credential_stuffing": "Reset Password | Enable MFA | Block Source IP | Scan for Credential Theft",
    "impossible_travel": "Lock Account | Verify User Identity | Notify SOC Team | Review Recent Logins",
    "device_spoofing": "Revoke Device Token | Force Password Reset | Block Unknown Devices | Audit Sessions",
    "lateral_movement": "Isolate Endpoint | Kill Active Sessions | Scan for Malware | Reset Credentials",
    "data_exfiltration": "Block Upload Endpoint | Suspend Account | Notify Security Team | Preserve Evidence",
    "insider_threat": "Escalate to HR | Restrict Access | Monitor Activity | Preserve Audit Trail",
}

ATTACK_SEVERITY = {
    "normal": 0.0, "brute_force": 0.85, "credential_stuffing": 0.80,
    "impossible_travel": 0.90, "device_spoofing": 0.85, "lateral_movement": 0.90,
    "data_exfiltration": 0.95, "insider_threat": 0.95,
}


class RiskEngine:
    def __init__(self):
        # Weights include LSTM (sequence-aware) alongside Isolation Forest (point-based)
        # LSTM weight (0.15) captures temporal behavioral patterns
        # IF anomaly weight reduced to (0.10) to make room for LSTM contribution
        self.weights = {
            "anomaly": 0.10,      # Isolation Forest point-based anomaly score
            "lstm": 0.15,         # LSTM sequence-aware anomaly score (NEW)
            "behavior": 0.15,
            "failed": 0.20,
            "resource": 0.10,
            "location": 0.10,
            "device": 0.10,
            "classifier": 0.10,
        }
        self.thresholds = [("normal", 0, 20), ("low", 21, 40), ("medium", 41, 60),
                           ("high", 61, 80), ("critical", 81, 100)]

    def _level(self, score: float) -> str:
        for lv, lo, hi in self.thresholds:
            if lo <= round(score) <= hi: return lv
        return "critical"

    def _get_recommended_action(self, attack_type: str) -> str:
        return SOC_RESPONSES.get(attack_type, "Investigate and contain the threat")

    def _get_technique(self, attack_type: str) -> str:
        return ATTACK_TECHNIQUES.get(attack_type, "Unknown Technique")

    def calculate_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n" + "=" * 60)
        print("  RISK ENGINE - CALCULATING SCORES (FIXED)")
        print("=" * 60)
        scores, levels, reasons, techniques, responses = [], [], [], [], []

        for _, row in df.iterrows():
            attack = str(row.get("attack_type", "normal"))
            is_attack = attack != "normal"
            reasons_list = []

            # 1) Failed logins
            failed = int(row.get("failed_attempts", 0))
            if failed >= 20:  fs, reasons_list = 1.0, reasons_list + ["Credential Stuffing Pattern"]
            elif failed >= 10: fs = 0.8; reasons_list.append("Multiple Failed Logins")
            elif failed >= 5:  fs = 0.5; reasons_list.append("Repeated Failed Login Attempts")
            elif failed >= 2:  fs = 0.3; reasons_list.append("Failed Login Attempt")
            elif failed == 1:  fs = 0.1
            else: fs = 0.0

            # 2) Behavior
            bs = 0.0
            if row.get("working_hours_flag", 1) == 0: bs += 0.25; reasons_list.append("After-hours Login")
            if row.get("weekend_login", 0) == 1: bs += 0.20; reasons_list.append("Weekend Login")
            if row.get("long_session", 0) == 1: bs += 0.20; reasons_list.append("Long Session")
            beh = float(row.get("behavior_score", 0))
            bs += min(beh / 20.0, 0.35)

            # 3) Resource
            sens = str(row.get("resource_sensitivity", "low")).lower()
            rs = SENSITIVITY_MAP.get(sens, 0.1)
            priv = int(row.get("privilege_score", 1))
            if sens in ("high", "critical"):
                reasons_list.append(f"Sensitive Resource Access ({sens})")
            if priv >= 4:
                rs = max(rs, 0.8); reasons_list.append("Privilege Escalation")

            # 4) Location
            if row.get("foreign_login_flag", 0) == 1:
                ls = 1.0; reasons_list.append("Impossible Travel")
            else: ls = 0.0

            # 5) Device
            if row.get("unknown_device_flag", 0) == 1:
                ds = 1.0; reasons_list.append("Unknown Device")
            else: ds = 0.0

            # 6) Isolation Forest Anomaly (point-based)
            anom = row.get("anomaly_prediction", 0)
            if anom == 1:
                ascore = float(row.get("anomaly_score", -0.5))
                asc = min(abs(ascore) / 5.0, 1.0)
                reasons_list.append("Isolation Forest: Anomalous Behavior Pattern")
            else: asc = 0.0

            # 7) LSTM Anomaly (sequence-aware) — NEW
            lstm_prob = float(row.get("lstm_anomaly_probability", 0))
            lstm_conf = float(row.get("lstm_confidence", 0))
            lstm_drift = float(row.get("behavior_drift", 0))
            lstm_anom = int(row.get("lstm_anomaly", 0))

            # Combine LSTM probability and confidence into a single score
            if lstm_anom == 1 or lstm_prob > 0.5:
                ls_score = min(lstm_prob * (0.5 + 0.5 * lstm_conf), 1.0)
                reasons_list.append(f"LSTM: Sequence Anomaly (prob={lstm_prob:.2f}, conf={lstm_conf:.2f})")
                if lstm_drift > 0.3:
                    reasons_list.append(f"LSTM: Behavior Drift Detected ({lstm_drift:.2f})")
            else:
                ls_score = 0.0

            # 8) Classifier
            cls_score = ATTACK_SEVERITY.get(attack, 0.0)
            if is_attack and cls_score > 0:
                reasons_list.append(f"{attack.replace('_', ' ').title()} Attack Pattern")

            # Calculate raw weighted score (now includes LSTM)
            raw = (asc * self.weights["anomaly"] +
                   ls_score * self.weights["lstm"] +
                   min(bs, 1.0) * self.weights["behavior"] +
                   fs * self.weights["failed"] +
                   rs * self.weights["resource"] +
                   ls * self.weights["location"] +
                   ds * self.weights["device"] +
                   cls_score * self.weights["classifier"])
            risk_score = min(raw * 100, 100)

            # ENFORCE: Normal events never exceed 20, attacks never below 40
            if not is_attack:
                risk_score = min(risk_score, 20)
            else:
                risk_score = max(risk_score, 41)

            # ENFORCE: specific attack minimums
            attack_min = {"brute_force": 50, "credential_stuffing": 50, "impossible_travel": 65,
                          "device_spoofing": 55, "lateral_movement": 65, "data_exfiltration": 70,
                          "insider_threat": 70}
            if is_attack and attack in attack_min:
                risk_score = max(risk_score, attack_min[attack])

            risk_score = round(min(risk_score, 100), 1)
            risk_level = self._level(risk_score)
            technique = self._get_technique(attack)
            response = self._get_recommended_action(attack)

            scores.append(risk_score)
            levels.append(risk_level)
            reasons.append("; ".join(dict.fromkeys(reasons_list)) if reasons_list else "Normal Activity")
            techniques.append(technique)
            responses.append(response)

        df["risk_score"] = scores
        df["risk_level"] = levels
        df["risk_reasons"] = reasons
        df["mitre_technique"] = techniques
        df["recommended_action"] = responses

        total = len(df)
        print(f"\n Risk Score Distribution:")
        print(f"   Mean: {df['risk_score'].mean():.2f} | Max: {df['risk_score'].max():.2f}")
        print(f"\n Risk Level Distribution:")
        for level in ["normal", "low", "medium", "high", "critical"]:
            cnt = (df["risk_level"] == level).sum()
            print(f"   {level:10s}: {cnt:5d} ({cnt/total*100:.1f}%)")
        if "attack_type" in df.columns:
            print(f"\n Avg Risk by Attack Type:")
            for at, grp in df.groupby("attack_type"):
                print(f"   {at:25s}: {grp['risk_score'].mean():.1f}")
        print("=" * 60)
        return df

    def get_ai_explanation(self, row: pd.Series) -> Dict:
        """Generate AI explanation for a single event."""
        features = []
        if row.get("working_hours_flag", 1) == 0: features.append(("After-hours Login", 0.25))
        if row.get("weekend_login", 0) == 1: features.append(("Weekend Login", 0.20))
        if row.get("unknown_device_flag", 0) == 1: features.append(("Unknown Device", 0.30))
        if row.get("foreign_login_flag", 0) == 1: features.append(("Impossible Travel", 0.35))
        if row.get("long_session", 0) == 1: features.append(("Long Session", 0.15))
        if row.get("failed_attempts", 0) >= 5: features.append(("Multiple Failed Logins", 0.40))
        if row.get("high_risk_resource_flag", 0) == 1: features.append(("Sensitive Resource Access", 0.20))
        # LSTM-specific features
        lstm_prob = float(row.get("lstm_anomaly_probability", 0))
        lstm_conf = float(row.get("lstm_confidence", 0.5))
        lstm_drift = float(row.get("behavior_drift", 0))
        if lstm_prob > 0.5:
            features.append((f"LSTM Sequence Anomaly (prob={lstm_prob:.2f})", lstm_prob * 0.9))
        if lstm_drift > 0.3:
            features.append((f"Behavior Drift ({lstm_drift:.2f})", lstm_drift * 0.5))
        features.sort(key=lambda x: -x[1])
        attack = str(row.get("attack_type", "normal"))
        is_attack = attack != "normal"
        summary = "This activity significantly deviates from the employee's historical baseline." if is_attack else "This activity matches normal behavior patterns."
        return {
            "risk_score": row.get("risk_score", 0),
            "risk_level": row.get("risk_level", "normal"),
            "attack_type": attack.replace("_", " ").title(),
            "model_confidence": f"{row.get('attack_confidence', 0)*100:.1f}%" if is_attack else "N/A",
            "mitre_technique": row.get("mitre_technique", "N/A"),
            "recommended_action": row.get("recommended_action", "N/A"),
            "top_features": features[:5],
            "ai_summary": summary,
            "lstm_anomaly_probability": lstm_prob,
            "lstm_confidence": lstm_conf,
            "behavior_drift": lstm_drift,
        }

    def get_employee_baseline(self, emp_df: pd.DataFrame) -> Dict:
        """Calculate behavioral baseline for an employee."""
        emp = emp_df[emp_df["attack_type"] == "normal"].copy() if "attack_type" in emp_df.columns else emp_df.copy()
        if emp.empty: emp = emp_df
        emp["timestamp"] = pd.to_datetime(emp["timestamp"])
        hour_mode = emp["hour"].mode().iloc[0] if "hour" in emp.columns and not emp["hour"].mode().empty else 9
        return {
            "typical_login_hour": int(hour_mode),
            "typical_location": str(emp["office_city"].mode().iloc[0]) if "office_city" in emp.columns and not emp["office_city"].mode().empty else "Unknown",
            "trusted_devices": emp["device"].unique().tolist()[:5] if "device" in emp.columns else [],
            "normal_resources": emp["resource_accessed"].value_counts().head(10).index.tolist() if "resource_accessed" in emp.columns else [],
            "avg_session_duration": round(float(emp["session_duration"].mean()), 0) if "session_duration" in emp.columns else 0,
            "avg_daily_logins": round(len(emp) / max(emp["timestamp"].dt.date.nunique(), 1), 1) if "timestamp" in emp.columns else 0,
            "total_events": len(emp),
            "days_active": emp["timestamp"].dt.date.nunique() if "timestamp" in emp.columns else 0,
        }

    def generate_risk_summary(self, df: pd.DataFrame) -> Dict:
        return {
            "total_events": len(df),
            "critical": int((df["risk_score"] >= 81).sum()),
            "high": int(((df["risk_score"] >= 61) & (df["risk_score"] < 81)).sum()),
            "medium": int(((df["risk_score"] >= 41) & (df["risk_score"] < 61)).sum()),
            "low": int(((df["risk_score"] >= 21) & (df["risk_score"] < 41)).sum()),
            "normal": int((df["risk_score"] < 21).sum()),
            "avg_risk": round(df["risk_score"].mean(), 1),
        }


def save_risk_analysis(df: pd.DataFrame, filepath: str = "data/processed/risk_analysis.csv") -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f" Saved risk analysis → {filepath}")


if __name__ == "__main__":
    df = pd.read_csv("data/processed/anomaly_predictions.csv")
    engine = RiskEngine()
    risk_df = engine.calculate_risk(df)
    save_risk_analysis(risk_df, "data/processed/risk_analysis.csv")
    print(f"\nHigh Risk Events (score >= 61): {(risk_df['risk_score'] >= 61).sum()}")
