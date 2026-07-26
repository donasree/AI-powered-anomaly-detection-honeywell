"""
Phase 3: Realistic Cyber Attack Event Injector
Implements 7 distinct attack types with realistic patterns:
- Brute Force: 20 failed logins followed by 1 success
- Credential Stuffing: Multiple failed logins across different resources
- Impossible Travel: Login from distant locations within minutes
- Device Spoofing: Login from unknown/untrusted devices
- Lateral Movement: Privilege escalation across multiple resources
- Low and Slow Data Exfiltration: Long sessions with repeated downloads
- Insider Threat: After-hours access to critical resources

Each attack is injected into normal event data to create realistic blended datasets.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)


#  Attack patterns configuration 
# Realistic foreign locations for impossible travel attacks
FOREIGN_LOCATIONS: List[Dict] = [
    {"city": "Moscow", "country": "Russia", "latitude": 55.7558, "longitude": 37.6173,
     "timezone": "Europe/Moscow", "ip_prefix": "85.26"},
    {"city": "Beijing", "country": "China", "latitude": 39.9042, "longitude": 116.4074,
     "timezone": "Asia/Shanghai", "ip_prefix": "123.58"},
    {"city": "Tehran", "country": "Iran", "latitude": 35.7219, "longitude": 51.3347,
     "timezone": "Asia/Tehran", "ip_prefix": "5.134"},
    {"city": "Pyongyang", "country": "North Korea", "latitude": 39.0392, "longitude": 125.7625,
     "timezone": "Asia/Pyongyang", "ip_prefix": "175.45"},
    {"city": "New York", "country": "USA", "latitude": 40.7128, "longitude": -74.0060,
     "timezone": "America/New_York", "ip_prefix": "72.22"},
]

# High-sensitivity resources targeted by attacks
ATTACK_TARGETS: Dict[str, List[str]] = {
    "brute_force": ["cloud_console", "firewall_logs", "admin_panel", "vpn_gateway"],
    "credential_stuffing": ["employee_database", "payroll_system", "crm_system", "email_system"],
    "lateral_movement": ["server_monitoring", "network_config", "system_backups",
                         "cloud_console", "deployment_scripts", "firewall_logs",
                         "dns_manager", "audit_logs"],
    "data_exfiltration": ["financial_reports", "employee_database", "contract_repository",
                          "legal_docs", "tax_portal", "payment_gateway"],
    "insider_threat": ["firewall_logs", "audit_logs", "compliance_dashboard",
                       "regulatory_filings", "performance_reviews"],
}

# Untrusted device names for spoofing attacks
SPOOF_DEVICES: List[str] = [
    "UNKNOWN-MACBOOK-PRO", "UNKNOWN-WIN10-PC", "UNKNOWN-PHONE-XIAOMI",
    "UNKNOWN-LINUX-SERVER", "UNKNOWN-TABLET-SAMSUNG",
]


class AttackInjector:
    """
    Injects realistic cyber attack events into normal behavioral data.
    Each attack type has distinct, realistic patterns that mimic real-world threats.
    """

    def __init__(self, profiles_df: pd.DataFrame, normal_events_df: pd.DataFrame):
        """
        Initialize the attack injector.
        
        Args:
            profiles_df: DataFrame with employee profiles
            normal_events_df: DataFrame with normal behavioral events
        """
        self.profiles = profiles_df
        self.normal_events = normal_events_df
        self.event_id_counter = len(normal_events_df)
        self.attack_events: List[Dict] = []

    def _next_event_id(self) -> str:
        """Generate the next sequential event ID."""
        self.event_id_counter += 1
        return f"EVT-{self.event_id_counter:06d}"

    def _pick_random_employee(self) -> pd.Series:
        """Pick a random employee profile."""
        return self.profiles.sample(1).iloc[0]

    def _create_event_base(self, profile: pd.Series, timestamp: datetime) -> Dict:
        """Create a base event dictionary from an employee profile."""
        return {
            "event_id": self._next_event_id(),
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "entity_id": profile["entity_id"],
            "employee_name": profile["employee_name"],
            "department": profile["department"],
            "role": profile["role"],
            "privilege": profile["privilege"],
            "entity_type": profile["entity_type"],
            "office_city": profile["office_city"],
            "country": profile["country"],
            "latitude": profile["latitude"],
            "longitude": profile["longitude"],
            "source_ip": profile["office_ip"],
            "timezone": profile["timezone"],
            "device_fingerprint": profile["device_fingerprint"],
            "device": profile["trusted_device"],
            "auth_method": profile["auth_method"],
            "resource_accessed": "",
            "resource_sensitivity": "",
            "command_sequence": "",
            "session_duration": 0,
            "failed_attempts": 0,
            "login_success": 1,
            "attack_type": "normal",
            "risk_label": 0,
        }

    def inject_brute_force(self, num_attacks: int = 15) -> List[Dict]:
        """
        Inject brute force attack sequences.
        Pattern: 20 rapid failed logins followed by 1 successful login.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            target = random.choice(ATTACK_TARGETS["brute_force"])
            
            # Start time (outside working hours for realism)
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(1, 5))
            
            # 20 failed login attempts (rapid succession - every 2-5 seconds)
            for i in range(20):
                event = self._create_event_base(profile, base_time + timedelta(seconds=i * random.randint(2, 5)))
                event["resource_accessed"] = target
                event["resource_sensitivity"] = "high"
                event["command_sequence"] = "login attempt > authentication failed"
                event["session_duration"] = random.randint(1, 3)
                event["failed_attempts"] = 1
                event["login_success"] = 0
                event["attack_type"] = "brute_force"
                event["risk_label"] = 1
                attacks.append(event)
            
            # Final successful login
            event = self._create_event_base(
                profile, base_time + timedelta(seconds=20 * 4 + random.randint(1, 10))
            )
            event["resource_accessed"] = target
            event["resource_sensitivity"] = "high"
            event["command_sequence"] = "login attempt > authentication success > access granted"
            event["session_duration"] = random.randint(60, 300)
            event["failed_attempts"] = 20
            event["login_success"] = 1
            event["attack_type"] = "brute_force"
            event["risk_label"] = 1
            attacks.append(event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_credential_stuffing(self, num_attacks: int = 10) -> List[Dict]:
        """
        Inject credential stuffing attacks.
        Pattern: Failed logins across multiple different resources using same employee account.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            targets = random.sample(ATTACK_TARGETS["credential_stuffing"], 
                                   min(3, len(ATTACK_TARGETS["credential_stuffing"])))
            
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(1, 8))
            
            for idx, target in enumerate(targets):
                # 5-10 failed attempts per resource
                num_failures = random.randint(5, 10)
                for i in range(num_failures):
                    event = self._create_event_base(
                        profile, base_time + timedelta(minutes=idx * 3 + i * 1)
                    )
                    event["resource_accessed"] = target
                    event["resource_sensitivity"] = "medium"
                    event["command_sequence"] = "login attempt > invalid credentials"
                    event["session_duration"] = random.randint(1, 5)
                    event["failed_attempts"] = 1
                    event["login_success"] = 0
                    event["attack_type"] = "credential_stuffing"
                    event["risk_label"] = 1
                    attacks.append(event)
            
            # Brief success on last resource
            event = self._create_event_base(
                profile, base_time + timedelta(minutes=len(targets) * 3 + 1)
            )
            event["resource_accessed"] = targets[-1]
            event["resource_sensitivity"] = "medium"
            event["command_sequence"] = "login attempt > unexpected success > quick logout"
            event["session_duration"] = random.randint(10, 60)
            event["failed_attempts"] = 0
            event["login_success"] = 1
            event["attack_type"] = "credential_stuffing"
            event["risk_label"] = 1
            attacks.append(event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_impossible_travel(self, num_attacks: int = 10) -> List[Dict]:
        """
        Inject impossible travel attacks.
        Pattern: Login from office in India, then from foreign location within 10 minutes.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            foreign_loc = random.choice(FOREIGN_LOCATIONS)
            
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(1, 12))
            
            # Normal login from office
            office_event = self._create_event_base(profile, base_time)
            office_event["resource_accessed"] = "email_system"
            office_event["resource_sensitivity"] = "low"
            office_event["command_sequence"] = "login > check email > logout"
            office_event["session_duration"] = random.randint(120, 600)
            office_event["attack_type"] = "impossible_travel"
            office_event["risk_label"] = 1
            attacks.append(office_event)
            
            # Impossible login from foreign location (within 5-10 minutes)
            foreign_time = base_time + timedelta(minutes=random.randint(5, 10))
            foreign_event = self._create_event_base(profile, foreign_time)
            foreign_event["office_city"] = foreign_loc["city"]
            foreign_event["country"] = foreign_loc["country"]
            foreign_event["latitude"] = foreign_loc["latitude"]
            foreign_event["longitude"] = foreign_loc["longitude"]
            foreign_event["timezone"] = foreign_loc["timezone"]
            foreign_event["source_ip"] = f"{foreign_loc['ip_prefix']}.{random.randint(1, 254)}"
            foreign_event["resource_accessed"] = random.choice(
                ATTACK_TARGETS["brute_force"] + ATTACK_TARGETS["lateral_movement"]
            )
            foreign_event["resource_sensitivity"] = "high"
            foreign_event["command_sequence"] = "login from new location > access sensitive data"
            foreign_event["session_duration"] = random.randint(300, 1800)
            foreign_event["attack_type"] = "impossible_travel"
            foreign_event["risk_label"] = 1
            attacks.append(foreign_event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_device_spoofing(self, num_attacks: int = 12) -> List[Dict]:
        """
        Inject device spoofing attacks.
        Pattern: Legitimate credentials used from unknown/untrusted devices.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            spoof_device = random.choice(SPOOF_DEVICES)
            
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(1, 6))
            
            # Access from spoofed device
            event = self._create_event_base(profile, base_time)
            event["device_fingerprint"] = f"SPOOF-{random.randint(10**7, 10**8 - 1)}"
            event["device"] = spoof_device
            event["source_ip"] = f"{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 254)}"
            event["resource_accessed"] = random.choice(
                ATTACK_TARGETS["lateral_movement"] + ATTACK_TARGETS["data_exfiltration"]
            )
            event["resource_sensitivity"] = "critical"
            event["command_sequence"] = "access portal > bypass device check > retrieve data"
            event["session_duration"] = random.randint(600, 3600)
            event["auth_method"] = "password"  # Downgraded auth
            event["attack_type"] = "device_spoofing"
            event["risk_label"] = 1
            attacks.append(event)
            
            # Multiple rapid accesses from spoofed device
            for i in range(random.randint(2, 5)):
                follow_up = self._create_event_base(
                    profile, base_time + timedelta(minutes=(i + 1) * random.randint(5, 15))
                )
                follow_up["device_fingerprint"] = event["device_fingerprint"]
                follow_up["device"] = spoof_device
                follow_up["source_ip"] = event["source_ip"]
                follow_up["resource_accessed"] = random.choice(
                    ATTACK_TARGETS["data_exfiltration"]
                )
                follow_up["resource_sensitivity"] = "high"
                follow_up["command_sequence"] = "access > query > download > exit"
                follow_up["session_duration"] = random.randint(300, 1800)
                follow_up["auth_method"] = "password"
                follow_up["attack_type"] = "device_spoofing"
                follow_up["risk_label"] = 1
                attacks.append(follow_up)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_lateral_movement(self, num_attacks: int = 10) -> List[Dict]:
        """
        Inject lateral movement attacks.
        Pattern: Sequential access to escalating privilege resources.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(1, 8))
            
            # Progress from low to high sensitivity resources
            sensitivity_levels = ["low", "medium", "high", "critical"]
            for idx, sensitivity in enumerate(sensitivity_levels):
                # Find resources matching this sensitivity level
                matching_resources = [
                    r for r, s in RESOURCE_SENSITIVITY.items()
                    if s == sensitivity and r in ATTACK_TARGETS.get("lateral_movement", [])
                ]
                if not matching_resources:
                    matching_resources = [
                        r for r, s in RESOURCE_SENSITIVITY.items() if s == sensitivity
                    ]
                
                resource = random.choice(matching_resources) if matching_resources else "unknown"
                
                event = self._create_event_base(
                    profile, base_time + timedelta(minutes=idx * random.randint(15, 45))
                )
                event["resource_accessed"] = resource
                event["resource_sensitivity"] = sensitivity
                event["command_sequence"] = f"access {resource} > privilege escalation > data access"
                event["session_duration"] = random.randint(300, 1800)
                event["failed_attempts"] = random.randint(0, 2)  # Some failed escalation attempts
                event["attack_type"] = "lateral_movement"
                event["risk_label"] = 1
                attacks.append(event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_data_exfiltration(self, num_attacks: int = 8) -> List[Dict]:
        """
        Inject low and slow data exfiltration attacks.
        Pattern: Long session with repeated small downloads of sensitive data.
        """
        attacks = []
        for _ in range(num_attacks):
            profile = self._pick_random_employee()
            
            base_time = datetime.now() - timedelta(days=random.randint(1, 90),
                                                   hours=random.randint(2, 10))
            
            # Very long session (2-6 hours) with repeated data access
            session_start = base_time
            session_duration_minutes = random.randint(120, 360)
            num_accesses = random.randint(5, 15)
            
            for i in range(num_accesses):
                access_time = session_start + timedelta(
                    minutes=i * (session_duration_minutes // num_accesses) + random.randint(1, 5)
                )
                
                target = random.choice(ATTACK_TARGETS["data_exfiltration"])
                
                event = self._create_event_base(profile, access_time)
                event["resource_accessed"] = target
                event["resource_sensitivity"] = "critical"
                event["command_sequence"] = "access > query database > export > download small batch"
                event["session_duration"] = session_duration_minutes * 60  # Long cumulative session
                event["attack_type"] = "data_exfiltration"
                event["risk_label"] = 1
                attacks.append(event)
            
            # Large data upload at the end
            final_event = self._create_event_base(
                profile, session_start + timedelta(minutes=session_duration_minutes + 1)
            )
            final_event["resource_accessed"] = "cloud_storage"  # External endpoint
            final_event["resource_sensitivity"] = "critical"
            final_event["command_sequence"] = "compress data > encrypt > upload external > delete traces"
            final_event["session_duration"] = random.randint(1800, 3600)
            final_event["attack_type"] = "data_exfiltration"
            final_event["risk_label"] = 1
            attacks.append(final_event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_insider_threat(self, num_attacks: int = 8) -> List[Dict]:
        """
        Inject insider threat attacks.
        Pattern: Privileged employee accessing critical resources outside working hours.
        """
        attacks = []
        for _ in range(num_attacks):
            # Pick high-privilege employees
            high_priv_profiles = self.profiles[
                self.profiles["privilege"].isin(["high", "critical"])
            ]
            if high_priv_profiles.empty:
                high_priv_profiles = self.profiles
            profile = high_priv_profiles.sample(1).iloc[0]
            
            # After midnight access (1 AM - 4 AM)
            base_time = datetime.now() - timedelta(days=random.randint(1, 90))
            late_hour = random.randint(1, 4)
            access_time = base_time.replace(hour=late_hour, minute=random.randint(0, 59))
            
            # Access sensitive resources not in job role
            targets = random.sample(ATTACK_TARGETS["insider_threat"], 
                                   min(3, len(ATTACK_TARGETS["insider_threat"])))
            
            for idx, target in enumerate(targets):
                event = self._create_event_base(
                    profile, access_time + timedelta(minutes=idx * random.randint(10, 30))
                )
                event["resource_accessed"] = target
                event["resource_sensitivity"] = "critical"
                event["command_sequence"] = "bypass normal access > query sensitive data > export > clear logs"
                event["session_duration"] = random.randint(600, 3600)
                event["failed_attempts"] = random.randint(0, 3)
                event["attack_type"] = "insider_threat"
                event["risk_label"] = 1
                attacks.append(event)
        
        self.attack_events.extend(attacks)
        return attacks

    def inject_all_attacks(self) -> pd.DataFrame:
        """
        Inject all attack types into the normal events dataset.
        
        Returns:
            DataFrame with both normal and attack events combined
        """
        print("\n Injecting cyber attacks...")
        
        self.inject_brute_force(15)
        print(f"    Brute Force: {15} sequences")
        
        self.inject_credential_stuffing(10)
        print(f"    Credential Stuffing: {10} sequences")
        
        self.inject_impossible_travel(10)
        print(f"    Impossible Travel: {10} sequences")
        
        self.inject_device_spoofing(12)
        print(f"    Device Spoofing: {12} sequences")
        
        self.inject_lateral_movement(10)
        print(f"    Lateral Movement: {10} sequences")
        
        self.inject_data_exfiltration(8)
        print(f"    Data Exfiltration: {8} sequences")
        
        self.inject_insider_threat(8)
        print(f"    Insider Threat: {8} sequences")
        
        # Combine normal and attack events
        attack_df = pd.DataFrame(self.attack_events)
        combined_df = pd.concat([self.normal_events, attack_df], ignore_index=True)
        
        # Shuffle to mix events chronologically
        combined_df = combined_df.sort_values("timestamp").reset_index(drop=True)
        
        print(f"\n Combined dataset: {len(combined_df)} events")
        print(f"   Normal events: {len(self.normal_events)}")
        print(f"   Attack events: {len(attack_df)}")
        print(f"   Attack ratio: {len(attack_df) / len(combined_df) * 100:.2f}%")
        
        return combined_df


# Need resource sensitivity mapping for lateral movement
RESOURCE_SENSITIVITY: Dict[str, str] = {
    "company_directory": "low", "leave_management": "low", "recruitment_portal": "low",
    "tech_docs": "low", "email_campaign_tool": "low", "crm_system": "low",
    "code_repo": "medium", "ci_cd_pipeline": "medium", "code_review_tool": "medium",
    "employee_database": "medium", "payroll_system": "medium", "sales_dashboard": "medium",
    "client_portal": "medium", "contract_manager": "medium", "internal_libraries": "medium",
    "logs_dashboard": "medium",
    "server_monitoring": "high", "network_config": "high", "firewall_logs": "high",
    "system_backups": "high", "cloud_console": "high", "dns_manager": "high",
    "contract_repository": "high", "compliance_dashboard": "high", "legal_docs": "high",
    "nda_templates": "high", "accounting_software": "high", "budget_tracker": "high",
    "invoice_system": "high", "tax_portal": "high", "financial_reports": "high",
    "audit_logs": "high", "payment_gateway": "high", "load_balancer_config": "high",
    "deployment_scripts": "critical", "case_management": "critical",
    "regulatory_filings": "critical", "performance_reviews": "critical",
    "admin_panel": "critical", "vpn_gateway": "critical", "email_system": "medium",
    "cloud_storage": "critical",
}


def save_final_events(df: pd.DataFrame, filepath: str = "data/raw/final_events.csv") -> None:
    """Save the final combined dataset."""
    df.to_csv(filepath, index=False)
    print(f"\n Saved {len(df)} events → {filepath}")


if __name__ == "__main__":
    # Load profiles and normal events
    profiles = pd.read_csv("data/raw/user_profiles.csv")
    normal_events = pd.read_csv("data/raw/normal_events.csv")
    
    # Inject attacks
    injector = AttackInjector(profiles, normal_events)
    final_df = injector.inject_all_attacks()
    
    # Save
    save_final_events(final_df, "data/raw/final_events.csv")
    
    # Print attack distribution
    print("\n Attack Distribution:")
    print(final_df[final_df["attack_type"] != "normal"]["attack_type"].value_counts())

