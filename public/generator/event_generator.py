"""
Phase 2: Realistic Normal Activity Event Generator
Generates ~30,000 normal behavioral events (100 per employee) that respect
working hours, trusted devices, office locations, and department-specific resources.
Each event mimics real enterprise activity patterns.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Tuple
import uuid

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

#  Resource sensitivity levels 
RESOURCE_SENSITIVITY: Dict[str, str] = {
    # Low sensitivity resources
    "company_directory": "low",
    "leave_management": "low",
    "recruitment_portal": "low",
    "tech_docs": "low",
    "email_campaign_tool": "low",
    "crm_system": "low",
    # Medium sensitivity resources
    "code_repo": "medium",
    "ci_cd_pipeline": "medium",
    "code_review_tool": "medium",
    "employee_database": "medium",
    "payroll_system": "medium",
    "sales_dashboard": "medium",
    "client_portal": "medium",
    "contract_manager": "medium",
    "internal_libraries": "medium",
    "logs_dashboard": "medium",
    # High sensitivity resources
    "server_monitoring": "high",
    "network_config": "high",
    "firewall_logs": "high",
    "system_backups": "high",
    "cloud_console": "high",
    "dns_manager": "high",
    "contract_repository": "high",
    "compliance_dashboard": "high",
    "legal_docs": "high",
    "nda_templates": "high",
    "accounting_software": "high",
    "budget_tracker": "high",
    "invoice_system": "high",
    "tax_portal": "high",
    "financial_reports": "high",
    "audit_logs": "high",
    "payment_gateway": "high",
    "load_balancer_config": "high",
    # Critical resources
    "deployment_scripts": "critical",
    "case_management": "critical",
    "regulatory_filings": "critical",
    "performance_reviews": "critical",
}

#  Realistic command sequences by resource 
COMMAND_SEQUENCES: Dict[str, List[str]] = {
    "code_repo": ["git pull", "git checkout", "git status", "git add", "git commit", "git push"],
    "ci_cd_pipeline": ["pipeline status", "trigger build", "view logs", "deploy staging"],
    "logs_dashboard": ["login dashboard", "filter logs", "export report", "logout"],
    "server_monitoring": ["ssh server", "check uptime", "cpu usage", "memory status", "disk usage"],
    "network_config": ["ssh config", "show interfaces", "ping test", "trace route"],
    "firewall_logs": ["login firewall", "view rules", "check alerts", "export logs"],
    "crm_system": ["login crm", "view leads", "update contact", "add note"],
    "employee_database": ["search employee", "view profile", "update details", "save"],
    "payroll_system": ["login payroll", "process salary", "generate slip", "logout"],
    "accounting_software": ["login finance", "view entries", "reconcile", "generate report"],
}


class EventGenerator:
    """
    Generates realistic normal behavioral events for employees.
    Ensures events respect working hours, trusted devices, and office locations.
    """

    def __init__(self, profiles_df: pd.DataFrame):
        """
        Initialize the event generator with employee profiles.
        
        Args:
            profiles_df: DataFrame containing employee profiles from Phase 1
        """
        self.profiles = profiles_df
        self.event_id_counter = 0

    def parse_working_hours(self, login_start: str, login_end: str) -> Tuple[int, int]:
        """Convert login time strings to hour integers."""
        start_hour = int(login_start.split(":")[0])
        end_hour = int(login_end.split(":")[0])
        return start_hour, end_hour

    def generate_timestamp(
        self, start_hour: int, end_hour: int, base_date: Optional[datetime] = None
    ) -> datetime:
        """
        Generate a realistic timestamp within working hours.
        Uses a 90-day date range for realistic event history.
        """
        if base_date is None:
            # Random date within last 90 days
            days_ago = random.randint(0, 90)
            base_date = datetime.now() - timedelta(days=days_ago)

        # Generate random hour within working hours (with some flexibility)
        hour = random.randint(max(6, start_hour - 1), min(23, end_hour + 1))
        minute = random.randint(0, 59)
        second = random.randint(0, 59)

        return base_date.replace(hour=hour, minute=minute, second=second, microsecond=0)

    def select_resource(self, profile: Dict) -> str:
        """
        Select a resource appropriate for the employee's department.
        90% normal resources, 10% cross-department resources (realistic).
        """
        normal_resources = profile["normal_resources"].split(",")
        
        if random.random() < 0.1:  # 10% cross-department access
            all_resources = list(RESOURCE_SENSITIVITY.keys())
            return random.choice(all_resources)
        else:
            return random.choice(normal_resources)

    def generate_session_duration(self, resource: str) -> int:
        """
        Generate realistic session duration in seconds based on resource type.
        Different resources have different typical usage durations.
        """
        sensitivity = RESOURCE_SENSITIVITY.get(resource, "low")
        
        if sensitivity == "low":
            # Quick access: 1-10 minutes
            return random.randint(60, 600)
        elif sensitivity == "medium":
            # Moderate access: 5-30 minutes
            return random.randint(300, 1800)
        elif sensitivity == "high":
            # Extended access: 15-60 minutes
            return random.randint(900, 3600)
        else:  # critical
            # Long access: 30-120 minutes
            return random.randint(1800, 7200)

    def get_command_sequence(self, resource: str) -> str:
        """
        Get a realistic command sequence for the accessed resource.
        Returns a subset of commands to simulate real user behavior.
        """
        if resource in COMMAND_SEQUENCES:
            commands = COMMAND_SEQUENCES[resource]
            # Select 2-4 random commands from the sequence
            num_commands = random.randint(2, 4)
            selected = random.sample(commands, min(num_commands, len(commands)))
            return " > ".join(selected)
        else:
            return f"access {resource}"

    def generate_event(self, profile: Dict, base_date: Optional[datetime] = None) -> Dict:
        """
        Generate a single normal event for an employee.
        
        Args:
            profile: Employee profile dictionary
            base_date: Optional base date for timestamp generation
        
        Returns:
            Dictionary containing the event data
        """
        self.event_id_counter += 1
        
        # Parse working hours
        start_hour, end_hour = self.parse_working_hours(
            profile["login_start"], profile["login_end"]
        )
        
        # Generate timestamp
        timestamp = self.generate_timestamp(start_hour, end_hour, base_date)
        
        # Select resource
        resource = self.select_resource(profile)
        
        # Generate session duration
        session_duration = self.generate_session_duration(resource)
        
        # Get command sequence
        command_sequence = self.get_command_sequence(resource)
        
        # Normal behavior: mostly successful logins, few failed attempts
        failed_attempts = 0
        login_success = 1
        
        # Very rarely (2% chance), there might be 1 failed attempt (typo)
        if random.random() < 0.02:
            failed_attempts = 1
            login_success = 1  # Still login success after retry
        
        return {
            "event_id": f"EVT-{self.event_id_counter:06d}",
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
            "resource_accessed": resource,
            "resource_sensitivity": RESOURCE_SENSITIVITY.get(resource, "low"),
            "command_sequence": command_sequence,
            "session_duration": session_duration,
            "failed_attempts": failed_attempts,
            "login_success": login_success,
            "attack_type": "normal",
            "risk_label": 0,
        }

    def generate_all_events(self, events_per_employee: int = 100) -> pd.DataFrame:
        """
        Generate normal events for all employees.
        
        Args:
            events_per_employee: Number of events per employee (default: 100)
        
        Returns:
            DataFrame containing all normal events
        """
        all_events = []
        
        for _, profile in self.profiles.iterrows():
            profile_dict = profile.to_dict()
            
            # Generate events spread across different days
            for i in range(events_per_employee):
                # Use different base dates for variety
                days_ago = random.randint(0, 90)
                base_date = datetime.now() - timedelta(days=days_ago)
                event = self.generate_event(profile_dict, base_date)
                all_events.append(event)
        
        df = pd.DataFrame(all_events)
        return df


def save_events(df: pd.DataFrame, filepath: str = "data/raw/normal_events.csv") -> None:
    """Save events to CSV and print summary statistics."""
    df.to_csv(filepath, index=False)
    print(f" Generated {len(df)} normal events → {filepath}")
    print(f"   Unique employees: {df['entity_id'].nunique()}")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"   Resources accessed: {df['resource_accessed'].nunique()}")


if __name__ == "__main__":
    # Load profiles and generate events
    profiles = pd.read_csv("data/raw/user_profiles.csv")
    generator = EventGenerator(profiles)
    events_df = generator.generate_all_events(100)
    save_events(events_df, "data/raw/normal_events.csv")

