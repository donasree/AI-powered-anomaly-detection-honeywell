"""
Phase 1: Realistic Enterprise Employee Profile Generator
Generates 300 realistic employee profiles with varying departments, roles, locations, and access patterns.
Uses real-world city data for India's major tech hubs to create believable geographic distribution.
"""

import pandas as pd
import numpy as np
import random
from datetime import time
from typing import Dict, List, Tuple

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)


#  Real-world office location data 
# Each location has realistic IP ranges, timezones, and coordinates
OFFICE_LOCATIONS: List[Dict] = [
    {
        "city": "Bengaluru",
        "country": "India",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "timezone": "Asia/Kolkata",
        "ip_range": "10.0.1",
        "employee_ratio": 0.30,  # 30% of employees
    },
    {
        "city": "Hyderabad",
        "country": "India",
        "latitude": 17.3850,
        "longitude": 78.4867,
        "timezone": "Asia/Kolkata",
        "ip_range": "10.0.2",
        "employee_ratio": 0.25,
    },
    {
        "city": "Chennai",
        "country": "India",
        "latitude": 13.0827,
        "longitude": 80.2707,
        "timezone": "Asia/Kolkata",
        "ip_range": "10.0.3",
        "employee_ratio": 0.15,
    },
    {
        "city": "Mumbai",
        "country": "India",
        "latitude": 19.0760,
        "longitude": 72.8777,
        "timezone": "Asia/Kolkata",
        "ip_range": "10.0.4",
        "employee_ratio": 0.15,
    },
    {
        "city": "Pune",
        "country": "India",
        "latitude": 18.5204,
        "longitude": 73.8567,
        "timezone": "Asia/Kolkata",
        "ip_range": "10.0.5",
        "employee_ratio": 0.15,
    },
]

#  Department definitions with roles, privileges, and resources 
DEPARTMENTS: Dict[str, Dict] = {
    "Engineering": {
        "roles": [
            ("Software Engineer", "medium"),
            ("Senior Software Engineer", "high"),
            ("DevOps Engineer", "high"),
            ("Engineering Manager", "high"),
        ],
        "normal_resources": [
            "code_repo", "ci_cd_pipeline", "logs_dashboard",
            "code_review_tool", "deployment_scripts",
            "internal_libraries", "tech_docs",
        ],
        "privilege": "medium",
    },
    "Infrastructure": {
        "roles": [
            ("System Administrator", "high"),
            ("Network Engineer", "high"),
            ("Security Analyst", "high"),
            ("Infrastructure Manager", "critical"),
        ],
        "normal_resources": [
            "server_monitoring", "network_config", "firewall_logs",
            "system_backups", "cloud_console", "dns_manager",
            "load_balancer_config",
        ],
        "privilege": "high",
    },
    "Human Resources": {
        "roles": [
            ("HR Executive", "low"),
            ("HR Manager", "medium"),
            ("Recruiter", "low"),
            ("Payroll Specialist", "medium"),
        ],
        "normal_resources": [
            "employee_database", "payroll_system", "recruitment_portal",
            "leave_management", "performance_reviews",
            "company_directory",
        ],
        "privilege": "low",
    },
    "Finance": {
        "roles": [
            ("Accountant", "medium"),
            ("Financial Analyst", "medium"),
            ("Finance Manager", "high"),
            ("CFO", "critical"),
        ],
        "normal_resources": [
            "accounting_software", "budget_tracker", "invoice_system",
            "tax_portal", "financial_reports", "audit_logs",
            "payment_gateway",
        ],
        "privilege": "medium",
    },
    "Sales": {
        "roles": [
            ("Sales Executive", "low"),
            ("Sales Manager", "medium"),
            ("Account Manager", "medium"),
            ("VP Sales", "high"),
        ],
        "normal_resources": [
            "crm_system", "lead_database", "sales_dashboard",
            "client_portal", "contract_manager",
            "email_campaign_tool",
        ],
        "privilege": "low",
    },
    "Legal": {
        "roles": [
            ("Legal Counsel", "high"),
            ("Compliance Officer", "high"),
            ("Legal Manager", "high"),
            ("General Counsel", "critical"),
        ],
        "normal_resources": [
            "contract_repository", "compliance_dashboard",
            "legal_docs", "case_management", "regulatory_filings",
            "nda_templates",
        ],
        "privilege": "high",
    },
}


#  Authentication methods based on role privilege 
AUTH_METHODS: Dict[str, List[str]] = {
    "low": ["password"],
    "medium": ["password", "password_mfa"],
    "high": ["password_mfa", "biometric_mfa"],
    "critical": ["biometric_mfa", "hardware_token_mfa"],
}

#  Working hour ranges by department 
WORKING_HOURS: Dict[str, Tuple[time, time]] = {
    "Engineering": (time(8, 0), time(20, 0)),
    "Infrastructure": (time(7, 0), time(22, 0)),  # shift-based
    "Human Resources": (time(9, 0), time(18, 0)),
    "Finance": (time(9, 0), time(18, 0)),
    "Sales": (time(8, 0), time(19, 0)),
    "Legal": (time(9, 0), time(18, 0)),
}

#  Name generation components 
FIRST_NAMES: List[str] = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sara", "Ananya", "Priya",
    "Neha", "Rahul", "Amit", "Sunita", "Rajesh", "Pooja", "Vikram", "Deepa",
    "Karan", "Rohan", "Ishita", "Manish", "Anjali", "Suresh", "Nandini",
    "Arun", "Meera", "Kiran", "Divya", "Ravi", "Shweta", "Gaurav",
]

LAST_NAMES: List[str] = [
    "Sharma", "Verma", "Patel", "Kumar", "Singh", "Reddy", "Nair", "Menon",
    "Gupta", "Joshi", "Rao", "Desai", "Iyer", "Pillai", "Das", "Bose",
    "Sen", "Choudhury", "Malhotra", "Saxena", "Agarwal", "Mishra",
]


def generate_ip(location: Dict, employee_index: int) -> str:
    """Generate a realistic office IP based on location and employee index."""
    return f"{location['ip_range']}.{employee_index % 255 + 1}"


def generate_device_fingerprint(entity_id: str) -> str:
    """Generate a consistent device fingerprint for an employee."""
    return f"DEV-{hash(entity_id) % 10**8:08d}"


def assign_department() -> Tuple[str, str, str, str]:
    """
    Assign a department and role with weighted probability.
    Engineering and Infrastructure have higher representation.
    """
    dept_names = list(DEPARTMENTS.keys())
    dept_weights = [0.30, 0.15, 0.10, 0.15, 0.20, 0.10]  # Engineering-heavy
    dept = random.choices(dept_names, weights=dept_weights, k=1)[0]
    role, privilege = random.choice(DEPARTMENTS[dept]["roles"])
    return dept, role, privilege


def select_auth_method(privilege: str) -> str:
    """Select appropriate authentication method based on privilege level."""
    return random.choice(AUTH_METHODS[privilege])


def generate_employee(employee_index: int) -> Dict:
    """
    Generate a single realistic employee profile.
    Ensures geographic distribution matches office location ratios.
    """
    # Assign location based on employee ratio
    location = random.choices(
        OFFICE_LOCATIONS,
        weights=[loc["employee_ratio"] for loc in OFFICE_LOCATIONS],
        k=1,
    )[0]

    # Generate employee ID
    entity_id = f"EMP-{employee_index + 1:04d}"

    # Generate name
    first_name = random.choice(FIRST_NAMES)
    last_name = random.choice(LAST_NAMES)
    employee_name = f"{first_name} {last_name}"

    # Assign department and role
    department, role, privilege = assign_department()

    # Generate device info
    trusted_device = f"LAPTOP-{random.choice(['DELL', 'HP', 'LENOVO', 'MAC'])}-{entity_id[-4:]}"
    device_fingerprint = generate_device_fingerprint(entity_id)

    # Authentication method
    auth_method = select_auth_method(privilege)

    # Working hours
    work_start, work_end = WORKING_HOURS[department]
    login_start = f"{work_start.hour:02d}:{work_start.minute:02d}"
    login_end = f"{work_end.hour:02d}:{work_end.minute:02d}"

    # Normal resources for department
    normal_resources = DEPARTMENTS[department]["normal_resources"]

    return {
        "entity_id": entity_id,
        "employee_name": employee_name,
        "department": department,
        "role": role,
        "entity_type": "employee",
        "office_city": location["city"],
        "country": location["country"],
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "timezone": location["timezone"],
        "office_ip": generate_ip(location, employee_index),
        "trusted_device": trusted_device,
        "device_fingerprint": device_fingerprint,
        "auth_method": auth_method,
        "login_start": login_start,
        "login_end": login_end,
        "privilege": privilege,
        "normal_resources": ",".join(normal_resources),
    }


def generate_all_profiles(num_employees: int = 300) -> pd.DataFrame:
    """
    Generate all employee profiles and return as a DataFrame.
    
    Args:
        num_employees: Number of employees to generate (default: 300)
    
    Returns:
        DataFrame with all employee profiles
    """
    profiles = [generate_employee(i) for i in range(num_employees)]
    df = pd.DataFrame(profiles)
    return df


def save_profiles(df: pd.DataFrame, filepath: str = "data/raw/user_profiles.csv") -> None:
    """
    Save employee profiles to CSV file.
    
    Args:
        df: DataFrame containing employee profiles
        filepath: Path to save the CSV file
    """
    df.to_csv(filepath, index=False)
    print(f" Generated {len(df)} employee profiles → {filepath}")
    print(f"   Departments: {df['department'].value_counts().to_dict()}")
    print(f"   Offices: {df['office_city'].value_counts().to_dict()}")


if __name__ == "__main__":
    # Generate and save profiles when run directly
    profiles_df = generate_all_profiles(300)
    save_profiles(profiles_df, "data/raw/user_profiles.csv")

