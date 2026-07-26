# AI-powered-anomaly-detection-honeywell
<<<<<<< HEAD
# 🛡️ Honeywell Cyber Anomaly Detection System

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.9%2B-green)
![License](https://img.shields.io/badge/license-MIT-orange)

## 📋 Overview

An **AI-powered Behavioral Anomaly Detection System** designed for enterprise cybersecurity. The system generates realistic enterprise activity data, injects sophisticated cyber attack patterns, and uses machine learning to detect and classify anomalies in real-time.

Built for the **Honeywell Hackathon**, this system demonstrates how AI can be leveraged to identify insider threats, external attacks, and suspicious behavioral patterns across an enterprise network.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    DATA GENERATION LAYER                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐      │
│  │ User Profiles │─▶│    Event     │─▶│  Attack Generator    │      │
│  │  (300 emps)   │  │  Generator   │  │  (7 attack types)    │      │
│  └──────────────┘  └──────────────┘  └──────────────────────┘      │
├─────────────────────────────────────────────────────────────────────┤
│                    PREPROCESSING LAYER                              │
│  ┌────────────────────┐  ┌──────────────────────┐                  │
│  │  Data Preprocessor  │─▶│  Feature Engineering  │                │
│  │  (Timestamps, Encode)│  │  (10 behavioral feats)│               │
│  └────────────────────┘  └──────────────────────┘                  │
├─────────────────────────────────────────────────────────────────────┤
│                    MACHINE LEARNING LAYER                           │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐     │
│  │ Isolation Forest  │  │  LSTM Autoencoder│  │ Random Forest    │  │ Risk Engine  │     │
│  │ (Anomaly Detect)  │  │ (Seq Anomaly)    │  │ (Attack Classify)│  │ (Score 0-100)│     │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘  └──────────────┘     │
├─────────────────────────────────────────────────────────────────────┤
│                    VISUALIZATION LAYER                              │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │              Streamlit Interactive Dashboard                   │ │
│  │  [Overview] [Timeline] [Threat Map] [Alerts] [Analytics]       │ │
│  └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Git (optional)

### Installation

```bash
# 1. Navigate to project directory
cd Honeywell_Cyber_Anomaly

# 2. Create and activate virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

```bash
# Run the complete pipeline (Phases 1-8)
python main.py

# This will:
#   ✅ Generate 300 employee profiles
#   ✅ Create 30,000 normal behavioral events
#   ✅ Inject 73 cyber attack sequences (7 types)
#   ✅ Preprocess and engineer features
#   ✅ Train Isolation Forest anomaly detector
#   ✅ Train Random Forest attack classifier
#   ✅ Calculate risk scores for all events
```

### Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 🎯 Features

### Data Generation
- **300 Realistic Employee Profiles** with departments, roles, locations, and access patterns
- **30,000 Normal Events** respecting working hours, trusted devices, and office locations
- **7 Attack Types** with realistic patterns (see below)

### Attack Types
| Attack Type | Pattern | Detection Method |
|------------|---------|-----------------|
| 🔑 **Brute Force** | 20 failed + 1 success login | High failed login count |
| 🎭 **Credential Stuffing** | Failed logins across resources | Cross-resource failures |
| ✈️ **Impossible Travel** | Distant logins within minutes | Geographic inconsistency |
| 💻 **Device Spoofing** | Unknown device access | Device fingerprint mismatch |
| 🔄 **Lateral Movement** | Escalating privilege access | Sequential high-sensitivity access |
| 📤 **Data Exfiltration** | Long sessions, repeated downloads | Long duration + data patterns |
| 🕵️ **Insider Threat** | After-hours critical access | Off-hours + privilege misuse |

### ML Models
| Model | Type | Purpose |
|-------|------|---------|
| 🌲 **Isolation Forest** | Unsupervised | Point-level anomaly detection |
| 🧠 **LSTM Autoencoder** | Unsupervised (Deep Learning) | Sequence-aware anomaly detection |
| 🌳 **Random Forest** | Supervised | Classify attack types |
| ⚠️ **Risk Engine** | Rule-based | Score 0-100 risk assessment (IF + LSTM) |

### LSTM Sequence Detection
| Feature | Description |
|---------|-------------|
| 🔄 **Sequence Length** | Window of 10 previous events per employee |
| 📊 **Anomaly Probability** | Normalized reconstruction error [0, 1] |
| 📈 **Behavior Drift** | Continuous measure of behavioral deviation |
| ✅ **Confidence** | Model confidence in anomaly prediction |
| 🔗 **Combined Scoring** | LSTM score (0.25) + IF score (0.20) in risk engine |

### Dashboard Pages
| Page | Features |
|------|----------|
| 📊 **Overview** | KPI cards, attack distribution, risk timeline |
| 👤 **Employee Timeline** | Per-employee activity, resource access patterns |
| 🌍 **Threat Detection** | World map, attack heatmaps, command sequences |
| 🚨 **Live Alerts** | Real-time alerts, risk gauge, alert feed |
| 📈 **Analytics** | Correlation matrix, distributions, performance metrics |

---

## 📁 Project Structure

```
Honeywell_Cyber_Anomaly/
│
├── 📂 data/
│   ├── 📂 raw/                    # Generated raw data
│   │   ├── user_profiles.csv      # 300 employee profiles
│   │   ├── normal_events.csv      # 30K normal events
│   │   └── final_events.csv       # Combined with attacks
│   └── 📂 processed/              # Processed data
│       ├── processed_events.csv   # Preprocessed data
│       ├── featured_events.csv    # With engineered features
│       ├── anomaly_predictions.csv # With anomaly scores
│       └── risk_analysis.csv      # Final risk-scored data
│
├── 📂 generator/                  # Data generation modules
│   ├── user_profiles.py           # Phase 1: Employee profiles
│   ├── event_generator.py         # Phase 2: Normal events
│   └── attack_generator.py        # Phase 3: Attack injection
│
├── 📂 preprocessing/              # Data preprocessing
│   ├── preprocess.py              # Phase 4: Data cleaning & encoding
│   └── feature_engineering.py     # Phase 5: Feature creation
│
├── 📂 models/                     # ML models
│   ├── anomaly_detector.py        # Phase 6: Isolation Forest
│   ├── attack_classifier.py       # Phase 7: Random Forest
│   ├── sequence_detector.py        # Phase 6b: LSTM Autoencoder (NEW)
│   ├── risk_engine.py             # Phase 8: Risk scoring
│   └── 📂 saved_models/           # Trained model storage
│       ├── isolation_forest.pkl
│       ├── attack_classifier.pkl
│       ├── encoders.pkl
│       └── lstm_model/            # LSTM model weights
│
├── 📂 dashboard/                  # Streamlit dashboard
│   └── app.py                     # Phase 9: Interactive dashboard
│
├── 📂 reports/                    # Generated reports
├── 📂 presentation/               # Presentation slides
│
├── main.py                        # Pipeline orchestrator
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🔧 Configuration

### Adjustable Parameters

In `main.py`:
```python
pipeline = Pipeline(
    num_employees=300,        # Number of employees to generate
    events_per_employee=100,   # Events per employee
)
```

In `models/anomaly_detector.py`:
```python
detector = AnomalyDetector(
    contamination=0.1,        # Expected anomaly ratio
    n_estimators=200,         # Number of isolation trees
    max_samples=10000,        # Max samples for training
)
```

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Total Events | ~30,700 |
| Attack Ratio | ~5% |
| Detection Features | 10 engineered + temporal |
| Pipeline Runtime | ~2-5 minutes |
| Dashboard Load Time | < 2 seconds |

---

## 🎓 Educational Value

This system demonstrates:

1. **Synthetic Data Generation** - Creating realistic enterprise datasets
2. **Security Domain Knowledge** - Understanding attack patterns
3. **Unsupervised Learning** - Anomaly detection with Isolation Forest
4. **Supervised Learning** - Multi-class attack classification
5. **Feature Engineering** - Behavioral security indicators
6. **Risk Scoring** - Composite risk assessment
7. **Data Visualization** - Interactive security dashboards

---

## 🛡️ Security Considerations

- This system generates **synthetic data** for demonstration purposes
- No real employee data is used or exposed
- All IP addresses are in private ranges (10.0.x.x)
- Models should be retrained on real data before production use

---

## 📝 License

This project is created for the **Honeywell Hackathon** and is available for educational purposes.

---

## 👥 Contributors

- **Team** - AI-Powered Cybersecurity Solution

---

## 🙏 Acknowledgments

- Honeywell for the hackathon problem statement
- Scikit-learn for ML algorithms
- Streamlit for the dashboard framework
- Plotly for interactive visualizations

---
=======
# AI-powered-anomaly-detection-honeywell
>>>>>>> 536ff3eff8be2a8d0dd59bdfaeabfa5ac95cfc72
