"""
Honeywell Enterprise SOC Dashboard — AI Behavioral Anomaly Detection
Premium SOC platform inspired by Microsoft Sentinel, Splunk ES, IBM QRadar,
CrowdStrike Falcon, Palo Alto Cortex XDR, and Darktrace.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time as _time
import random

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
_NOW = datetime.now().strftime("%H:%M:%S")

st.set_page_config(page_title="Honeywell SOC — Anomaly Detection", page_icon="🛡️", layout="wide")

# ─── COLOR CONSTANTS ──────────────────────────────────────────────────────────
C_BG = "#090C10"
C_CARD = "#121821"
C_BORDER = "rgba(255,255,255,0.06)"
C_NORMAL = "#00E676"
C_MEDIUM = "#FFD54F"
C_HIGH = "#FF9800"
C_CRITICAL = "#FF1744"
C_ACCENT = "#00C8FF"
C_TEXT = "#E0E4F0"
C_TEXT_MUTED = "#8B95B0"

# ─── ENTERPRISE SOC DARK THEME ────────────────────────────────────────────────
SOC_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    * {{ font-family: 'Inter', -apple-system, sans-serif; }}

    /* ── Background & Base ───────────────────────────────────────────── */
    .stApp {{
        background-color: {C_BG};
        color: {C_TEXT};
    }}
    .stApp::before {{
        content: '';
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background-image:
            linear-gradient(rgba(0, 200, 255, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 200, 255, 0.03) 1px, transparent 1px);
        background-size: 60px 60px;
        pointer-events: none;
        z-index: 0;
    }}
    .main > div {{ z-index: 1; position: relative; }}

    /* ── Typography ──────────────────────────────────────────────────── */
    h1 {{
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.03em !important;
        margin-bottom: 0.25rem !important;
        background: linear-gradient(135deg, #FFFFFF 0%, {C_ACCENT} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    h2 {{ font-size: 1.25rem !important; font-weight: 600 !important; color: #FFFFFF !important; letter-spacing: -0.02em !important; }}
    h3 {{ font-size: 1rem !important; font-weight: 600 !important; color: {C_ACCENT} !important; letter-spacing: -0.01em !important; }}
    .page-desc {{ color: {C_TEXT_MUTED}; font-size: 0.85rem; margin-bottom: 1.5rem; font-weight: 400; }}

    /* ── Glassmorphism Cards ─────────────────────────────────────────── */
    .glass-card {{
        background: linear-gradient(135deg, rgba(18, 24, 33, 0.9) 0%, rgba(18, 24, 33, 0.7) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid {C_BORDER};
        border-radius: 18px;
        padding: 1.25rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }}
    .glass-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 12px 48px rgba(0,0,0,0.5);
        border-color: rgba(0, 200, 255, 0.15);
    }}
    .glass-card .glow {{
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 50% 50%, rgba(0, 200, 255, 0.03) 0%, transparent 60%);
        pointer-events: none;
    }}

    .kpi-card {{
        background: linear-gradient(135deg, #121821 0%, #0F1520 100%);
        border: 1px solid {C_BORDER};
        border-radius: 18px;
        padding: 1.25rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        min-height: 120px;
    }}
    .kpi-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 8px 40px rgba(0,0,0,0.4);
        border-color: rgba(0, 200, 255, 0.12);
    }}
    .kpi-card .kpi-icon {{ font-size: 2rem; opacity: 0.9; }}
    .kpi-card .kpi-label {{ color: {C_TEXT_MUTED}; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 500; margin-top: 0.25rem; }}
    .kpi-card .kpi-value {{ font-size: 1.75rem; font-weight: 700; color: #FFFFFF; line-height: 1.2; word-break: break-word; overflow-wrap: break-word; }}
    .kpi-card .kpi-change {{ font-size: 0.75rem; font-weight: 600; padding: 0.15rem 0.5rem; border-radius: 6px; display: inline-flex; align-items: center; gap: 0.2rem; word-break: break-word; }}
    .kpi-change.up {{ color: {C_NORMAL}; background: rgba(0, 230, 118, 0.1); }}
    .kpi-change.down {{ color: {C_CRITICAL}; background: rgba(255, 23, 68, 0.1); }}
    .kpi-card.critical-glow {{
        border-color: rgba(255, 23, 68, 0.3);
        animation: pulseGlow 2s ease-in-out infinite;
    }}
    @keyframes pulseGlow {{
        0%, 100% {{ box-shadow: 0 4px 24px rgba(255, 23, 68, 0.1); }}
        50% {{ box-shadow: 0 4px 40px rgba(255, 23, 68, 0.25); }}
    }}

    /* ── Status Chips ────────────────────────────────────────────────── */
    .status-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }}
    .status-chip .dot {{
        width: 6px; height: 6px; border-radius: 50%;
        animation: pulseDot 1.5s ease-in-out infinite;
    }}
    .status-chip.green {{ background: rgba(0, 230, 118, 0.12); color: {C_NORMAL}; }}
    .status-chip.green .dot {{ background: {C_NORMAL}; }}
    .status-chip.cyan {{ background: rgba(0, 200, 255, 0.12); color: {C_ACCENT}; }}
    .status-chip.cyan .dot {{ background: {C_ACCENT}; }}
    .status-chip.orange {{ background: rgba(255, 152, 0, 0.12); color: {C_HIGH}; }}
    .status-chip.orange .dot {{ background: {C_HIGH}; }}
    .status-chip.red {{ background: rgba(255, 23, 68, 0.12); color: {C_CRITICAL}; }}
    .status-chip.red .dot {{ background: {C_CRITICAL}; }}
    @keyframes pulseDot {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.5; transform: scale(0.8); }}
    }}

    /* ── Risk / Attack Badges ────────────────────────────────────────── */
    .risk-badge {{
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 6px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }}
    .attack-badge {{
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 6px;
        font-size: 0.65rem;
        font-weight: 600;
    }}

    /* ── Top Nav Header ──────────────────────────────────────────────── */
    .soc-header {{
        background: linear-gradient(135deg, rgba(18, 24, 33, 0.95) 0%, rgba(9, 12, 16, 0.9) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid {C_BORDER};
        border-radius: 16px;
        padding: 0.75rem 1.25rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }}
    .soc-header-left {{ display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
    .soc-header-time {{ font-size: 1.1rem; font-weight: 600; color: #FFFFFF; letter-spacing: 0.02em; }}
    .soc-header-time .secs {{ color: {C_ACCENT}; font-weight: 300; font-size: 0.85rem; }}
    .soc-header-divider {{ width: 1px; height: 24px; background: {C_BORDER}; }}
    .soc-header-right {{ display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; }}
    .soc-threat-level {{
        display: flex; align-items: center; gap: 0.4rem;
        padding: 0.25rem 0.75rem; border-radius: 20px;
        font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
    }}
    .soc-notif {{
        position: relative;
        width: 36px; height: 36px;
        display: flex; align-items: center; justify-content: center;
        border-radius: 10px;
        background: rgba(255,255,255,0.04);
        border: 1px solid {C_BORDER};
        cursor: pointer;
        transition: all 0.2s;
        font-size: 1.1rem;
    }}
    .soc-notif:hover {{ background: rgba(0, 200, 255, 0.1); border-color: rgba(0,200,255,0.2); }}
    .soc-notif .badge {{
        position: absolute; top: -4px; right: -4px;
        width: 16px; height: 16px;
        background: {C_CRITICAL};
        border-radius: 50%;
        font-size: 0.55rem;
        color: #fff;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700;
        border: 2px solid {C_BG};
    }}
    .soc-profile {{
        width: 36px; height: 36px;
        border-radius: 10px;
        background: linear-gradient(135deg, {C_ACCENT}, #7C4DFF);
        display: flex; align-items: center; justify-content: center;
        font-size: 0.8rem; font-weight: 700; color: #fff;
        border: 2px solid rgba(255,255,255,0.1);
    }}

    /* ── Sidebar ─────────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(180deg, #0C0F16 0%, #090C10 100%) !important;
        border-right: 1px solid {C_BORDER};
    }}
    section[data-testid="stSidebar"] .stMarkdown h3 {{
        color: {C_TEXT_MUTED} !important;
        font-size: 0.65rem !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600 !important;
    }}
    .sidebar-logo {{
        display: flex; align-items: center; gap: 0.75rem;
        padding: 1rem 0.75rem 0.5rem;
        border-bottom: 1px solid {C_BORDER};
        margin-bottom: 0.5rem;
    }}
    .sidebar-logo .shield {{
        width: 42px; height: 42px;
        background: linear-gradient(135deg, {C_ACCENT}, #7C4DFF);
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.3rem;
        box-shadow: 0 4px 16px rgba(0, 200, 255, 0.2);
    }}
    .sidebar-logo .brand {{ font-size: 1rem; font-weight: 700; color: #FFFFFF; line-height: 1.2; }}
    .sidebar-logo .sub {{ font-size: 0.6rem; color: {C_TEXT_MUTED}; letter-spacing: 0.08em; text-transform: uppercase; }}
    .sidebar-logo .accent-line {{
        width: 24px; height: 2px;
        background: linear-gradient(90deg, {C_ACCENT}, transparent);
        margin-top: 2px;
        border-radius: 2px;
    }}

    /* Nav items styling */
    .stRadio > div {{
        gap: 2px !important;
    }}
    .stRadio label {{
        display: flex !important;
        align-items: center !important;
        gap: 0.65rem !important;
        padding: 0.55rem 0.75rem !important;
        border-radius: 10px !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        transition: all 0.2s ease !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: {C_TEXT_MUTED} !important;
    }}
    .stRadio label:hover {{
        background: rgba(0, 200, 255, 0.05) !important;
        border-color: rgba(0, 200, 255, 0.1) !important;
        color: #FFFFFF !important;
        transform: translateX(2px);
    }}
    .stRadio label[data-baseweb="radio"]:has(input:checked) {{
        background: linear-gradient(135deg, rgba(0, 200, 255, 0.1) 0%, rgba(124, 77, 255, 0.05) 100%) !important;
        border-color: rgba(0, 200, 255, 0.2) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: inset 3px 0 0 {C_ACCENT};
    }}
    .stRadio input {{
        display: none !important;
    }}

    /* Sidebar bottom pinned section */
    .sidebar-bottom {{
        position: absolute;
        bottom: 0;
        left: 0; right: 0;
        padding: 1rem;
        border-top: 1px solid {C_BORDER};
        background: linear-gradient(180deg, transparent, rgba(9,12,16,0.95));
    }}

    /* ── Metric Container Override ────────────────────────────────────── */
    div[data-testid="metric-container"] {{
        background: linear-gradient(135deg, #121821 0%, #0F1520 100%) !important;
        border: 1px solid {C_BORDER} !important;
        border-radius: 16px !important;
        padding: 1rem 1.25rem !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3) !important;
        transition: all 0.3s ease !important;
    }}
    div[data-testid="metric-container"]:hover {{
        border-color: rgba(0, 200, 255, 0.15) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4) !important;
    }}
    div[data-testid="metric-container"] label {{
        font-size: 0.7rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: {C_TEXT_MUTED} !important;
        font-weight: 500 !important;
    }}
    div[data-testid="metric-container"] div[data-testid="metric-value"] {{
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
    }}

    /* ── DataFrames / Tables ──────────────────────────────────────────── */
    .stDataFrame {{ background: transparent !important; border: none !important; }}
    .stDataFrame table {{
        border-collapse: separate !important;
        border-spacing: 0 4px !important;
    }}
    .stDataFrame thead tr th {{
        background: linear-gradient(135deg, #121821, #0F1520) !important;
        color: {C_TEXT_MUTED} !important;
        font-size: 0.7rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        border: none !important;
        padding: 0.6rem 0.75rem !important;
        position: sticky !important;
        top: 0 !important;
        z-index: 10 !important;
    }}
    .stDataFrame tbody tr td {{
        background: rgba(18, 24, 33, 0.6) !important;
        color: {C_TEXT} !important;
        font-size: 0.78rem !important;
        border: none !important;
        padding: 0.5rem 0.75rem !important;
        border-bottom: 1px solid rgba(255,255,255,0.03) !important;
        transition: all 0.15s ease !important;
    }}
    .stDataFrame tbody tr:hover td {{
        background: rgba(0, 200, 255, 0.04) !important;
        border-color: transparent !important;
    }}
    .stDataFrame tbody tr td:first-child {{
        border-radius: 8px 0 0 8px !important;
    }}
    .stDataFrame tbody tr td:last-child {{
        border-radius: 0 8px 8px 0 !important;
    }}

    /* ── Buttons ──────────────────────────────────────────────────────── */
    .stButton button {{
        background: linear-gradient(135deg, {C_ACCENT} 0%, #7C4DFF 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.4rem 1.2rem !important;
        font-size: 0.8rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(0, 200, 255, 0.15) !important;
        position: relative !important;
        overflow: hidden !important;
    }}
    .stButton button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(0, 200, 255, 0.25) !important;
    }}
    .stButton button:active {{
        transform: scale(0.97) !important;
    }}
    .stButton button::after {{
        content: '';
        position: absolute;
        top: 50%; left: 50%;
        width: 0; height: 0;
        background: rgba(255,255,255,0.2);
        border-radius: 50%;
        transition: all 0.5s ease;
        transform: translate(-50%, -50%);
    }}
    .stButton button:active::after {{
        width: 200px; height: 200px;
    }}

    /* ── Selectbox / Input ────────────────────────────────────────────── */
    div[data-baseweb="select"] > div {{
        background: rgba(18, 24, 33, 0.8) !important;
        border: 1px solid {C_BORDER} !important;
        border-radius: 10px !important;
        transition: all 0.2s !important;
    }}
    div[data-baseweb="select"] > div:hover {{
        border-color: rgba(0, 200, 255, 0.2) !important;
    }}
    div[data-baseweb="select"] > div[aria-selected="true"] {{
        border-color: {C_ACCENT} !important;
    }}

    /* ── Slider ───────────────────────────────────────────────────────── */
    .stSlider div[data-baseweb="slider"] div[role="slider"] {{
        background: {C_ACCENT} !important;
        box-shadow: 0 0 8px rgba(0, 200, 255, 0.3) !important;
    }}
    .stSlider div[data-baseweb="slider"] div[role="slider"]:focus {{
        box-shadow: 0 0 16px rgba(0, 200, 255, 0.5) !important;
    }}

    /* ── Tabs ─────────────────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px !important;
        background: transparent !important;
        padding: 0 !important;
        border-radius: 12px !important;
        border: 1px solid {C_BORDER} !important;
        overflow: hidden !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent !important;
        border-radius: 0 !important;
        padding: 0.5rem 1.2rem !important;
        color: {C_TEXT_MUTED} !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        border: none !important;
        transition: all 0.2s !important;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        background: rgba(0, 200, 255, 0.05) !important;
        color: #FFFFFF !important;
    }}
    .stTabs [aria-selected="true"] {{
        background: rgba(0, 200, 255, 0.1) !important;
        color: {C_ACCENT} !important;
        font-weight: 600 !important;
        box-shadow: inset 0 -2px 0 {C_ACCENT} !important;
    }}

    /* ── Expander ─────────────────────────────────────────────────────── */
    .streamlit-expanderHeader {{
        background: linear-gradient(135deg, #121821 0%, #0F1520 100%) !important;
        border: 1px solid {C_BORDER} !important;
        border-radius: 12px !important;
        padding: 0.6rem 1rem !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: {C_ACCENT} !important;
        transition: all 0.2s !important;
    }}
    .streamlit-expanderHeader:hover {{
        border-color: rgba(0, 200, 255, 0.2) !important;
    }}

    /* ── Dividers ─────────────────────────────────────────────────────── */
    hr {{
        border: none !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent, {C_BORDER}, transparent) !important;
        margin: 1.5rem 0 !important;
    }}
    .neon-divider {{
        height: 2px;
        background: linear-gradient(90deg, transparent, {C_ACCENT}, #7C4DFF, transparent);
        border: none;
        margin: 1.5rem 0;
        border-radius: 2px;
        opacity: 0.6;
    }}

    /* ── Skeleton Loader ──────────────────────────────────────────────── */
    .skeleton {{
        background: linear-gradient(90deg, rgba(18,24,33,0.6) 25%, rgba(30,40,60,0.8) 50%, rgba(18,24,33,0.6) 75%);
        background-size: 200% 100%;
        animation: shimmer 1.5s ease-in-out infinite;
        border-radius: 12px;
        height: 80px;
        margin-bottom: 0.5rem;
    }}
    @keyframes shimmer {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
    }}

    /* ── Page transition ──────────────────────────────────────────────── */
    .main > div:first-child {{
        animation: fadeIn 0.4s ease-out;
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* ── Alert Cards ──────────────────────────────────────────────────── */
    .alert-card {{
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.6rem;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }}
    .alert-card:hover {{
        transform: translateX(4px);
    }}
    .alert-card.critical {{
        background: linear-gradient(135deg, rgba(255, 23, 68, 0.08), rgba(255, 23, 68, 0.02));
        border-left: 4px solid {C_CRITICAL};
        box-shadow: 0 0 20px rgba(255, 23, 68, 0.05);
    }}
    .alert-card.high {{
        background: linear-gradient(135deg, rgba(255, 152, 0, 0.08), rgba(255, 152, 0, 0.02));
        border-left: 4px solid {C_HIGH};
    }}
    .alert-card.medium {{
        background: linear-gradient(135deg, rgba(255, 213, 79, 0.08), rgba(255, 213, 79, 0.02));
        border-left: 4px solid {C_MEDIUM};
    }}
    .alert-card.low {{
        background: linear-gradient(135deg, rgba(0, 200, 255, 0.08), rgba(0, 200, 255, 0.02));
        border-left: 4px solid {C_ACCENT};
    }}
    .alert-card .alert-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 0.4rem;
    }}
    .alert-card .alert-title {{
        font-weight: 600;
        font-size: 0.85rem;
        color: #FFFFFF;
    }}
    .alert-card .alert-meta {{
        font-size: 0.75rem;
        color: {C_TEXT_MUTED};
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin: 0.2rem 0;
    }}
    .alert-card .alert-reason {{
        font-size: 0.7rem;
        color: rgba(255,255,255,0.45);
        line-height: 1.4;
    }}
    .alert-card .alert-actions {{
        display: flex;
        gap: 0.4rem;
        margin-top: 0.5rem;
        flex-wrap: wrap;
        align-items: center;
    }}
    .alert-card .alert-actions button {{
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        border: 1px solid {C_BORDER};
        background: transparent;
        color: {C_TEXT_MUTED};
        font-size: 0.65rem;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.2s;
    }}
    .alert-card .alert-actions button:hover {{
        border-color: {C_ACCENT};
        color: {C_ACCENT};
        background: rgba(0,200,255,0.05);
    }}

    /* ── Employee Profile Card ────────────────────────────────────────── */
    .emp-profile-card {{
        background: linear-gradient(135deg, #121821 0%, #0F1520 100%);
        border: 1px solid {C_BORDER};
        border-radius: 18px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        display: flex;
        align-items: center;
        gap: 1.5rem;
    }}
    .emp-avatar {{
        width: 64px; height: 64px;
        border-radius: 16px;
        background: linear-gradient(135deg, {C_ACCENT}, #7C4DFF);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.5rem; font-weight: 700; color: #FFFFFF;
        flex-shrink: 0;
        box-shadow: 0 4px 16px rgba(0, 200, 255, 0.2);
    }}
    .emp-detail h2 {{ margin: 0; }}
    .emp-detail .emp-meta {{
        display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.4rem;
    }}

    /* Responsive adjustments */
    @media (max-width: 768px) {{
        .soc-header {{ flex-direction: column; gap: 0.5rem; }}
        .soc-header-right {{ flex-wrap: wrap; }}
    }}
</style>
"""

@st.cache_data
def load_data():
    for p in ["risk_analysis.csv", "featured_events.csv", "final_events.csv"]:
        fp = os.path.join(_DATA_DIR, "processed" if p != "final_events.csv" else "raw", p)
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            if not df.empty:
                return df
    return pd.DataFrame()

@st.cache_data
def load_profiles():
    fp = os.path.join(_DATA_DIR, "raw", "user_profiles.csv")
    if os.path.exists(fp):
        return pd.read_csv(fp)
    return pd.DataFrame()

def risk_color(s):
    if s >= 81: return "#ff1744"
    if s >= 61: return "#ff8800"
    if s >= 41: return "#ffbb00"
    if s >= 21: return "#00c853"
    return "#00d4ff"

def sidebar_filters(df):
    with st.sidebar:
        # ── Premium SOC Logo + Branding ──
        st.markdown(f"""
        <div class="sidebar-logo">
            <div class="shield">🛡️</div>
            <div>
                <div class="brand">SOC Anomaly</div>
                <div class="sub">Honeywell Cyber</div>
                <div class="accent-line"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Navigation with Icons ──
        st.markdown("### NAVIGATION")
        nav_icons = {
            "Overview": "📊",
            "Employee Timeline": "👤",
            "Threat Map": "🌍",
            "Live Alerts": "🔔",
            "Analytics": "📈"
        }
        nav_labels = list(nav_icons.keys())
        page = st.radio(
            "Navigation",
            nav_labels,
            label_visibility="collapsed",
            format_func=lambda x: f"{nav_icons.get(x, '')}  {x}"
        )
        st.markdown("<hr class='neon-divider'>", unsafe_allow_html=True)

        # ── Filters Section ──
        st.markdown("### 🔍 FILTERS")
        dept = st.selectbox("Department", ["All"] + sorted(df["department"].unique())) if not df.empty else "All"
        atk_opts = ["All"] + sorted(df[df["attack_type"] != "normal"]["attack_type"].unique().tolist()) if not df.empty else ["All"]
        atk = st.selectbox("Attack Type", atk_opts)
        min_r = st.slider("Min Risk Score", 0, 100, 0) if "risk_score" in df.columns else 0
        emp = st.selectbox("Employee", ["All"] + sorted(df["employee_name"].unique())) if not df.empty else "All"

        st.markdown("<hr class='neon-divider'>", unsafe_allow_html=True)

        # ── Download Section ──
        st.markdown("### 📥 EXPORT")
        if not df.empty:
            csv_data = df.to_csv(index=False)
            st.download_button("⬇ Export CSV", csv_data, "soc_alerts.csv", "text/csv", use_container_width=True)
            st.markdown(f'<div style="font-size:0.7rem;color:#555;text-align:center;margin-top:0.5rem">📦 {len(df):,} events loaded</div>', unsafe_allow_html=True)

        # ── Pinned Bottom Section ──
        st.markdown("""
        <div class="sidebar-bottom">
            <div style="display:flex;align-items:center;gap:0.6rem;padding:0.25rem 0">
                <div class="soc-profile" style="width:32px;height:32px;font-size:0.7rem">HS</div>
                <div>
                    <div style="font-size:0.75rem;font-weight:600;color:#fff">SOC Analyst</div>
                    <div style="display:flex;align-items:center;gap:0.3rem;margin-top:1px">
                        <span class="status-chip green" style="font-size:0.55rem;padding:0.1rem 0.5rem">
                            <span class="dot"></span> ONLINE
                        </span>
                        <span style="font-size:0.55rem;color:#555">v3.0</span>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        return page, dept, atk, min_r, emp

def apply_filters(df, dept, atk, min_r, emp):
    if dept != "All": df = df[df["department"] == dept]
    if atk != "All": df = df[df["attack_type"] == atk]
    if min_r > 0 and "risk_score" in df.columns: df = df[df["risk_score"] >= min_r]
    if emp != "All": df = df[df["employee_name"] == emp]
    return df

def kpi_metrics(df):
    total = len(df)
    attacks = len(df[df["attack_type"] != "normal"]) if "attack_type" in df.columns else 0
    critical = len(df[df["risk_score"] >= 81]) if "risk_score" in df.columns else 0
    high = len(df[(df["risk_score"] >= 61) & (df["risk_score"] < 81)]) if "risk_score" in df.columns else 0
    failed = int(df["failed_attempts"].sum()) if "failed_attempts" in df.columns else 0
    atk_pct = attacks / max(total, 1) * 100

    # Render premium KPI cards
    kpis = [
        ("📊", "Total Events", f"{total:,}", "↑ 2.4%", "up", ""),
        ("⚠️", "Attacks Detected", f"{attacks:,}", f"↑ {atk_pct:.1f}%", "up", ""),
        ("🔴", "Critical Risk", f"{critical:,}", f"{'↑' if critical > 0 else '↓'} {max(critical, 1)}", "down" if critical > 0 else "up", "critical-glow"),
        ("🟠", "High Risk", f"{high:,}", f"{'↑' if high > 0 else '↓'} {max(high, 1)}", "down" if high > 0 else "up", ""),
        ("🔑", "Failed Logins", f"{failed:,}", "↓ 3.1%", "up", ""),
    ]
    cols = st.columns(5)
    for idx, (icon, label, value, change, change_dir, extra) in enumerate(kpis):
        with cols[idx]:
            st.markdown(f"""
            <div class="kpi-card {extra}">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <span class="kpi-change {change_dir}">{change}</span>
            </div>
            """, unsafe_allow_html=True)

def render_overview_page(df):
    st.title("Security Operations Center — Overview")
    kpi_metrics(df)
    col1, col2 = st.columns(2)
    with col1:
        if "attack_type" in df.columns:
            vc = df["attack_type"].value_counts()
            colors = [risk_color(i) for i in range(len(vc))]
            fig = go.Figure(data=[go.Pie(labels=vc.index, values=vc.values, hole=0.45,
                                          marker=dict(colors=px.colors.sequential.Viridis_r[:len(vc)]),
                                          textinfo="label+percent", textfont=dict(size=11))])
            fig.update_layout(title="Attack Type Distribution", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=350,
                              legend=dict(font=dict(color="#e0e4f0"), orientation="h", y=-0.2))
            st.plotly_chart(fig, width='stretch')
    with col2:
        if "risk_level" in df.columns:
            rl = df["risk_level"].value_counts()
            order = ["normal", "low", "medium", "high", "critical"]
            rl = rl.reindex(order, fill_value=0)
            rcolors = {"normal":"#00d4ff","low":"#00c853","medium":"#ffbb00","high":"#ff8800","critical":"#ff1744"}
            fig = go.Figure([go.Bar(x=list(rl.index), y=list(rl.values), marker_color=[rcolors.get(l,"#888") for l in rl.index])])
            fig.update_layout(title="Risk Level Distribution", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=350)
            st.plotly_chart(fig, width='stretch')
    # Department risk
    if "department" in df.columns and "risk_score" in df.columns:
        dr = df.groupby("department")["risk_score"].agg(["mean", "max", "count"]).reset_index()
        dr.columns = ["Department", "Avg Risk", "Max Risk", "Events"]
        fig = px.bar(dr.sort_values("Avg Risk", ascending=False), x="Department", y="Avg Risk",
                      color="Avg Risk", color_continuous_scale=["#00c853","#ffbb00","#ff1744"],
                      hover_data=["Max Risk", "Events"], text_auto=".0f")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=350)
        st.plotly_chart(fig, width='stretch')
    # Risk timeline
    if "timestamp" in df.columns and "risk_score" in df.columns:
        df_ts = df.copy()
        df_ts["timestamp"] = pd.to_datetime(df_ts["timestamp"])
        tl = df_ts.set_index("timestamp").resample("D").agg({"risk_score":"mean","event_id":"count"}).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tl["timestamp"], y=tl["risk_score"], mode="lines+markers", name="Avg Risk",
                                  line=dict(color="#ff1744", width=2), marker=dict(size=6, color="#ff1744")))
        fig.add_trace(go.Bar(x=tl["timestamp"], y=tl["event_id"], name="Event Count", yaxis="y2",
                             marker=dict(color="#00d4ff", opacity=0.25)))
        fig.update_layout(title="Risk Timeline", xaxis_title="Date", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=400,
                          yaxis=dict(title="Avg Risk Score"), yaxis2=dict(overlaying="y", side="right", title="Count"))
        st.plotly_chart(fig, width='stretch')
    # High risk table
    if "risk_score" in df.columns:
        hrd = df[df["risk_score"] >= 41].sort_values("risk_score", ascending=False)
        if not hrd.empty:
            st.markdown("### 🚨 High & Medium Risk Events")
            # Include LSTM columns if available
            display_cols = ["timestamp","employee_name","department","risk_score","risk_level","attack_type","resource_accessed"]
            extra_cols = ["lstm_anomaly_probability","lstm_confidence","behavior_drift"]
            for c in extra_cols:
                if c in hrd.columns:
                    display_cols.append(c)
            display_cols += ["risk_reasons","mitre_technique","recommended_action"]
            cols = [c for c in display_cols if c in hrd.columns]
            show = hrd[cols].head(25) if cols else hrd.head(25)
            st.dataframe(show, width='stretch', hide_index=True)

    # LSTM Model Info Section
    has_lstm = "lstm_anomaly_probability" in df.columns
    if has_lstm:
        st.markdown("### 🧠 Model Dashboard")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            avg_lstm_prob = df["lstm_anomaly_probability"].mean()
            st.metric("LSTM Anomaly Prob", f"{avg_lstm_prob:.3f}")
        with c2:
            avg_lstm_conf = df["lstm_confidence"].mean()
            st.metric("LSTM Confidence", f"{avg_lstm_conf:.3f}")
        with c3:
            avg_drift = df["behavior_drift"].mean()
            st.metric("Behavior Drift", f"{avg_drift:.3f}")
        with c4:
            lstm_anomalies = df["lstm_anomaly"].sum() if "lstm_anomaly" in df.columns else 0
            st.metric("LSTM Anomalies", f"{lstm_anomalies}")

        # Combined anomaly detection metric
        st.markdown("#### Anomaly Score Comparison")
        if "anomaly_score" in df.columns and "lstm_anomaly_score" in df.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(min(200, len(df)))),
                y=df["anomaly_score"].head(200),
                mode="lines",
                name="Isolation Forest Score",
                line=dict(color="#00C8FF", width=1.5),
            ))
            # Normalize LSTM score for comparison
            lstm_scores = df["lstm_anomaly_score"].head(200)
            if lstm_scores.max() > 0:
                lstm_norm = lstm_scores / lstm_scores.max() * abs(df["anomaly_score"].head(200)).max()
            else:
                lstm_norm = lstm_scores
            fig.add_trace(go.Scatter(
                x=list(range(min(200, len(df)))),
                y=lstm_norm,
                mode="lines",
                name="LSTM Score (scaled)",
                line=dict(color="#FF1744", width=1.5, dash="dot"),
            ))
            fig.update_layout(
                title="Isolation Forest vs LSTM Anomaly Scores (First 200 events)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e0e4f0",
                height=300,
                legend=dict(font=dict(color="#e0e4f0"), orientation="h", y=-0.3),
            )
            st.plotly_chart(fig, width='stretch')

def render_employee_page(df):
    st.title("Employee Timeline & Baseline")
    employees = sorted(df["employee_name"].unique()) if "employee_name" in df.columns else []
    if not employees:
        st.warning("No employee data")
        return
    sel = st.selectbox("Select Employee", employees)
    edf = df[df["employee_name"] == sel].copy()
    if edf.empty: return
    edf["timestamp"] = pd.to_datetime(edf["timestamp"])
    edf = edf.sort_values("timestamp")
    # Compute baseline
    emp_normal = edf[edf["attack_type"] == "normal"] if "attack_type" in edf.columns else edf
    baseline = {}
    if not emp_normal.empty:
        baseline["Dept"] = emp_normal["department"].mode().iloc[0] if "department" in emp_normal.columns else "N/A"
        baseline["Role"] = emp_normal["role"].mode().iloc[0] if "role" in emp_normal.columns else "N/A"
        baseline["City"] = emp_normal["office_city"].mode().iloc[0] if "office_city" in emp_normal.columns else "N/A"
        baseline["Privilege"] = emp_normal["privilege"].mode().iloc[0] if "privilege" in emp_normal.columns else "N/A"
        baseline["Avg Session (min)"] = round(emp_normal["session_duration"].mean() / 60, 1) if "session_duration" in emp_normal.columns else 0
        baseline["Events"] = len(emp_normal)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Employee ID", edf["entity_id"].iloc[0] if "entity_id" in edf.columns else "N/A")
        st.metric("Department", baseline.get("Dept", "N/A"))
    with c2:
        st.metric("Role", baseline.get("Role", "N/A"))
        st.metric("Office", baseline.get("City", "N/A"))
    with c3:
        st.metric("Privilege", baseline.get("Privilege", "N/A"))
        st.metric("Avg Session (min)", baseline.get("Avg Session (min)", 0))
    with c4:
        avg_r = round(edf["risk_score"].mean(), 1) if "risk_score" in edf.columns else 0
        st.metric("Avg Risk", avg_r)
        st.metric("Total Events", baseline.get("Events", 0))
    # Timeline
    colors = [risk_color(s) for s in edf["risk_score"]] if "risk_score" in edf.columns else ["#00d4ff"]*len(edf)
    sizes = [min(max(s/2, 8), 30) for s in edf["risk_score"]] if "risk_score" in edf.columns else [10]*len(edf)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edf["timestamp"], y=[1]*len(edf), mode="markers",
                             marker=dict(size=sizes, color=colors, line=dict(width=1, color="#fff")),
                             text=edf.apply(lambda r: f"Resource: {r.get('resource_accessed','N/A')}<br>Risk: {r.get('risk_score','N/A')}<br>Attack: {r.get('attack_type','N/A')}", axis=1),
                             hoverinfo="text"))
    fig.update_layout(title=f"Activity Timeline — {sel}", yaxis=dict(showticklabels=False, range=[0,2]),
                      paper_bgcolor="rgba(0,0,0,0)", height=250, showlegend=False)
    st.plotly_chart(fig, width='stretch')
    # Resource access pattern
    st.markdown("#### Resource Access Pattern")
    if "resource_accessed" in edf.columns:
        rc = edf["resource_accessed"].value_counts().head(15)
        fig = px.bar(x=rc.values, y=rc.index, orientation="h", color=rc.values, color_continuous_scale=["#00d4ff","#ff1744"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=300)
        st.plotly_chart(fig, width='stretch')
    # Event history table
    cols = [c for c in ["timestamp","resource_accessed","risk_score","risk_level","attack_type","risk_reasons"] if c in edf.columns]
    st.dataframe(edf[cols].sort_values("timestamp", ascending=False).head(100), width='stretch', hide_index=True)

def render_threat_map(df):
    st.title("Threat Intelligence Map")
    if not all(c in df.columns for c in ["latitude","longitude","risk_score"]):
        st.warning("Geolocation data not available")
        return
    pd_df = df.copy()
    if len(pd_df) > 3000:
        hr = pd_df[pd_df["risk_score"] >= 41]
        nr = pd_df[pd_df["risk_score"] < 41].sample(min(1000, len(pd_df[pd_df["risk_score"] < 41])), random_state=42)
        pd_df = pd.concat([hr, nr])
    fig = px.scatter_geo(pd_df, lat="latitude", lon="longitude", color="risk_score", size="risk_score",
                          hover_name="employee_name", hover_data=["department","attack_type","risk_reasons"],
                          color_continuous_scale=["#00c853","#ffbb00","#ff1744"], projection="natural earth",
                          title="Global Threat Distribution", size_max=25, opacity=0.8)
    fig.update_layout(geo=dict(showland=True, landcolor="#1a2340", coastlinecolor="#2e3345", showocean=True, oceancolor="#0d111a",
                                showcountries=True, countrycolor="#2e3345", projection_type="equirectangular"),
                      paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=650)
    st.plotly_chart(fig, width='stretch')
    if "risk_score" in df.columns:
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Cities with Events", df["office_city"].nunique() if "office_city" in df.columns else 0)
        with c2: st.metric("Countries", df["country"].nunique() if "country" in df.columns else 0)
        with c3: st.metric("High Risk Locations", len(df[df["risk_score"] >= 61]))

def render_live_alerts(df):
    st.title("Live Security Alerts")
    if "risk_score" not in df.columns:
        st.warning("Risk scores not available")
        return
    auto_refresh = st.checkbox("Auto-refresh (simulated)", value=True)
    if auto_refresh:
        _time.sleep(0.5)
        st.rerun()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.metric("Critical", len(df[df["risk_score"] >= 81]), delta_color="inverse")
    with c2: st.metric("High", len(df[(df["risk_score"] >= 61) & (df["risk_score"] < 81)]), delta_color="inverse")
    with c3: st.metric("Medium", len(df[(df["risk_score"] >= 41) & (df["risk_score"] < 61)]))
    with c4: st.metric("Low", len(df[(df["risk_score"] >= 21) & (df["risk_score"] < 41)]))
    with c5: st.metric("Normal", len(df[df["risk_score"] < 21]))
    # Risk gauge
    avg_r = df["risk_score"].mean()
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=avg_r,
                                  title={"text": "Avg Risk", "font": {"color": "#e0e4f0", "size": 14}},
                                  delta={"reference": 20, "increasing": {"color": "#ff1744"}, "decreasing": {"color": "#00c853"}},
                                  gauge={"axis": {"range": [0, 100], "tickcolor": "#e0e4f0"},
                                         "bar": {"color": risk_color(avg_r)},
                                         "steps": [{"range": [0,20],"color":"#132a20"},{"range":[20,40],"color":"#2a2813"},
                                                   {"range":[40,60],"color":"#2a1f13"},{"range":[60,80],"color":"#2a1313"},
                                                   {"range":[80,100],"color":"#3d0a0a"}],
                                         "threshold": {"line": {"color":"#fff","width":4},"thickness":0.75,"value":avg_r}}))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300, font={"color": "#e0e4f0"})
    st.plotly_chart(fig, width='stretch')
    # Alert feed with premium cards
    st.markdown("### Alert Feed")
    alerts = df[df["risk_score"] >= 41].sort_values("timestamp", ascending=False).head(50)
    if alerts.empty:
        st.info("No high-risk alerts")
    else:
        for _, a in alerts.iterrows():
            rv = a.get("risk_score", 0)
            rl = a.get("risk_level", "low")
            severity_class = "critical" if rv >= 81 else "high" if rv >= 61 else "medium" if rv >= 41 else "low"
            rec = a.get("recommended_action", "")
            risk_reason = str(a.get("risk_reasons", ""))
            st.markdown(f"""
            <div class="alert-card {severity_class}">
                <div class="alert-header">
                    <div class="alert-title">🚨 {a.get('employee_name','N/A')} — {a.get('attack_type','N/A')}</div>
                    <span class="status-chip {'red' if severity_class == 'critical' else 'orange' if severity_class == 'high' else 'green'}" style="font-size:0.55rem;padding:0.1rem 0.5rem">
                        Risk: {rv:.0f}
                    </span>
                </div>
                <div class="alert-meta">
                    <span>🕐 {a.get('timestamp','N/A')}</span>
                    <span>🏢 {a.get('department','N/A')}</span>
                    <span>🔑 {a.get('resource_accessed','N/A')}</span>
                    <span style="color:{risk_color(rv)}">● {rl.upper()}</span>
                </div>
                <div class="alert-reason">{risk_reason[:250]}</div>
                <div class="alert-actions">
                    <button>🔍 Investigate</button>
                    <button>✓ Dismiss</button>
                    <button>⬆ Escalate</button>
                    <span style="margin-left:auto;font-size:0.65rem;color:rgba(255,255,255,0.3)">🔧 {rec[:100]}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

def render_analytics_page(df):
    st.title("Advanced Analytics")
    # Confusion matrix for anomaly detection
    if all(c in df.columns for c in ["attack_type", "anomaly_prediction"]):
        st.markdown("### 🔍 Anomaly Detection Performance")
        actual = (df["attack_type"] != "normal").astype(int)
        predicted = df["anomaly_prediction"]
        tp = ((actual == 1) & (predicted == 1)).sum()
        tn = ((actual == 0) & (predicted == 0)).sum()
        fp = ((actual == 0) & (predicted == 1)).sum()
        fn = ((actual == 1) & (predicted == 0)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 0.001)
        cm = np.array([[tn, fp], [fn, tp]])
        fig = px.imshow(cm, text_auto=True, x=["Predicted Normal", "Predicted Anomaly"], y=["Actual Normal", "Actual Anomaly"],
                         color_continuous_scale="RdBu_r", aspect="auto", title="Confusion Matrix")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=400)
        st.plotly_chart(fig, width='stretch')
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Precision", f"{precision:.2%}")
        with c2: st.metric("Recall", f"{recall:.2%}")
        with c3: st.metric("F1 Score", f"{f1:.2%}")
        with c4: st.metric("Accuracy", f"{(tp+tn)/max(len(df),1):.2%}")
    # Feature importance
    st.markdown("### 📈 Feature Analysis")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feats = [c for c in num_cols if c not in {"year","month","day","Unnamed: 0","year","event_id_encoded","entity_id_encoded","employee_name_encoded"}][:15]
    if len(feats) >= 3:
        corr = df[feats].corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix",
                        height=600, width=600)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0")
        st.plotly_chart(fig, width='stretch')
    # Attack type breakdown
    if "attack_type" in df.columns and "risk_score" in df.columns:
        st.markdown("### 📊 Attack Type Analysis")
        perf = df.groupby("attack_type").agg({"risk_score":["mean","max","count"]})
        perf.columns = ["Avg Risk","Max Risk","Count"]
        perf = perf.sort_values("Avg Risk", ascending=False)
        fig = px.bar(perf, x=perf.index, y="Avg Risk", color="Avg Risk", text_auto=".0f",
                     color_continuous_scale=["#00c853","#ffbb00","#ff1744"], title="Avg Risk by Attack Type")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e4f0", height=400)
        st.plotly_chart(fig, width='stretch')
        st.dataframe(perf, width='stretch')
    # Statistical summary
    with st.expander("### 📋 Dataset Statistics"):
        desc = df.describe().reset_index()
        desc = desc.round(2)
        st.dataframe(desc, width='stretch')
        st.markdown("#### Column Info")
        info = pd.DataFrame({"Type": df.dtypes.astype(str), "Non-Null": df.count(), "Null": df.isnull().sum(), "Unique": [df[c].nunique() for c in df.columns]})
        info = info.reset_index().rename(columns={"index": "Column"})
        st.dataframe(info, width='stretch')

def render_soc_header(df):
    """Premium SOC top navigation header."""
    now_str = datetime.now().strftime("%H:%M:%S")
    # Determine threat level
    avg_risk = df["risk_score"].mean() if "risk_score" in df.columns else 0
    if avg_risk >= 61:
        threat_lvl, threat_color, threat_bg = "CRITICAL", "#FF1744", "rgba(255,23,68,0.15)"
    elif avg_risk >= 41:
        threat_lvl, threat_color, threat_bg = "HIGH", "#FF9800", "rgba(255,152,0,0.15)"
    elif avg_risk >= 21:
        threat_lvl, threat_color, threat_bg = "MEDIUM", "#FFD54F", "rgba(255,213,79,0.15)"
    else:
        threat_lvl, threat_color, threat_bg = "LOW", "#00E676", "rgba(0,230,118,0.15)"
    st.markdown(f"""
    <div class="soc-header">
        <div class="soc-header-left">
            <div class="soc-header-time">
                {now_str}
                <span class="secs">UTC</span>
            </div>
            <div class="soc-header-divider"></div>
            <span class="status-chip green"><span class="dot"></span> ONLINE</span>
            <span class="status-chip cyan"><span class="dot"></span> ISOLATION FOREST + LSTM</span>
            <span class="status-chip cyan"><span class="dot"></span> SEQUENCE ACTIVE</span>
        </div>
        <div class="soc-header-right">
            <span class="soc-threat-level" style="background:{threat_bg};color:{threat_color};border:1px solid {threat_color}33">
                ⚡ {threat_lvl} THREAT
            </span>
            <div class="soc-header-divider"></div>
            <div class="soc-notif">
                🔔
                <span class="badge">{len(df[df['risk_score'] >= 81]) if 'risk_score' in df.columns else 0}</span>
            </div>
            <div class="soc-profile">HS</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def main():
    st.markdown(SOC_CSS, unsafe_allow_html=True)
    df = load_data()
    if df.empty:
        st.error("No data found. Run `python main.py` first to generate data.")
        st.code("cd Honeywell_Cyber_Anomaly && python main.py")
        return
    page, dept, atk, min_r, emp = sidebar_filters(df)
    df = apply_filters(df, dept, atk, min_r, emp)
    render_soc_header(df)
    pages = {"Overview": render_overview_page, "Employee Timeline": render_employee_page,
             "Threat Map": render_threat_map, "Live Alerts": render_live_alerts,
             "Analytics": render_analytics_page}
    pages[page](df)
    # Premium footer
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0.5rem 1.5rem;font-size:0.65rem;color:#444">
        <span>© 2026 Honeywell Cyber — SOC Anomaly Detection System v3.0</span>
        <span style="display:flex;gap:1rem">
            <span class="status-chip green" style="font-size:0.55rem;padding:0.1rem 0.5rem"><span class="dot"></span> SYSTEM STABLE</span>
            <span class="status-chip cyan" style="font-size:0.55rem;padding:0.1rem 0.5rem"><span class="dot"></span> {len(df):,} EVENTS</span>
        </span>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
