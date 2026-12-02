from datetime import datetime
import json
import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# 1. PAGE SETUP & ADAPTIVE iOS LIQUID GLASS THEME
# ------------------------------------------------------------------
st.set_page_config(
    page_title="CDSS - ICU Blood Gas Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="auto",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

theme_icon = "🌙" if st.session_state.dark_mode else "💡"
if st.button(theme_icon, key="theme_toggle_btn", help="Tukar Dark / Light Mode"):
    st.session_state.dark_mode = not st.session_state.dark_mode
    st.rerun()

KPA_TO_MMHG = 7.50062
IS_DARK = st.session_state.dark_mode

if IS_DARK:
    BG_VAR = "#0B1120"
    SURFACE_VAR = "#131C31"
    CELL_HOVER_VAR = "#1A253C"
    THEAD_BG_VAR = "#192338"
    INK = "#F1F5F9"
    MUTED = "#94A3B8"
    RULE = "#1E293B"
    GRID = "#1E293B"
    C_PAO2 = "#38BDF8"
    C_SIM = "#94A3B8"
    C_PH = "#2DD4BF"
    C_PACO2 = "#FB923C"
    C_OK = "#34D399"
    OK_BG_VAR = "#0F291E"
    C_CRIT = "#F87171"
    CRIT_BG_VAR = "#2A1215"
    ACCENT_VAR = "#2DD4BF"
    ACCENT_SOFT_VAR = "#132E32"
    WARN_VAR = "#FB923C"
    SIDEBAR_GLASS_BG = "rgba(15, 23, 42, 0.48)"
    SIDEBAR_GLASS_BORDER = "rgba(255, 255, 255, 0.20)"
    SIDEBAR_GLASS_SHADOW = "4px 0 32px rgba(0, 0, 0, 0.45), inset -1px 0 0 rgba(255, 255, 255, 0.14)"
    BUBBLE_GLASS_BG = "rgba(15, 23, 42, 0.42)"
    BUBBLE_GLASS_BORDER = "rgba(255, 255, 255, 0.24)"
    BUBBLE_GLASS_SHADOW = "0 24px 48px rgba(0, 0, 0, 0.55), inset 0 1.5px 1px rgba(255, 255, 255, 0.32), inset 0 -1px 1px rgba(255, 255, 255, 0.08)"
    CHIP_GLASS_BG = "rgba(255, 255, 255, 0.08)"
    BTN_GLASS_BG = "rgba(30, 41, 59, 0.50)"
    USER_MSG_BG = "rgba(45, 212, 191, 0.24)"
    AI_MSG_BG = "rgba(255, 255, 255, 0.07)"
else:
    BG_VAR = "#F4F6F8"
    SURFACE_VAR = "#FFFFFF"
    CELL_HOVER_VAR = "#FAFBFD"
    THEAD_BG_VAR = "#EEF1F5"
    INK = "#17233A"
    MUTED = "#5B6779"
    RULE = "#D9DFE6"
    GRID = "#E7EBF0"
    C_PAO2 = "#1D4E89"
    C_SIM = "#8A94A6"
    C_PH = "#0B6E6E"
    C_PACO2 = "#B54708"
    C_OK = "#1F7A4D"
    OK_BG_VAR = "#EDF6F0"
    C_CRIT = "#B42318"
    CRIT_BG_VAR = "#FDF0EE"
    ACCENT_VAR = "#0B6E6E"
    ACCENT_SOFT_VAR = "#E6F2F2"
    WARN_VAR = "#B54708"
    SIDEBAR_GLASS_BG = "rgba(255, 255, 255, 0.52)"
    SIDEBAR_GLASS_BORDER = "rgba(255, 255, 255, 0.85)"
    SIDEBAR_GLASS_SHADOW = "4px 0 30px rgba(15, 23, 42, 0.08), inset -1px 0 0 rgba(255, 255, 255, 0.90)"
    BUBBLE_GLASS_BG = "rgba(255, 255, 255, 0.48)"
    BUBBLE_GLASS_BORDER = "rgba(255, 255, 255, 0.88)"
    BUBBLE_GLASS_SHADOW = "0 20px 44px rgba(15, 23, 42, 0.16), inset 0 1.5px 1px rgba(255, 255, 255, 0.95), inset 0 -1px 1px rgba(255, 255, 255, 0.45)"
    CHIP_GLASS_BG = "rgba(255, 255, 255, 0.45)"
    BTN_GLASS_BG = "rgba(255, 255, 255, 0.52)"
    USER_MSG_BG = "rgba(11, 110, 110, 0.16)"
    AI_MSG_BG = "rgba(255, 255, 255, 0.50)"

PLOT_FONT = dict(family="IBM Plex Sans, sans-serif", color=INK, size=12)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --bg: {BG_VAR};
        --surface: {SURFACE_VAR};
        --ink: {INK};
        --muted: {MUTED};
        --rule: {RULE};
        --accent: {ACCENT_VAR};
        --accent-soft: {ACCENT_SOFT_VAR};
        --ok: {C_OK};
        --ok-bg: {OK_BG_VAR};
        --warn: {WARN_VAR};
        --crit: {C_CRIT};
        --crit-bg: {CRIT_BG_VAR};
        --shadow-sm: 0 1px 3px rgba(23, 35, 58, 0.05), 0 1px 2px rgba(23, 35, 58, 0.03);
        --shadow-md: 0 4px 12px rgba(23, 35, 58, 0.06);
    }}

    html, body, [class*="css"], .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--ink);
        background-color: var(--bg) !important;
        -webkit-font-smoothing: antialiased;
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
    }}
    .main .block-container {{
        max-width: 1320px;
        padding: 2rem 2.5rem 6rem 2.5rem;
    }}
    #MainMenu, footer {{ visibility: hidden; }}

    div.st-key-nex_bridge_input {{
        position: fixed !important;
        left: -9999px !important;
        top: -9999px !important;
        width: 1px !important;
        height: 1px !important;
        opacity: 0 !important;
        overflow: hidden !important;
        pointer-events: none !important;
    }}

    div.st-key-theme_toggle_btn {{
        position: fixed !important;
        top: 56px !important;
        right: 16px !important;
        z-index: 9999999 !important;
        width: auto !important;
    }}
    div.st-key-theme_toggle_btn button {{
        width: 40px !important;
        height: 40px !important;
        min-height: 40px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        background: {BTN_GLASS_BG} !important;
        backdrop-filter: blur(20px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(20px) saturate(180%) !important;
        border: 1px solid {SIDEBAR_GLASS_BORDER} !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.14) !important;
        font-size: 18px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: transform 0.2s ease, border-color 0.2s ease !important;
    }}
    div.st-key-theme_toggle_btn button:hover {{
        border-color: var(--accent) !important;
        transform: scale(1.06);
    }}

    .app-title {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        flex-wrap: wrap;
        margin: 0 0 22px 0;
        padding-bottom: 16px;
        border-bottom: 1px solid var(--rule);
    }}
    .app-title h1 {{
        font-size: clamp(20px, 2.2vw, 25px);
        font-weight: 700;
        margin: 0;
        padding: 0;
        letter-spacing: -0.3px;
        color: var(--ink);
    }}
    .app-title p {{
        font-size: 13px;
        color: var(--muted);
        margin: 5px 0 0 0;
    }}
    .device-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: {BTN_GLASS_BG};
        backdrop-filter: blur(18px) saturate(180%);
        -webkit-backdrop-filter: blur(18px) saturate(180%);
        border: 1px solid {SIDEBAR_GLASS_BORDER};
        border-radius: 999px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: 500;
        color: var(--muted);
        box-shadow: var(--shadow-sm);
        white-space: nowrap;
    }}
    .device-pill .dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--accent);
    }}

    .section-header {{
        font-size: 16px;
        font-weight: 600;
        margin: 32px 0 14px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--rule);
        color: var(--ink);
        letter-spacing: -0.1px;
    }}
    .panel-title {{ font-size: 14px; font-weight: 600; margin: 0 0 8px 0; color: var(--ink); }}
    .note {{ font-size: 12.5px; line-height: 1.55; color: var(--muted); margin: 8px 0 0 0; }}
    .note strong {{ color: var(--ink); font-weight: 600; }}

    .patient-bar {{
        display: flex;
        flex-wrap: wrap;
        background: var(--surface);
        border: 1px solid var(--rule);
        border-radius: 8px;
        margin-bottom: 18px;
        box-shadow: var(--shadow-sm);
        overflow: hidden;
    }}
    .patient-bar .item {{
        padding: 11px 18px;
        border-right: 1px solid var(--rule);
        flex: 1 1 130px;
    }}
    .patient-bar .item:last-child {{ border-right: none; }}
    .patient-bar .k {{ font-size: 11.5px; color: var(--muted); font-weight: 500; }}
    .patient-bar .v {{ font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; color: var(--ink); }}

    .decision {{
        border-left: 4px solid;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 18px;
        box-shadow: var(--shadow-sm);
    }}
    .decision .t {{ font-size: 15.5px; font-weight: 600; }}
    .decision .d {{ font-size: 13px; color: var(--muted); margin-top: 4px; line-height: 1.45; }}
    .decision.ok {{ border-color: var(--ok); background: var(--ok-bg); }}
    .decision.ok .t {{ color: var(--ok); }}
    .decision.alert {{ border-color: var(--crit); background: var(--crit-bg); }}
    .decision.alert .t {{ color: var(--crit); }}

    .readouts {{
        display: grid;
        background: var(--surface);
        border: 1px solid var(--rule);
        border-radius: 8px;
        margin-bottom: 14px;
        box-shadow: var(--shadow-sm);
        overflow: hidden;
    }}
    .readouts.c3 {{ grid-template-columns: repeat(3, 1fr); }}
    .readouts.c5 {{ grid-template-columns: repeat(5, 1fr); }}
    .cell {{
        padding: 16px 20px;
        border-right: 1px solid var(--rule);
        transition: background 0.15s ease;
    }}
    .cell:hover {{ background: {CELL_HOVER_VAR}; }}
    .cell:last-child {{ border-right: none; }}
    .cell-label {{ font-size: 12.5px; color: var(--muted); font-weight: 500; }}
    .cell-value {{
        font-size: clamp(24px, 2.4vw, 32px);
        font-weight: 600;
        line-height: 1.15;
        margin: 5px 0 3px 0;
        font-variant-numeric: tabular-nums;
        color: var(--ink);
    }}
    .cell-unit {{ font-size: 13.5px; color: var(--muted); font-weight: 400; }}
    .cell-foot {{
        font-size: 12px;
        color: var(--muted);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 4px;
    }}
    .readouts.c5 .cell {{ padding: 13px 16px; }}
    .readouts.c5 .cell-value {{ font-size: clamp(18px, 1.8vw, 21px); }}
    .good {{ color: var(--ok); font-weight: 600; }}
    .bad {{ color: var(--crit); font-weight: 600; }}

    section[data-testid="stSidebar"] {{
        background: {SIDEBAR_GLASS_BG} !important;
        backdrop-filter: blur(26px) saturate(190%) !important;
        -webkit-backdrop-filter: blur(26px) saturate(190%) !important;
        border-right: 1px solid {SIDEBAR_GLASS_BORDER} !important;
        box-shadow: {SIDEBAR_GLASS_SHADOW} !important;
        color: var(--ink);
    }}
    section[data-testid="stSidebar"] > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        background: transparent !important;
    }}
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-baseweb="input"] > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
        background: {CHIP_GLASS_BG} !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid {SIDEBAR_GLASS_BORDER} !important;
        border-radius: 10px !important;
    }}
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {{
        color: var(--ink) !important;
    }}
    .side-h {{
        font-size: 13.5px;
        font-weight: 600;
        margin: 20px 0 8px 0;
        color: var(--ink);
        padding-bottom: 4px;
        border-bottom: 1px solid {SIDEBAR_GLASS_BORDER};
    }}
    .side-note {{
        font-size: 12.5px;
        padding: 9px 12px;
        border-radius: 10px;
        margin-top: 10px;
        border-left: 3px solid;
        line-height: 1.45;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }}
    .side-note.ok {{ background: var(--ok-bg); border-color: var(--ok); color: var(--ok); }}
    .side-note.err {{ background: var(--crit-bg); border-color: var(--crit); color: var(--crit); }}
    .side-note.info {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }}

    [data-testid="stTable"] {{ overflow-x: auto; }}
    [data-testid="stTable"] table {{
        border: 1px solid var(--rule);
        border-radius: 8px;
        background: var(--surface) !important;
        color: var(--ink) !important;
        font-size: 13.5px;
        box-shadow: var(--shadow-sm);
    }}
    [data-testid="stTable"] thead th {{
        background: {THEAD_BG_VAR} !important;
        color: var(--ink) !important;
        font-weight: 600;
        border-bottom: 1px solid var(--rule) !important;
        white-space: nowrap;
    }}
    [data-testid="stTable"] tbody th,
    [data-testid="stTable"] td {{
        background: var(--surface) !important;
        color: var(--ink) !important;
        padding: 10px 14px;
        border-color: var(--rule) !important;
        font-variant-numeric: tabular-nums;
    }}

    .footer {{
        color: var(--muted);
        font-size: 12px;
        line-height: 1.6;
        margin-top: 40px;
        padding-top: 14px;
        border-top: 1px solid var(--rule);
    }}

    @media (max-width: 767px) {{
        .main .block-container {{
            padding: 1.1rem 1rem 5.5rem 1rem !important;
        }}
        .readouts.c3 {{ grid-template-columns: 1fr !important; }}
        .readouts.c5 {{ grid-template-columns: repeat(2, 1fr) !important; }}
        .readouts.c5 .cell:last-child {{ grid-column: span 2; border-right: none; }}
        .cell {{
            border-right: none !important;
            border-bottom: 1px solid var(--rule);
            padding: 13px 15px;
        }}
        .readouts.c5 .cell:nth-child(odd):not(:last-child) {{ border-right: 1px solid var(--rule) !important; }}
        .cell:last-child {{ border-bottom: none; }}
        .patient-bar .item {{ flex: 1 1 45%; border-bottom: 1px solid var(--rule); padding: 9px 14px; }}
        div[data-testid="stHorizontalBlock"] {{ flex-direction: column !important; gap: 1rem !important; }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important;
        }}
    }}

    @media (min-width: 768px) and (max-width: 1199px) {{
        .main .block-container {{ padding: 1.6rem 1.8rem 5.5rem 1.8rem !important; }}
        .readouts.c3 {{ grid-template-columns: repeat(3, 1fr); }}
        .readouts.c5 {{ grid-template-columns: repeat(3, 1fr); }}
        .readouts.c5 .cell {{ border-bottom: 1px solid var(--rule); }}
        div[data-testid="stHorizontalBlock"] {{ flex-direction: column !important; gap: 1.2rem !important; }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important;
        }}
    }}
    </style>
""",
    unsafe_allow_html=True,
)


def side_h(text):
    st.sidebar.markdown(f'<div class="side-h">{text}</div>', unsafe_allow_html=True)


def side_note(message, kind="info"):
    st.sidebar.markdown(f'<div class="side-note {kind}">{message}</div>', unsafe_allow_html=True)


def show_upload_success(message="File uploaded."):
    side_note(message, "ok")


def show_upload_error(message="Upload failed."):
    side_note(message, "err")


def show_upload_loading(message="Processing..."):
    side_note(message, "info")


def extract_trailing_number(text):
    m = re.search(r"(\d+)$", str(text).strip())
    return int(m.group(1)) if m else None


st.markdown(
    """
    <div class="app-title">
        <div>
            <h1>ICU blood gas forecast</h1>
            <p>Fecal peritonitis ABG forecasting framework, 2017 cohort. Faculty of Electrical Engineering, UiTM Pasir Gudang.</p>
        </div>
        <div id="liveDevicePill" class="device-pill">
            <span class="dot"></span>
            <span id="liveDeviceText">Detecting screen...</span>
        </div>
    </div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 2. MODEL PIPELINE (BiLSTM-ATTENTION)
# ------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.att = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, rnn_out):
        weights = torch.softmax(self.att(rnn_out), dim=1)
        context = torch.sum(weights * rnn_out, dim=1)
        return context, weights


class BiLSTMModel(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_layers=2, output_dim=3):
        super(BiLSTMModel, self).__init__()
        self.bilstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.2,
        )
        self.attention = Attention(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        context, weights = self.attention(lstm_out)
        return self.fc(context), weights


@st.cache_resource(show_spinner=False)
def load_trained_pipeline():
    model_path = os.path.join("models", "bilstm_attention_cdss.pt")
    scaler_x_path = os.path.join("models", "scaler_features.pkl")
    scaler_y_path = os.path.join("models", "scaler_target.pkl")

    if not os.path.exists(model_path):
        model_path = "bilstm_attention_cdss.pt"
        scaler_x_path = "scaler_features.pkl"
        scaler_y_path = "scaler_target.pkl"

    model = BiLSTMModel(input_dim=7, hidden_dim=64, num_layers=2, output_dim=3)
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()

    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    return model, scaler_x, scaler_y


try:
    bilstm_model, scaler_features, scaler_target = load_trained_pipeline()
    MODEL_LOADED = True
except Exception:
    MODEL_LOADED = False


# ------------------------------------------------------------------
# 3. BIGQUERY CONNECTIONS
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_bq_client():
    try:
        from google.cloud import bigquery
        from google.oauth2 import service_account

        if "gcp_service_account" not in st.secrets:
            return None, "Missing [gcp_service_account] in Streamlit Secrets"
        creds_dict = dict(st.secrets["gcp_service_account"])
        if "private_key" in creds_dict:
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
        credentials = service_account.Credentials.from_service_account_info(creds_dict)
        proj_id = creds_dict.get("project_id", "cdss-icu")
        client = bigquery.Client(credentials=credentials, project=proj_id)
        return client, None
    except Exception as e:
        return None, str(e)


def get_bq_table():
    try:
        if "bigquery" in st.secrets:
            cfg = st.secrets["bigquery"]
            return f"{cfg.get('project_id', 'cdss-icu')}.{cfg.get('dataset', 'cdss_icu')}.{cfg.get('table', 'patient_records')}"
        elif "gcp_service_account" in st.secrets:
            proj_id = st.secrets["gcp_service_account"].get("project_id", "cdss-icu")
            return f"{proj_id}.cdss_icu.patient_records"
        retu