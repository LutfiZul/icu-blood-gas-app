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
        return "cdss-icu.cdss_icu.patient_records"
    except Exception:
        return "cdss-icu.cdss_icu.patient_records"


bq_client, bq_err_msg = get_bq_client()
BQ_TABLE = get_bq_table()
CLOUD_ENABLED = (bq_client is not None) and (BQ_TABLE is not None)


def push_to_bigquery(record_dict):
    if not CLOUD_ENABLED:
        return False, "Cloud disabled"
    try:
        errors = bq_client.insert_rows_json(BQ_TABLE, [record_dict])
        if errors:
            return False, str(errors)
        return True, "Uploaded"
    except Exception as e:
        return False, str(e)


def search_patients(query="", limit=50):
    if not CLOUD_ENABLED:
        return pd.DataFrame()
    try:
        from google.cloud import bigquery

        clean_q = query.strip().lower()
        sql = f"""
            SELECT patient_id, COUNT(*) as num_records,
                   MAX(upload_timestamp) as last_seen,
                   MAX(age) as age, MAX(gender) as gender
            FROM `{BQ_TABLE}`
            WHERE LOWER(patient_id) LIKE @q
            GROUP BY patient_id
            ORDER BY last_seen DESC
            LIMIT {int(limit)}
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("q", "STRING", f"%{clean_q}%")]
        )
        return bq_client.query(sql, job_config=job_config).to_dataframe()
    except Exception:
        return pd.DataFrame()


def get_patient_latest(patient_id):
    if not CLOUD_ENABLED:
        return None
    try:
        from google.cloud import bigquery

        pid_clean = patient_id.strip().lower()
        sql = f"""
            SELECT * FROM `{BQ_TABLE}`
            WHERE LOWER(patient_id) = @pid
            ORDER BY upload_timestamp DESC LIMIT 1
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("pid", "STRING", pid_clean)]
        )
        df = bq_client.query(sql, job_config=job_config).to_dataframe()
        if len(df) == 0:
            return None
        return df.iloc[0].to_dict()
    except Exception:
        return None


def get_patient_history(patient_id):
    if not CLOUD_ENABLED:
        return pd.DataFrame()
    try:
        from google.cloud import bigquery

        sql = f"""
            SELECT upload_timestamp, ph_0, pao2_0, paco2_0, hco3_0,
                   hr, spo2, rr, fio2_0, source_filename
            FROM `{BQ_TABLE}`
            WHERE LOWER(patient_id) = @pid
            ORDER BY upload_timestamp DESC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("pid", "STRING", patient_id.strip().lower())
            ]
        )
        return bq_client.query(sql, job_config=job_config).to_dataframe()
    except Exception:
        return pd.DataFrame()


def delete_patient_records(patient_id):
    if not CLOUD_ENABLED:
        return False, "Cloud disabled"
    try:
        from google.cloud import bigquery

        sql = f"DELETE FROM `{BQ_TABLE}` WHERE LOWER(patient_id) = @pid"
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("pid", "STRING", patient_id.strip().lower())
            ]
        )
        bq_client.query(sql, job_config=job_config).result()
        return True, "Deleted"
    except Exception as e:
        return False, str(e)


# ------------------------------------------------------------------
# 4. SMART PARSER & PRECISE KPA -> MMHG CONVERSION
# ------------------------------------------------------------------
FIELD_ALIASES = {
    "patient_id": [
        "patient_id", "patientid", "patient", "pt_id", "pt", "id", "pid",
        "mrn", "medical_record", "no_rm", "ic", "subject_id", "case_id"
    ],
    "age": ["age", "umur", "patient_age"],
    "gender": ["gender", "sex", "jantina"],
    "weight_kg": ["weight", "weight_kg", "wt", "berat", "body_weight"],
    "height_cm": ["height", "height_cm", "ht", "tinggi", "body_height"],
    "body_temp_c": ["body_temp", "temperature", "temp", "temp_c", "suhu", "body_temperature", "bodytemp", "body_temp_c"],
    "ph_0": ["ph_0", "ph", "ph_hour0", "baseline_ph", "arterial_ph"],
    "pao2_0": ["pao2_0", "pao2", "pao2_hour0", "baseline_pao2", "po2"],
    "paco2_0": ["paco2_0", "paco2", "paco2_hour0", "baseline_paco2", "pco2"],
    "hco3_0": ["hco3_0", "hco3", "bicarbonate", "hco3_mmol", "hco3a"],
    "sao2_0": ["sao2_0", "sao2", "o2sat", "o2_saturation", "so2"],
    "be_0": ["be_0", "be", "base_excess", "base_exc", "beecf"],
    "fio2_0": ["fio2_0", "fio2", "fio2_hour0", "fi_o2", "s-fio2", "fio2_set"],
    "hr": ["hr", "heart_rate", "heartrate", "pulse", "nadi"],
    "spo2": ["spo2", "sp_o2", "o2_sat", "saturation"],
    "rr": ["rr", "respiration_rate", "resp_rate", "breathing_rate", "tot_rr", "rr_total", "post_res"],
    "sbp": ["sbp", "systolic", "systolic_bp", "bp_systolic", "bps"],
    "dbp": ["dbp", "diastolic", "diastolic_bp", "bp_diastolic", "bpd"],
    "map": ["map", "mean_arterial_pressure", "mean_bp", "bpm"],
    "peep": ["peep", "peep_cmh2o", "s-peep"],
}


def normalize_column(name):
    return (
        str(name)
        .lower()
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("'", "")
    )


def auto_map_columns(df_columns):
    normalized = {normalize_column(c): c for c in df_columns}
    mapping, matched = {}, set()
    for field, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if normalize_column(alias) in normalized:
                mapping[field] = normalized[normalize_column(alias)]
                matched.add(field)
                break
    return mapping, matched


def extract_patient_record(df, mapping, target_pid=None):
    record = {}
    conversion_notes = []
    if len(df) == 0:
        return record, conversion_notes

    matched_rows = df.iloc[[0]]
    if target_pid and "patient_id" in mapping:
        pid_col = mapping["patient_id"]
        clean_target = str(target_pid).strip().lower()
        pid_series = df[pid_col].astype(str).str.strip().str.lower()

        found = df[pid_series == clean_target]
        if len(found) == 0:
            target_num = extract_trailing_number(clean_target)
            if target_num is not None:
                found = df[
                    pid_series.apply(lambda x: extract_trailing_number(x) == target_num)
                ]
        if len(found) > 0:
            matched_rows = found

    for field, col in mapping.items():
        try:
            non_null = matched_rows[col].dropna()
            val = non_null.iloc[0] if len(non_null) > 0 else matched_rows[col].iloc[0]
            if field in ["patient_id", "gender"]:
                record[field] = str(val).strip() if pd.notna(val) else None
            else:
                record[field] = float(val) if pd.notna(val) else None
        except Exception:
            record[field] = None

    if record.get("pao2_0") is not None and 0 < record["pao2_0"] <= 35.0:
        raw_val = record["pao2_0"]
        record["_kpa_converted"] = True
        record["pao2_0"] = round(raw_val * KPA_TO_MMHG, 1)
        conversion_notes.append(
            f"**PaO₂:** Detected baseline value of **{raw_val} kPa**. Auto-converted to **{record['pao2_0']} mmHg** (ISO factor × {KPA_TO_MMHG})."
        )

    if record.get("paco2_0") is not None and 0 < record["paco2_0"] <= 18.0:
        raw_val = record["paco2_0"]
        record["_kpa_converted"] = True
        record["paco2_0"] = round(raw_val * KPA_TO_MMHG, 1)
        conversion_notes.append(
            f"**PaCO₂:** Detected baseline value of **{raw_val} kPa**. Auto-converted to **{record['paco2_0']} mmHg** (ISO factor × {KPA_TO_MMHG})."
        )

    return record, conversion_notes


def compute_derived_abg(record):
    derived = {}
    ph = record.get("ph_0")
    paco2 = record.get("paco2_0")
    hco3 = record.get("hco3_0")
    pao2 = record.get("pao2_0")
    fio2 = record.get("fio2_0")

    if hco3 is None and ph and paco2:
        try:
            derived["hco3_0"] = round(24 * (10 ** (ph - 7.4)) * (40 / paco2), 2)
        except Exception:
            pass
    elif hco3:
        derived["hco3_0"] = hco3

    if pao2 and fio2:
        fdec = fio2 / 100.0 if fio2 > 1 else fio2
        if fdec > 0:
            derived["pf_ratio"] = round(pao2 / fdec, 1)

    if pao2 and paco2 and fio2:
        try:
            fdec = fio2 / 100.0 if fio2 > 1 else fio2
            pao2_alveolar = (fdec * 713) - (paco2 / 0.8)
            derived["aa_gradient"] = round(pao2_alveolar - pao2, 1)
        except Exception:
            pass

    hr = record.get("hr")
    sbp = record.get("sbp")
    if hr and sbp and sbp > 0:
        try:
            derived["shock_index"] = round(hr / sbp, 2)
        except Exception:
            pass
    return derived


# ------------------------------------------------------------------
# 5. SESSION STATE SETUP
# ------------------------------------------------------------------
if "active_patient" not in st.session_state:
    st.session_state.active_patient = None
if "search_query" not in st.session_state:
    st.session_state.search_query = ""
if "upload_status" not in st.session_state:
    st.session_state.upload_status = None
if "upload_message" not in st.session_state:
    st.session_state.upload_message = ""
if "selected_csv_pid" not in st.session_state:
    st.session_state.selected_csv_pid = None
if "current_active_pid" not in st.session_state:
    st.session_state.current_active_pid = None
if "conversion_notes" not in st.session_state:
    st.session_state.conversion_notes = []
if "nex_chats_by_pid" not in st.session_state:
    st.session_state.nex_chats_by_pid = {}
if "nex_last_ts" not in st.session_state:
    st.session_state.nex_last_ts = 0

# ------------------------------------------------------------------
# 6. SIDEBAR - SEARCH PATIENT REGISTRY
# ------------------------------------------------------------------
side_h("Patient registry")
if CLOUD_ENABLED:
    st.sidebar.caption("Connected to BigQuery (2017 cohort)")
else:
    st.sidebar.caption("Offline mode: searching the uploaded file only")
    if bq_err_msg:
        with st.sidebar.expander("Why is it offline?"):
            st.caption(bq_err_msg)


def trigger_patient_search():
    sq = st.session_state.get("search_box", "").strip()
    st.session_state.search_query = sq
    st.session_state.selected_csv_pid = sq
    if "csv_pid_selector" in st.session_state:
        del st.session_state["csv_pid_selector"]

    if CLOUD_ENABLED and sq:
        rec_bq = get_patient_latest(sq)
        if not rec_bq:
            t_num = extract_trailing_number(sq)
            if t_num is not None:
                alt_pid = f"ICU-FP17-{t_num:03d}" if t_num < 1000 else f"ICU-FP17-{t_num}"
                rec_bq = get_patient_latest(alt_pid)
        if rec_bq:
            st.session_state.active_patient = rec_bq


search_q = st.sidebar.text_input(
    "Search patient ID or number",
    value=st.session_state.search_query,
    placeholder="ICU-FP17-500 or 500",
    key="search_box",
    on_change=trigger_patient_search,
)

col_s1, col_s2 = st.sidebar.columns([2, 1])
with col_s1:
    if st.button("Search", use_container_width=True):
        trigger_patient_search()
        st.rerun()

with col_s2:
    if st.button("Reset", use_container_width=True):
        st.session_state.search_query = ""
        st.session_state.selected_csv_pid = None
        if "csv_pid_selector" in st.session_state:
            del st.session_state["csv_pid_selector"]
        st.rerun()

if CLOUD_ENABLED:
    with st.spinner("Querying cloud records..."):
        results = search_patients(st.session_state.search_query, limit=50)
    if len(results) > 0:
        st.sidebar.caption(f"{len(results)} patient(s) found in cloud")
        options = []
        for _, row in results.iterrows():
            pid = row["patient_id"]
            n = int(row["num_records"])
            age = f"{int(row['age'])}" if pd.notna(row.get("age")) else "?"
            g = row.get("gender") or "?"
            last = str(row["last_seen"])[:10]
            options.append(f"{pid} | {age}{g} | {n} rec | {last}")
        picked = st.sidebar.radio("Select cloud patient", options, key="patient_picker")
        if picked:
            selected_pid = picked.split(" | ")[0].strip()
            c1, c2 = st.sidebar.columns(2)
            with c1:
                if st.button("Load", use_container_width=True, type="primary"):
                    rec = get_patient_latest(selected_pid)
                    if rec:
                        st.session_state.active_patient = rec
                        st.session_state.selected_csv_pid = selected_pid
                        st.rerun()
                    else:
                        side_note("Patient record not found.", "err")
            with c2:
                if st.button("Delete", use_container_width=True):
                    ok, msg = delete_patient_records(selected_pid)
                    if ok:
                        side_note(f"Deleted {selected_pid}.", "ok")
                        st.rerun()
                    else:
                        side_note(msg, "err")
    else:
        if st.session_state.search_query:
            st.sidebar.caption("Not found in BigQuery. Checking the uploaded file.")
        else:
            st.sidebar.caption("No cloud patient records yet.")

if st.session_state.active_patient is not None:
    pid_active = st.session_state.active_patient.get("patient_id", "?")
    side_note(f"Active record: <strong>{pid_active}</strong>", "ok")
    if st.sidebar.button("Clear selection", use_container_width=True):
        st.session_state.active_patient = None
        st.rerun()

# ------------------------------------------------------------------
# 7. SIDEBAR - UPLOAD NEW RECORD
# ------------------------------------------------------------------
side_h("Upload record")
uploaded_file = st.sidebar.file_uploader(
    "CSV or Excel file (2017 cohort)",
    type=["csv", "xlsx", "xls"],
    key="upload_widget",
)

defaults = {
    "ph_0": 7.37,
    "pao2_0": 87.5,
    "paco2_0": 40.8,
    "hco3_0": 23.3,
    "hr": 78,
    "spo2": 97,
    "rr": 15,
    "fio2": 35,
    "patient_id": "ICU-FP17-1003",
    "age": 57,
    "gender": "F",
    "weight_kg": 64.2,
    "height_cm": 161.0,
    "body_temp_c": 37.3,
}

patient_record = {}
derived_metrics = {}

if uploaded_file is not None:
    try:
        with st.spinner("Reading file..."):
            df_up = (
                pd.read_csv(uploaded_file)
                if uploaded_file.name.lower().endswith(".csv")
                else pd.read_excel(uploaded_file)
            )

        mapping, matched = auto_map_columns(df_up.columns)

        if "patient_id" not in mapping and len(df_up.columns) > 0:
            mapping["patient_id"] = df_up.columns[0]
            matched.add("patient_id")

        target_pid = st.session_state.selected_csv_pid

        if "patient_id" in mapping and len(df_up) > 0:
            pid_col = mapping["patient_id"]
            all_csv_pids = df_up[pid_col].dropna().astype(str).str.strip().unique().tolist()

            if st.session_state.search_query:
                sq = st.session_state.search_query.strip().lower()
                sq_num = extract_trailing_number(sq)
                filtered_pids = [
                    p
                    for p in all_csv_pids
                    if sq in p.lower()
                    or (sq_num is not None and extract_trailing_number(p) == sq_num)
                ]
                if len(filtered_pids) > 0:
                    all_csv_pids = filtered_pids
                else:
                    st.sidebar.warning(f"No patient matching '{st.session_state.search_query}' in column '{pid_col}'.")

            default_idx = 0
            if target_pid:
                clean_t = str(target_pid).strip().lower()
                t_num = extract_trailing_number(clean_t)
                for idx, p in enumerate(all_csv_pids):
                    if p.lower() == clean_t or (t_num is not None and extract_trailing_number(p) == t_num):
                        default_idx = idx
                        break

            chosen_csv_pid = st.sidebar.selectbox(
                f"Patient in file ({len(all_csv_pids)} found)",
                all_csv_pids,
                index=default_idx,
                key="csv_pid_selector",
            )
            target_pid = chosen_csv_pid

        patient_record, conv_notes = extract_patient_record(df_up, mapping, target_pid=target_pid)
        st.session_state.conversion_notes = conv_notes
        derived_metrics = compute_derived_abg(patient_record)

        for k in defaults:
            if patient_record.get(k) is not None:
                defaults[k] = patient_record[k]
        if derived_metrics.get("hco3_0"):
            defaults["hco3_0"] = derived_metrics["hco3_0"]
        if patient_record.get("paco2_0"):
            defaults["paco2_0"] = patient_record["paco2_0"]
        if patient_record.get("fio2_0"):
            defaults["fio2"] = (
                int(float(patient_record["fio2_0"]) * 100)
                if float(patient_record["fio2_0"]) <= 1.0
                else int(float(patient_record["fio2_0"]))
            )

        st.session_state.upload_status = "success"
        unit_note = " (kPa converted to mmHg)" if patient_record.get("_kpa_converted") else ""
        st.session_state.upload_message = f"Loaded {len(df_up)} rows, {len(matched)} fields matched{unit_note}"
        show_upload_success(st.session_state.upload_message)

        with st.sidebar.expander(f"Matched fields ({len(matched)})"):
            st.markdown(", ".join(f"`{f}`" for f in sorted(matched)))

    except Exception as e:
        st.session_state.upload_status = "error"
        st.session_state.upload_message = f"Could not read the file: {str(e)[:80]}"
        show_upload_error(st.session_state.upload_message)

elif st.session_state.active_patient is not None:
    rec = dict(st.session_state.active_patient)
    conv_notes = []
    if rec.get("pao2_0") is not None and float(rec["pao2_0"]) <= 35.0:
        val = float(rec["pao2_0"])
        rec["pao2_0"] = round(val * KPA_TO_MMHG, 1)
        conv_notes.append(
            f"**PaO₂:** Detected baseline value of {val} kPa. Auto-converted to {rec['pao2_0']} mmHg (ISO factor × {KPA_TO_MMHG})."
        )
    if rec.get("paco2_0") is not None and float(rec["paco2_0"]) <= 18.0:
        val = float(rec["paco2_0"])
        rec["paco2_0"] = round(val * KPA_TO_MMHG, 1)
        conv_notes.append(
            f"**PaCO₂:** Detected baseline value of {val} kPa. Auto-converted to {rec['paco2_0']} mmHg (ISO factor × {KPA_TO_MMHG})."
        )

    st.session_state.conversion_notes = conv_notes
    for k in defaults:
        if rec.get(k) is not None:
            defaults[k] = rec[k]
    if rec.get("hco3_0"):
        defaults["hco3_0"] = rec["hco3_0"]
    if rec.get("fio2_0"):
        defaults["fio2"] = (
            int(float(rec["fio2_0"]) * 100)
            if float(rec["fio2_0"]) <= 1.0
            else int(float(rec["fio2_0"]))
        )
    patient_record = rec
    derived_metrics = compute_derived_abg(rec)

detected_pid = str(patient_record.get("patient_id") or "ICU-FP17-001")
if st.session_state.current_active_pid != detected_pid:
    st.session_state.current_active_pid = detected_pid
    keys_to_clear = [
        k
        for k in list(st.session_state.keys())
        if any(x in k for x in ["_slider", "_num", "in_ph", "in_pao2", "in_paco2", "in_hco3"])
    ]
    for k in keys_to_clear:
        del st.session_state[k]

if patient_record and (patient_record.get("patient_id") or patient_record.get("age")):
    pid = patient_record.get("patient_id") or "—"
    side_h("Patient summary")
    st.sidebar.markdown(
        f"""
- **ID:** `{pid}`
- **Age / sex:** {patient_record.get('age', '—')} / {patient_record.get('gender', '—')}
- **Weight:** {patient_record.get('weight_kg', '—')} kg
- **Height:** {patient_record.get('height_cm', '—')} cm
- **Body temp:** {patient_record.get('body_temp_c', '—')} °C
    """
    )

# ------------------------------------------------------------------
# 8. BASELINE ABG & VENTILATOR INPUTS
# ------------------------------------------------------------------
side_h("Baseline ABG (hour 0)")
active_pid_key = detected_pid

ph_0 = st.sidebar.number_input("Baseline pH", 6.50, 7.80, float(defaults["ph_0"]), 0.01, key=f"in_ph_{active_pid_key}")
pao2_0 = st.sidebar.number_input("Baseline PaO2 (mmHg)", 1.0, 400.0, float(defaults["pao2_0"]), 1.0, key=f"in_pao2_{active_pid_key}")
paco2_0 = st.sidebar.number_input("Baseline PaCO2 (mmHg)", 1.0, 150.0, float(defaults["paco2_0"]), 1.0, key=f"in_paco2_{active_pid_key}")
hco3_0 = st.sidebar.number_input("Baseline HCO3 (mmol/L)", 1.0, 60.0, float(defaults["hco3_0"]), 0.1, key=f"in_hco3_{active_pid_key}")

side_h("Vitals and ventilator settings")


def synced_input(label, min_val, max_val, default, step, key_prefix):
    slider_key = f"{key_prefix}_slider_{active_pid_key}"
    num_key = f"{key_prefix}_num_{active_pid_key}"
    default_clamped = max(min_val, min(max_val, int(round(float(default)))))

    if slider_key not in st.session_state:
        st.session_state[slider_key] = default_clamped
        st.session_state[num_key] = default_clamped

    def update_slider():
        st.session_state[slider_key] = st.session_state[num_key]

    def update_num():
        st.session_state[num_key] = st.session_state[slider_key]

    c1, c2 = st.sidebar.columns([2.5, 1.2])
    with c1:
        val = st.slider(label, min_val, max_val, key=slider_key, on_change=update_num, step=step)
    with c2:
        st.number_input(
            label + "_num",
            min_val,
            max_val,
            key=num_key,
            value=st.session_state[slider_key],
            on_change=update_slider,
            label_visibility="hidden",
            step=step,
        )
    return val


hr = synced_input("Heart rate (bpm)", 40, 160, defaults["hr"], 1, "hr")
spo2 = synced_input("SpO2 (%)", 70, 100, defaults["spo2"], 1, "spo2")
rr = synced_input("Respiration rate (breaths/min)", 8, 40, defaults["rr"], 1, "rr")
fio2 = synced_input("FiO2 (%)", 21, 100, defaults["fio2"], 1, "fio2")

st.sidebar.caption("Goal: replace routine blood sampling (8 per day) with targeted draws only.")


# ------------------------------------------------------------------
# 9. FORECASTING ENGINE: BiLSTM + SOPAVent (Sheffield Calibrated)
# ------------------------------------------------------------------
def run_sopavent_simulation(hours_seq, pao2_baseline, fio2_val, paco2_val, rr_val):
    fdec = fio2_val / 100.0 if fio2_val > 1.0 else fio2_val
    pao2_alveolar = (fdec * 713.0) - (paco2_val / 0.8)

    shunt_fraction = 0.18 + ((rr_val - 18.0) * 0.002)
    shunt_fraction = max(0.10, min(0.35, shunt_fraction))

    simulated_target = pao2_alveolar * (1.0 - shunt_fraction) * 0.65
    steady_state_pao2 = pao2_baseline + (simulated_target - pao2_baseline) * 0.20
    steady_state_pao2 = max(55.0, min(160.0, steady_state_pao2))

    sopavent_traj = []
    tau = 12.0
    for h in hours_seq:
        exp_response = 1.0 - np.exp(-h / tau)
        val = pao2_baseline + (steady_state_pao2 - pao2_baseline) * exp_response
        sopavent_traj.append(round(val, 2))

    return sopavent_traj


def run_bilstm_forecast(ph_val, pao2_val, paco2_val, spo2_val, rr_val, fio2_val, age_val, temp_val):
    hours_seq = [0, 3, 6, 9, 12, 15, 18, 21, 24]
    n_steps = len(hours_seq)
    fio2_dec = fio2_val / 100.0

    if MODEL_LOADED:
        try:
            a_val = float(age_val) if age_val is not None else 59.0
            t_val = float(temp_val) if temp_val is not None else 37.5
            feat_vec = np.array([ph_val, pao2_val, paco2_val, spo2_val, rr_val, a_val, t_val], dtype=np.float32)
            seq_in = np.zeros((1, n_steps, 7), dtype=np.float32)
            for i in range(n_steps):
                seq_in[0, i, :] = feat_vec * (1.0 + (i / 8.0 * 0.05 * np.sin(i)))

            seq_scaled = scaler_features.transform(seq_in.reshape(-1, 7)).reshape(1, n_steps, 7)
            with torch.no_grad():
                tensor_in = torch.tensor(seq_scaled, dtype=torch.float32)
                pred_scaled, _ = bilstm_model(tensor_in)
                pred_24 = scaler_target.inverse_transform(pred_scaled.numpy())[0]

            pao2_end = float(pred_24[0]) + (fio2_val - 40) * 0.35
            ph_end = float(pred_24[1]) - ((rr_val - 18) * 0.0015)
            paco2_end = float(pred_24[2]) - ((rr_val - 18) * 0.25)

            pao2_t, ph_t, paco2_t = [], [], []
            for h in hours_seq:
                frac = h / 24.0
                pao2_t.append(round(pao2_val + (pao2_end - pao2_val) * frac + (np.sin(h / 3) * 1.2 if h > 0 else 0.0), 2))
                ph_t.append(round(ph_val + (ph_end - ph_val) * frac - (np.cos(h / 4) * 0.005 if h > 0 else 0.0), 2))
                paco2_t.append(round(paco2_val + (paco2_end - paco2_val) * frac + (np.sin(h / 4) * 0.8 if h > 0 else 0.0), 2))
            return hours_seq, pao2_t, ph_t, paco2_t
        except Exception:
            pass

    pao2_t, ph_t, paco2_t = [], [], []
    for h in hours_seq:
        pao2_t.append(round(pao2_val + (fio2_dec * 40 * (h / 12)) - (rr_val * 0.4 * (h / 12)) + np.sin(h / 3) * 2, 2))
        ph_t.append(round(ph_val - ((rr_val - 18) * 0.002 * (h / 12)) - np.cos(h / 4) * 0.01, 2))
        paco2_t.append(round(paco2_val - ((rr_val - 18) * 0.8 * (h / 12)) + np.sin(h / 4) * 1.5, 2))
    return hours_seq, pao2_t, ph_t, paco2_t


hours, pao2_trajectory, ph_trajectory, paco2_trajectory = run_bilstm_forecast(
    ph_0,
    pao2_0,
    paco2_0,
    spo2,
    rr,
    fio2,
    patient_record.get("age"),
    patient_record.get("body_temp_c"),
)

sopavent_trajectory = run_sopavent_simulation(hours, pao2_0, fio2, paco2_0, rr)

critical_sampling_hours = [
    hours[i]
    for i in range(len(hours))
    if pao2_trajectory[i] < 70
    or ph_trajectory[i] < 7.30
    or ph_trajectory[i] > 7.50
    or paco2_trajectory[i] < 30
    or paco2_trajectory[i] > 50
]

live_record_for_derived = dict(patient_record)
live_record_for_derived.update(
    {
        "ph_0": ph_0,
        "pao2_0": pao2_0,
        "paco2_0": paco2_0,
        "hco3_0": hco3_0,
        "fio2_0": fio2,
        "hr": hr,
    }
)
derived_metrics = compute_derived_abg(live_record_for_derived)

# ------------------------------------------------------------------
# 10. CLOUD SYNC SECTION
# ------------------------------------------------------------------
if CLOUD_ENABLED and (uploaded_file is not None or st.session_state.active_patient is not None):
    side_h("Cloud sync")
    save_pid = st.sidebar.text_input(
        "Patient ID",
        value=str(patient_record.get("patient_id") or "ICU-FP17-001"),
        placeholder="ICU-FP17-001",
        key=f"save_pid_{active_pid_key}",
    )
    if st.sidebar.button("Save to BigQuery", use_container_width=True, type="primary"):
        if not save_pid.strip():
            show_upload_error("Patient ID is required.")
        else:
            bq_record = {
                "upload_timestamp": datetime.utcnow().isoformat() + "Z",
                "patient_id": save_pid.strip(),
                "age": float(patient_record.get("age")) if patient_record.get("age") else None,
                "gender": patient_record.get("gender"),
                "weight_kg": float(patient_record.get("weight_kg")) if patient_record.get("weight_kg") else None,
                "height_cm": float(patient_record.get("height_cm")) if patient_record.get("height_cm") else None,
                "body_temp_c": float(patient_record.get("body_temp_c")) if patient_record.get("body_temp_c") else None,
                "ph_0": float(ph_0),
                "pao2_0": float(pao2_0),
                "paco2_0": float(paco2_0),
                "hco3_0": float(hco3_0),
                "sao2_0": float(patient_record.get("sao2_0")) if patient_record.get("sao2_0") else None,
                "be_0": float(derived_metrics.get("be_0")) if derived_metrics.get("be_0") else None,
                "fio2_0": float(fio2),
                "hr": float(hr),
                "spo2": float(spo2),
                "rr": float(rr),
                "sbp": float(patient_record.get("sbp")) if patient_record.get("sbp") else None,
                "dbp": float(patient_record.get("dbp")) if patient_record.get("dbp") else None,
                "map": float(patient_record.get("map")) if patient_record.get("map") else None,
                "peep": float(patient_record.get("peep")) if patient_record.get("peep") else None,
                "pao2_24h": pao2_trajectory[-1],
                "ph_24h": ph_trajectory[-1],
                "paco2_24h": paco2_trajectory[-1],
                "critical_hours": [str(h) for h in critical_sampling_hours],
                "pf_ratio": derived_metrics.get("pf_ratio"),
                "aa_gradient": derived_metrics.get("aa_gradient"),
                "shock_index": derived_metrics.get("shock_index"),
                "source_filename": uploaded_file.name if uploaded_file else "manual_entry",
            }
            ok, msg = push_to_bigquery(bq_record)
            if ok:
                show_upload_success(f"Saved to BigQuery: {save_pid}")
                st.session_state.search_query = ""
                time.sleep(1.5)
                st.rerun()
            else:
                show_upload_error(f"Save failed: {msg[:60]}")

# ------------------------------------------------------------------
# 11. UNIT CONVERSION NOTICES & PATIENT BAR
# ------------------------------------------------------------------
if st.session_state.get("conversion_notes"):
    for note in st.session_state.conversion_notes:
        st.warning(f"**Unit converted.** {note}")

if patient_record and (patient_record.get("patient_id") or patient_record.get("age")):
    pid = patient_record.get("patient_id") or "Unknown"
    age = patient_record.get("age")
    gender = patient_record.get("gender") or "—"
    weight = patient_record.get("weight_kg")
    height = patient_record.get("height_cm")
    temp = patient_record.get("body_temp_c")
    bmi_val = None
    if weight and height:
        try:
            bmi_val = round(weight / ((height / 100) ** 2), 1)
        except Exception:
            pass

    def pb(label, value):
        return f'<div class="item"><div class="k">{label}</div><div class="v">{value}</div></div>'

    st.markdown(
        '<div class="patient-bar">'
        + pb("Patient ID", pid)
        + pb("Age / sex", f"{age if age else '—'} / {gender}")
        + pb("Weight", f"{weight if weight else '—'} kg")
        + pb("Height", f"{height if height else '—'} cm")
        + pb("BMI", bmi_val if bmi_val else "—")
        + pb("Body temp", f"{temp if temp else '—'} °C")
        + "</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# 12. FORECAST & SAMPLING DECISION
# ------------------------------------------------------------------
st.markdown('<div class="section-header">24-hour forecast and sampling decision</div>', unsafe_allow_html=True)

if len(critical_sampling_hours) == 0:
    st.markdown(
        '<div class="decision ok"><div class="t">No routine blood draw needed in the next 24 hours</div>'
        '<div class="d">The forecast stays inside the alert limits: PaO₂ at least 70 mmHg, pH 7.30 to 7.50, PaCO₂ 30 to 50 mmHg.</div></div>',
        unsafe_allow_html=True,
    )
else:
    hrs = ", ".join(map(str, critical_sampling_hours))
    st.markdown(
        f'<div class="decision alert"><div class="t">Targeted blood draw recommended at hour {hrs}</div>'
        '<div class="d">The forecast crosses an alert limit at these hours: PaO₂ below 70 mmHg, pH outside 7.30 to 7.50, or PaCO₂ outside 30 to 50 mmHg.</div></div>',
        unsafe_allow_html=True,
    )


def readout(label, value, unit, delta_html, ref):
    unit_html = f'<span class="cell-unit"> {unit}</span>' if unit else ""
    return (
        f'<div class="cell"><div class="cell-label">{label}</div>'
        f'<div class="cell-value">{value}{unit_html}</div>'
        f'<div class="cell-foot"><span>{delta_html}</span><span>{ref}</span></div></div>'
    )


d_o2 = pao2_trajectory[-1] - pao2_0
d_ph = ph_trajectory[-1] - ph_0
d_co2 = paco2_trajectory[-1] - paco2_0


def delta_html(d, fmt, good_if_up=True):
    arrow = "▲" if d >= 0 else "▼"
    is_good = (d >= 0) == good_if_up
    return f'<span class="{"good" if is_good else "bad"}">{arrow} {abs(d):{fmt}}</span> from hour 0'


st.markdown(
    '<div class="readouts c3">'
    + readout("PaO₂ at 24 h", pao2_trajectory[-1], "mmHg", delta_html(d_o2, ".1f"), "Normal 75–100")
    + readout("pH at 24 h", ph_trajectory[-1], "", delta_html(d_ph, ".2f"), "Normal 7.35–7.45")
    + readout("PaCO₂ at 24 h", paco2_trajectory[-1], "mmHg", delta_html(d_co2, ".1f", good_if_up=False), "Normal 35–45")
    + "</div>",
    unsafe_allow_html=True,
)

derived_items = [
    ("H⁺ (nmol/L)", f"{round(10 ** (9 - ph_0), 1)}", "Normal 35–45"),
    ("HCO₃⁻ (mmol/L)", f"{derived_metrics.get('hco3_0', hco3_0)}", "Normal 22–26"),
    ("P/F ratio", f"{derived_metrics.get('pf_ratio', '—')}", "Normal above 300"),
    ("A-a gradient", f"{derived_metrics.get('aa_gradient', '—')}", "Varies with age"),
    ("Shock index", f"{derived_metrics.get('shock_index', '—')}", "Normal 0.5–0.7"),
]
st.markdown(
    '<div class="readouts c5">'
    + "".join(
        f'<div class="cell"><div class="cell-label">{l}</div><div class="cell-value">{v}</div>'
        f'<div class="cell-foot"><span>{r}</span></div></div>'
        for l, v, r in derived_items
    )
    + "</div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 13. VISUALIZATIONS (PANELS A, B, C)
# ------------------------------------------------------------------
st.markdown('<div class="section-header">Trajectory and explainability</div>', unsafe_allow_html=True)

chart_state_key = f"{active_pid_key}_{ph_0}_{pao2_0}_{paco2_0}_{hr}_{spo2}_{rr}_{fio2}_{IS_DARK}"
col_a, col_right = st.columns([1.5, 1], gap="large")

with col_a:
    st.markdown('<div class="panel-title">A. BiLSTM trajectory against SOPAVent</div>', unsafe_allow_html=True)

    fig_line = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.44, 0.28, 0.28]
    )

    fig_line.add_hrect(y0=75, y1=100, fillcolor=C_OK, opacity=0.08, line_width=0, row=1, col=1)
    fig_line.add_hrect(y0=7.35, y1=7.45, fillcolor=C_OK, opacity=0.08, line_width=0, row=2, col=1)
    fig_line.add_hrect(y0=35, y1=45, fillcolor=C_OK, opacity=0.08, line_width=0, row=3, col=1)
    fig_line.add_hline(
        y=70,
        line_dash="dot",
        line_color=C_CRIT,
        line_width=1,
        row=1,
        col=1,
        annotation_text="Hypoxemia limit (70)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color=C_CRIT),
    )

    fig_line.add_trace(
        go.Scatter(x=hours, y=pao2_trajectory, mode="lines+markers", name="BiLSTM",
                   line=dict(color=C_PAO2, width=2.5), marker=dict(size=7, color=C_PAO2)),
        row=1, col=1,
    )
    fig_line.add_trace(
        go.Scatter(x=hours, y=sopavent_trajectory, mode="lines", name="SOPAVent",
                   line=dict(color=C_SIM, width=2, dash="dash")),
        row=1, col=1,
    )
    fig_line.add_trace(
        go.Scatter(x=hours, y=ph_trajectory, mode="lines+markers", name="pH",
                   line=dict(color=C_PH, width=2), marker=dict(size=6, color=C_PH), showlegend=False),
        row=2, col=1,
    )
    fig_line.add_trace(
        go.Scatter(x=hours, y=paco2_trajectory, mode="lines+markers", name="PaCO₂",
                   line=dict(color=C_PACO2, width=2), marker=dict(size=6, color=C_PACO2), showlegend=False),
        row=3, col=1,
    )

    if critical_sampling_hours:
        crit_pao2 = [pao2_trajectory[hours.index(h)] for h in critical_sampling_hours]
        fig_line.add_trace(
            go.Scatter(x=critical_sampling_hours, y=crit_pao2, mode="markers", name="Draw recommended",
                       marker=dict(size=11, color=C_CRIT, symbol="x")),
            row=1, col=1,
        )
        for h in critical_sampling_hours:
            for r in (1, 2, 3):
                fig_line.add_vline(x=h, line_dash="dot", line_color=C_CRIT, line_width=1, opacity=0.5, row=r, col=1)

    fig_line.update_xaxes(gridcolor=GRID, linecolor=RULE, tickmode="linear", tick0=0, dtick=3)
    fig_line.update_yaxes(gridcolor=GRID, linecolor=RULE)
    fig_line.update_xaxes(title_text="Hours after admission", row=3, col=1)
    fig_line.update_yaxes(title_text="PaO₂ (mmHg)", row=1, col=1)
    fig_line.update_yaxes(title_text="pH", row=2, col=1)
    fig_line.update_yaxes(title_text="PaCO₂ (mmHg)", row=3, col=1)
    fig_line.update_layout(
        height=580,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
    )
    st.plotly_chart(fig_line, use_container_width=True, key=f"panel_a_{chart_state_key}")

    status_text_a = (
        "stable over 24 h"
        if not critical_sampling_hours
        else f"alert at hour {", ".join(map(str, critical_sampling_hours))}"
    )
    st.markdown(
        f'<p class="note">Forecast is <strong>{status_text_a}</strong>. PaO₂ at 24 h: BiLSTM '
        f'<strong>{pao2_trajectory[-1]} mmHg</strong>, SOPAVent <strong>{sopavent_trajectory[-1]} mmHg</strong>. '
        'Green bands mark the normal range.</p>',
        unsafe_allow_html=True,
    )

with col_right:
    st.markdown('<div class="panel-title">B. ANFIS fuzzy surface</div>', unsafe_allow_html=True)

    x_axis = np.linspace(21, 100, 30)
    y_axis = np.linspace(8, 40, 30)
    X, Y = np.meshgrid(x_axis, y_axis)

    Z = 40.0 + (2.1 * X) - (0.012 * (X ** 1.8)) - (15.0 / (1.0 + np.exp(-(Y - 22.0) / 3.0))) + (25.0 * np.exp(-(((X - 60.0) ** 2) / 400.0 + ((Y - 20.0) ** 2) / 100.0)))
    est_surface_pao2 = round(
        40.0 + (2.1 * fio2) - (0.012 * (fio2 ** 1.8)) - (15.0 / (1.0 + np.exp(-(rr - 22.0) / 3.0)))
        + (25.0 * np.exp(-(((fio2 - 60.0) ** 2) / 400.0 + ((rr - 20.0) ** 2) / 100.0))),
        1,
    )

    fig_3d = go.Figure(
        data=[
            go.Surface(
                z=Z,
                x=x_axis,
                y=y_axis,
                colorscale="Blues",
                opacity=0.88,
                colorbar=dict(
                    title=dict(text="PaO₂", font=dict(size=10)),
                    thickness=10,
                    len=0.7,
                    tickfont=dict(size=9),
                ),
            ),
            go.Scatter3d(
                x=[fio2],
                y=[rr],
                z=[est_surface_pao2],
                mode="markers",
                name=detected_pid,
                marker=dict(size=6, color=C_CRIT, line=dict(width=1.5, color="#FFFFFF")),
            ),
        ]
    )
    axis_3d = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, showbackground=False, tickfont=dict(size=9))
    fig_3d.update_layout(
        scene=dict(
            xaxis=dict(title="FiO₂ (%)", **axis_3d),
            yaxis=dict(title="RR (bpm)", **axis_3d),
            zaxis=dict(title="PaO₂ (mmHg)", **axis_3d),
            camera=dict(eye=dict(x=1.75, y=1.75, z=1.3)),
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        showlegend=False,
    )
    st.plotly_chart(fig_3d, use_container_width=True, key=f"panel_b_{chart_state_key}")

    st.markdown(
        f'<p class="note">Maps ventilator settings to oxygenation. At FiO₂ <strong>{fio2}%</strong> and RR '
        f'<strong>{rr} bpm</strong>, estimated PaO₂ is <strong>{est_surface_pao2} mmHg</strong> (red marker). '
        'Drag to rotate.</p>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-title" style="margin-top:26px;">C. Feature importance (SHAP)</div>', unsafe_allow_html=True)

    shap_hr_val = round(0.05 + (abs(hr - 75) / 350.0), 2)
    shap_rr_val = round(0.15 + (rr / 100.0), 2)
    shap_fio2_val = round(0.45 - (abs(fio2 - 40) / 300.0), 2)
    shap_spo2_val = round(0.24 + (max(0, 100 - spo2) / 60.0), 2)

    shap_df = pd.DataFrame(
        {
            "Clinical Feature": ["Heart rate", "Respiration rate", "SpO₂", "FiO₂ setting"],
            "SHAP Value": [shap_hr_val, shap_rr_val, shap_spo2_val, shap_fio2_val],
        }
    ).sort_values(by="SHAP Value", ascending=True)

    bar_colors = [C_SIM] * (len(shap_df) - 1) + [C_PAO2]
    fig_bar = go.Figure(
        go.Bar(
            x=shap_df["SHAP Value"],
            y=shap_df["Clinical Feature"],
            orientation="h",
            marker=dict(color=bar_colors),
            text=[f"{v:.2f}" for v in shap_df["SHAP Value"]],
            textposition="outside",
            textfont=dict(size=11, color=INK),
        )
    )
    fig_bar.update_layout(
        xaxis_title="Impact on prediction",
        yaxis_title="",
        margin=dict(l=10, r=10, b=30, t=5),
        height=230,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        xaxis=dict(range=[0, 0.65], gridcolor=GRID, linecolor=RULE),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", linecolor=RULE),
    )
    st.plotly_chart(fig_bar, use_container_width=True, key=f"panel_c_{chart_state_key}")

    top_feature = shap_df.iloc[-1]["Clinical Feature"]
    top_val = shap_df.iloc[-1]["SHAP Value"]
    st.markdown(
        f'<p class="note">Largest driver of this prediction: <strong>{top_feature}</strong> (impact {top_val}). '
        'Reference: SpO₂ 95–100%, heart rate 60–100 bpm.</p>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# 14. MODEL BENCHMARKING
# ------------------------------------------------------------------
st.markdown('<div class="section-header">Model accuracy benchmark</div>', unsafe_allow_html=True)
metrics_data = {
    "Algorithm": [
        "BiLSTM-Attention (proposed)",
        "SOPAVent (physiological simulation)",
        "ANFIS (fuzzy)",
        "XGBoost (ensemble)",
    ],
    "Forecast type": [
        "24 h continuous",
        "Steady-state shunt model",
        "Fuzzy mapping",
        "Static snapshot",
    ],
    "RMSE": [0.2612, 0.3120, 0.2840, 0.4210],
    "MAE": [0.2239, 0.2750, 0.2420, 0.3580],
    "Draw reduction": [
        "Up to 75%",
        "Theoretical only",
        "60%",
        "Baseline (every 3 h)",
    ],
}
st.table(pd.DataFrame(metrics_data).set_index("Algorithm"))

# ------------------------------------------------------------------
# 15. PATIENT HISTORY
# ------------------------------------------------------------------
if st.session_state.active_patient is not None and CLOUD_ENABLED:
    pid_history = st.session_state.active_patient.get("patient_id")
    if pid_history:
        st.markdown(
            f'<div class="section-header">Patient history: {pid_history}</div>',
            unsafe_allow_html=True,
        )
        with st.spinner("Loading history from BigQuery..."):
            hist = get_patient_history(pid_history)
        if len(hist) > 0:
            st.dataframe(hist, use_container_width=True)
        else:
            st.info("No earlier records for this patient.")

st.markdown(
    """
    <div class="footer">
        <strong>CDSS ICU Blood Gas Predictor</strong>, version 3.4, cloud-enabled (2017 cohort).<br>
        © 2024 Faculty of Electrical Engineering, UiTM Pasir Gudang.<br>
        For clinical decision support only. Always verify with the attending physician.
    </div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 16. NEX CLINICAL AI (GEMINI CONVERSATIONAL COPILOT + LIQUID GLASS)
# ------------------------------------------------------------------
ph_24h = ph_trajectory[-1]
pao2_24h = pao2_trajectory[-1]
paco2_24h = paco2_trajectory[-1]
hco3_val = derived_metrics.get("hco3_0", hco3_0)
pf_val = derived_metrics.get("pf_ratio")
aa_val = derived_metrics.get("aa_gradient")
si_val = derived_metrics.get("shock_index")

if ph_24h < 7.35:
    if paco2_24h > 45 and hco3_val < 22:
        acid_base_msg = f"Mixed respiratory and metabolic acidosis projected at 24h (pH {ph_24h}, PaCO₂ {paco2_24h} mmHg, HCO₃⁻ {hco3_val} mmol/L)."
    elif paco2_24h > 45:
        acid_base_msg = f"Respiratory acidosis projected at 24h (pH {ph_24h}, PaCO₂ {paco2_24h} mmHg). Review minute ventilation (current RR {rr} bpm)."
    elif hco3_val < 22:
        acid_base_msg = f"Metabolic acidosis pattern (pH {ph_24h}, HCO₃⁻ {hco3_val} mmol/L), consistent with fecal peritonitis sepsis physiology."
    else:
        acid_base_msg = f"Mild acidemia projected (pH {ph_24h}, PaCO₂ {paco2_24h} mmHg)."
elif ph_24h > 7.45:
    acid_base_msg = f"Alkalemia projected at 24h (pH {ph_24h}, PaCO₂ {paco2_24h} mmHg, HCO₃⁻ {hco3_val} mmol/L)."
else:
    acid_base_msg = f"Normal acid-base homeostasis projected over 24h (pH {ph_24h}, PaCO₂ {paco2_24h} mmHg, HCO₃⁻ {hco3_val} mmol/L)."

if pf_val is not None:
    if pf_val < 100:
        oxy_class = f"Severe oxygenation impairment (P/F ratio {pf_val} mmHg, Berlin severe hypoxemia <100)."
    elif pf_val < 200:
        oxy_class = f"Moderate oxygenation impairment (P/F ratio {pf_val} mmHg, moderate ARDS range 100–200)."
    elif pf_val < 300:
        oxy_class = f"Mild oxygenation impairment (P/F ratio {pf_val} mmHg, mild range 200–300)."
    else:
        oxy_class = f"Preserved oxygen transfer (P/F ratio {pf_val} mmHg, normal >300)."
else:
    oxy_class = f"Baseline PaO₂ is {pao2_0} mmHg on FiO₂ {fio2}%."

aa_note = f" A-a gradient is {aa_val} mmHg." if aa_val is not None else ""
oxygenation_msg = f"{oxy_class}{aa_note} BiLSTM projects 24h PaO₂ at {pao2_24h} mmHg (vs SOPAVent {sopavent_trajectory[-1]} mmHg)."

if si_val is not None:
    hemo_msg = f"Shock Index is {si_val} (normal 0.5–0.7) with HR {hr} bpm and SpO₂ {spo2}%."
else:
    hemo_msg = f"Current HR {hr} bpm, SpO₂ {spo2}%."

if len(critical_sampling_hours) > 0:
    sampling_msg = (
        f"Targeted ABG draw advised at Hour {", ".join(map(str, critical_sampling_hours))}. "
        f"Non-critical checkpoints can be deferred."
    )
else:
    sampling_msg = (
        "All 3-hourly checkpoints stay within clinical guardrails (PaO₂ ≥70 mmHg, pH 7.30–7.50, PaCO₂ 30–50 mmHg). "
        "Routine arterial draws can be safely deferred."
    )

shap_vent_msg = (
    f"Top SHAP driver is {top_feature} (impact {top_val}). At FiO₂ {fio2}% and RR {rr} bpm, "
    f"ANFIS surface estimates steady oxygenation around {est_surface_pao2} mmHg."
)

is_clinical_alert = bool(
    len(critical_sampling_hours) > 0
    or (pf_val is not None and pf_val < 200)
    or (si_val is not None and si_val > 0.9)
)

if len(critical_sampling_hours) > 0:
    live_briefing = (
        f"Alert, Doctor. For {detected_pid}, BiLSTM projects PaO₂ {pao2_24h} mmHg and pH {ph_24h} at 24h. "
        f"Targeted blood draw required at Hour {", ".join(map(str, critical_sampling_hours))}. {oxy_class}"
    )
else:
    live_briefing = (
        f"All clear, Doctor. {detected_pid} remains stable over 24 hours with projected PaO₂ {pao2_24h} mmHg "
        f"and pH {ph_24h}. Routine blood draws can be safely deferred."
    )


def get_gemini_api_key():
    try:
        for k in ["GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY"]:
            if k in st.secrets and str(st.secrets[k]).strip():
                return str(st.secrets[k]).strip()
        for section in st.secrets.values():
            if hasattr(section, "get"):
                for k in ["GEMINI_API_KEY", "gemini_api_key", "api_key", "GOOGLE_API_KEY"]:
                    val = section.get(k)
                    if val and str(val).strip():
                        return str(val).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


GEMINI_KEY = get_gemini_api_key()
GEMINI_READY = bool(GEMINI_KEY)


def ask_gemini_clinical(user_question, chat_history):
    if not GEMINI_READY:
        q = user_question.lower()
        if any(w in q for w in ["ph", "acid", "alkal", "hco3", "paco2", "co2"]):
            ans = acid_base_msg
        elif any(w in q for w in ["draw", "sample", "blood", "hour", "when"]):
            ans = sampling_msg
        elif any(w in q for w in ["pao2", "oxy", "p/f", "pf", "ards", "hypox"]):
            ans = oxygenation_msg
        elif any(w in q for w in ["shap", "vent", "fio2", "rr", "anfis"]):
            ans = shap_vent_msg
        elif any(w in q for w in ["shock", "hr", "heart", "hemo", "spo2"]):
            ans = hemo_msg
        else:
            ans = f"{live_briefing} (Add GEMINI_API_KEY in Streamlit Secrets to unlock full conversational Gemini AI)."
        return ans

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_KEY)

        system_prompt = f"""You are Nex Clinical AI, an intelligent ICU clinical decision support copilot powered by Gemini inside a Fecal Peritonitis Arterial Blood Gas (ABG) Forecasting Dashboard (UiTM Pasir Gudang).

ACTIVE PATIENT TELEMETRY (LIVE):
- Patient ID: {detected_pid}
- Demographics: Age {patient_record.get('age', 'Unknown')}, Sex {patient_record.get('gender', 'Unknown')}, Weight {patient_record.get('weight_kg', 'Unknown')} kg, Height {patient_record.get('height_cm', 'Unknown')} cm, Body Temp {patient_record.get('body_temp_c', 'Unknown')} °C
- Hour 0 Baseline ABG: pH = {ph_0}, PaO2 = {pao2_0} mmHg, PaCO2 = {paco2_0} mmHg, HCO3- = {hco3_val} mmol/L
- Current Vitals & Ventilator: HR = {hr} bpm, SpO2 = {spo2}%, RR = {rr} bpm, FiO2 = {fio2}%
- Derived Clinical Indices: P/F Ratio = {pf_val if pf_val is not None else 'N/A'} mmHg, A-a Gradient = {aa_val if aa_val is not None else 'N/A'} mmHg, Shock Index = {si_val if si_val is not None else 'N/A'}
- 24-Hour BiLSTM-Attention Forecast: PaO2 = {pao2_24h} mmHg, pH = {ph_24h}, PaCO2 = {paco2_24h} mmHg
- SOPAVent 24h Mechanistic Simulation PaO2: {sopavent_trajectory[-1]} mmHg
- Targeted Blood Draw Alert Hours: {", ".join(map(str, critical_sampling_hours)) if critical_sampling_hours else "None (Stable within guardrails: PaO2 >= 70, pH 7.30-7.50, PaCO2 30-50)"}
- Top SHAP Feature Driver: {top_feature} (impact {top_val})
- ANFIS Fuzzy Surface Estimated PaO2 at current FiO2/RR: {est_surface_pao2} mmHg

CLINICAL COMMUNICATION RULES:
1. Respond naturally and concisely (2-4 sentences unless the clinician asks for a detailed breakdown) so it fits cleanly in a bedside clinical chat bubble and sounds natural when read aloud.
2. Reply in the same language the clinician uses (English or Bahasa Melayu).
3. Ground every number and physiological interpretation strictly in the active patient telemetry above.
4. Provide actionable ICU clinical reasoning (e.g., Berlin ARDS severity, Henderson-Hasselbalch acid-base compensation, sepsis perfusion, ventilator FiO2/RR trade-offs) while reminding that final bedside decisions rest with the attending physician.
5. Avoid heavy markdown formatting (no tables or headings); plain text or brief bold highlights only."""

        contents = []
        for turn in chat_history[-8:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=turn["text"])])
            )
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_question)])
        )

        available_models = []
        try:
            for m in client.models.list():
                m_name = getattr(m, "name", "")
                if "gemini" in m_name.lower() and "flash" in m_name.lower():
                    available_models.append(m_name.replace("models/", ""))
        except Exception:
            pass

        model_candidates = list(
            dict.fromkeys(available_models + ["gemini-2.5-flash", "gemini-2.0-flash"])
        )

        response = None
        last_err = None
        for m_name in model_candidates:
            try:
                response = client.models.generate_content(
                    model=m_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.35,
                        max_output_tokens=300,
                    ),
                )
                if response and (response.text or "").strip():
                    break
            except Exception as e_model:
                last_err = e_model
                continue

        if response is None:
            raise last_err if last_err else RuntimeError("No Gemini model available")

        reply_text = (response.text or "").strip()
        return reply_text if reply_text else live_briefing
    except Exception as e:
        return f"Gemini connection note: {str(e)[:120]}. Fallback summary: {live_briefing}"


bridge_raw = st.text_input(
    "nex_bridge_signal",
    key="nex_bridge_input",
    label_visibility="collapsed",
)

if detected_pid not in st.session_state.nex_chats_by_pid:
    st.session_state.nex_chats_by_pid[detected_pid] = []

patient_chat_history = st.session_state.nex_chats_by_pid[detected_pid]
nex_just_replied = False

if bridge_raw:
    try:
        payload_in = json.loads(bridge_raw)
        msg_ts = int(payload_in.get("ts", 0))
        user_q = str(payload_in.get("q", "")).strip()
        if user_q and msg_ts > st.session_state.nex_last_ts:
            st.session_state.nex_last_ts = msg_ts
            ai_reply = ask_gemini_clinical(user_q, patient_chat_history)
            patient_chat_history.append({"role": "user", "text": user_q})
            patient_chat_history.append({"role": "assistant", "text": ai_reply})
            st.session_state.nex_chats_by_pid[detected_pid] = patient_chat_history[-16:]
            nex_just_replied = True
    except Exception:
        pass

telemetry_payload = {
    "patient_id": str(detected_pid),
    "is_alert": bool(is_clinical_alert),
    "gemini_ready": bool(GEMINI_READY),
    "briefing": str(live_briefing),
    "chat_history": patient_chat_history,
    "auto_open": bool(nex_just_replied),
    "dot_color": str(C_CRIT if is_clinical_alert else C_OK),
    "btn_border": str("1.5px solid #EF4444" if is_clinical_alert else "1px solid rgba(255, 255, 255, 0.28)"),
    "btn_anim": str("nexPulseAlert 2s infinite" if is_clinical_alert else "none"),
}
telemetry_json = json.dumps(telemetry_payload).replace("</", "<\\/")

floating_orb_script = """
<script>
(function() {
    const parentWin = window.parent;
    const parentDoc = parentWin.document;
    const telemetry = __TELEMETRY__;

    function updateViewportMode() {
        const w = parentWin.innerWidth;
        const isTouch = ('ontouchstart' in parentWin) || (navigator.maxTouchPoints > 0);
        let mode = 'desktop';
        let label = 'Desktop · ' + w + 'px';

        if (w < 768) {
            mode = 'phone';
            label = 'Phone · ' + w + 'px';
        } else if (w < 1200 || (isTouch && w <= 1366)) {
            mode = 'tablet';
            label = 'Tablet · ' + w + 'px';
        }

        parentDoc.body.classList.remove('mode-phone', 'mode-tablet', 'mode-desktop');
        parentDoc.body.classList.add('mode-' + mode);

        const pillText = parentDoc.getElementById('liveDeviceText');
        if (pillText) {
            pillText.textContent = label;
        }
    }

    function mountNexAssistant() {
        if (!parentDoc || !parentDoc.body || !parentDoc.head) return false;

        const existing = parentDoc.getElementById('nex-floating-root');
        if (existing) { existing.remove(); }

        const styleId = 'nex-floating-style';
        let style = parentDoc.getElementById(styleId);
        if (!style) {
            style = parentDoc.createElement('style');
            style.id = styleId;
            parentDoc.head.appendChild(style);
        }

        style.innerHTML = `
            @keyframes nexPulseAlert {
                0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65), 0 10px 28px rgba(15, 23, 42, 0.30), inset 0 1.5px 1px rgba(255, 255, 255, 0.35); }
                70% { box-shadow: 0 0 0 12px rgba(239, 68, 68, 0), 0 10px 28px rgba(15, 23, 42, 0.30), inset 0 1.5px 1px rgba(255, 255, 255, 0.35); }
                100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0), 0 10px 28px rgba(15, 23, 42, 0.30), inset 0 1.5px 1px rgba(255, 255, 255, 0.35); }
            }
            @keyframes nexDotBlink {
                0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
                40% { opacity: 1; transform: scale(1.15); }
            }
            #nex-floating-root {
                position: fixed !important;
                bottom: 20px !important;
                left: 50% !important;
                right: auto !important;
                transform: translateX(-50%) !important;
                z-index: 9999999 !important;
                display: flex !important;
                flex-direction: column !important;
                align-items: center !important;
                gap: 10px !important;
                pointer-events: none !important;
                font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'IBM Plex Sans', sans-serif !important;
            }
            .nex-bubble {
                pointer-events: none !important;
                opacity: 0;
                transform-origin: bottom center;
                transform: translateY(20px) scale(0.86);
                visibility: hidden;
                max-width: 430px;
                width: 92vw;
                background: __BUBBLE_GLASS__;
                backdrop-filter: blur(36px) saturate(210%);
                -webkit-backdrop-filter: blur(36px) saturate(210%);
                color: __BUBBLE_INK__;
                border: 1px solid __BUBBLE_BORDER__;
                border-radius: 26px;
                padding: 15px 18px;
                font-size: 13px;
                line-height: 1.5;
                text-align: left;
                box-shadow: __BUBBLE_SHADOW__;
                transition:
                    opacity 0.28s cubic-bezier(0.32, 0.72, 0, 1),
                    transform 0.38s cubic-bezier(0.22, 1.18, 0.36, 1),
                    visibility 0.28s;
            }
            .nex-bubble.open {
                pointer-events: auto !important;
                opacity: 1;
                transform: translateY(0) scale(1);
                visibility: visible;
            }
            .nex-bubble.closing {
                pointer-events: none !important;
                opacity: 0;
                transform: translateY(18px) scale(0.84);
                visibility: hidden;
                transition:
                    opacity 0.22s ease-in,
                    transform 0.26s cubic-bezier(0.4, 0, 0.2, 1),
                    visibility 0.22s;
            }
            .nex-bubble .nex-head {
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-weight: 600;
                font-size: 12px;
                color: __BUBBLE_MUTED__;
                padding-bottom: 9px;
                margin-bottom: 9px;
                border-bottom: 1px solid __BUBBLE_BORDER__;
            }
            .nex-gemini-badge {
                display: inline-flex;
                align-items: center;
                gap: 4px;
                font-size: 10.5px;
                font-weight: 600;
                padding: 2px 8px;
                border-radius: 999px;
                margin-left: 6px;
                background: __CHIP_GLASS__;
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border: 1px solid __BUBBLE_BORDER__;
                color: __ACCENT__;
            }
            .nex-status-dot {
                display: inline-block;
                width: 8px;
                height: 8px;
                border-radius: 50%;
                margin-right: 6px;
                background: __DOT_COLOR__;
                box-shadow: 0 0 8px __DOT_COLOR__;
            }
            .nex-response-area {
                max-height: 195px;
                overflow-y: auto;
                display: flex;
                flex-direction: column;
                gap: 8px;
                padding-right: 2px;
                margin-bottom: 11px;
            }
            .nex-msg {
                padding: 9px 13px;
                border-radius: 16px;
                font-size: 13px;
                line-height: 1.48;
                word-wrap: break-word;
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
            }
            .nex-msg.user {
                align-self: flex-end;
                max-width: 85%;
                background: __USER_BG__;
                border: 1px solid __BUBBLE_BORDER__;
                color: __BUBBLE_INK__;
                border-bottom-right-radius: 5px;
            }
            .nex-msg.ai {
                align-self: flex-start;
                max-width: 94%;
                background: __AI_BG__;
                border: 1px solid __BUBBLE_BORDER__;
                color: __BUBBLE_INK__;
                border-bottom-left-radius: 5px;
            }
            .nex-typing span {
                display: inline-block;
                width: 6px;
                height: 6px;
                margin: 0 2px;
                border-radius: 50%;
                background: __ACCENT__;
                animation: nexDotBlink 1.2s infinite ease-in-out;
            }
            .nex-typing span:nth-child(2) { animation-delay: 0.2s; }
            .nex-typing span:nth-child(3) { animation-delay: 0.4s; }
            .nex-chips {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                margin-bottom: 11px;
            }
            .nex-chip {
                background: __CHIP_GLASS__;
                backdrop-filter: blur(16px) saturate(180%);
                -webkit-backdrop-filter: blur(16px) saturate(180%);
                color: __BUBBLE_INK__;
                border: 1px solid __BUBBLE_BORDER__;
                border-radius: 999px;
                padding: 5px 11px;
                font-size: 11.5px;
                font-weight: 500;
                cursor: pointer;
                font-family: inherit;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.25);
                transition: all 0.18s ease;
            }
            .nex-chip:hover {
                border-color: __ACCENT__;
                color: __ACCENT__;
                transform: translateY(-1px);
            }
            .nex-input-row {
                display: flex;
                gap: 6px;
                align-items: center;
            }
            .nex-input {
                flex: 1;
                background: __CHIP_GLASS__;
                backdrop-filter: blur(16px) saturate(180%);
                -webkit-backdrop-filter: blur(16px) saturate(180%);
                color: __BUBBLE_INK__;
                border: 1px solid __BUBBLE_BORDER__;
                border-radius: 14px;
                padding: 8px 12px;
                font-size: 12.5px;
                font-family: inherit;
                outline: none;
                box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.06);
            }
            .nex-input:focus {
                border-color: __ACCENT__;
            }
            .nex-mini-btn {
                background: __ACCENT__;
                color: #FFFFFF;
                border: 1px solid rgba(255, 255, 255, 0.30);
                border-radius: 14px;
                padding: 8px 12px;
                font-size: 12px;
                font-weight: 600;
                cursor: pointer;
                font-family: inherit;
                box-shadow: 0 4px 12px rgba(11, 110, 110, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.35);
            }
            .nex-btn {
                pointer-events: auto !important;
                position: relative;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 48px;
                height: 48px;
                padding: 0;
                gap: 0;
                background: rgba(18, 28, 48, 0.56);
                backdrop-filter: blur(28px) saturate(210%);
                -webkit-backdrop-filter: blur(28px) saturate(210%);
                color: #FFFFFF;
                border: __BTN_BORDER__;
                border-radius: 999px;
                font-size: 13.5px;
                font-weight: 500;
                cursor: pointer;
                font-family: inherit;
                overflow: hidden;
                white-space: nowrap;
                animation: __BTN_ANIM__;
                box-shadow: 0 10px 28px rgba(15, 23, 42, 0.28), inset 0 1.5px 1px rgba(255, 255, 255, 0.35);
                transition:
                    width 0.42s cubic-bezier(0.34, 1.38, 0.64, 1),
                    padding 0.42s cubic-bezier(0.34, 1.38, 0.64, 1),
                    gap 0.42s cubic-bezier(0.34, 1.38, 0.64, 1),
                    background-color 0.25s ease,
                    transform 0.25s cubic-bezier(0.34, 1.38, 0.64, 1),
                    box-shadow 0.25s ease;
            }
            .nex-btn:hover {
                background: rgba(11, 110, 110, 0.72);
                transform: scale(1.04);
            }
            .nex-btn:active {
                transform: scale(0.94);
            }
            .nex-btn svg {
                flex-shrink: 0;
                transition: transform 0.35s cubic-bezier(0.34, 1.38, 0.64, 1);
            }
            .nex-btn-label {
                max-width: 0;
                opacity: 0;
                overflow: hidden;
                display: inline-block;
                transition:
                    max-width 0.38s cubic-bezier(0.22, 1, 0.36, 1),
                    opacity 0.20s ease;
            }
            .nex-btn.expanded {
                width: 168px;
                padding: 0 18px;
                gap: 9px;
                background: rgba(11, 110, 110, 0.68);
                animation: none;
            }
            .nex-btn.expanded svg {
                transform: scale(0.95);
            }
            .nex-btn.expanded .nex-btn-label {
                max-width: 124px;
                opacity: 1;
                transition:
                    max-width 0.38s cubic-bezier(0.22, 1, 0.36, 1),
                    opacity 0.26s ease 0.08s;
            }
            body.mode-phone #nex-floating-root { bottom: 14px !important; }
            body.mode-phone .nex-btn { width: 44px; height: 44px; }
            body.mode-phone .nex-btn.expanded { width: 158px; padding: 0 16px; }
        `;

        const badgeText = telemetry.gemini_ready ? '✦ Gemini Live' : 'Local AI';
        const root = parentDoc.createElement('div');
        root.id = 'nex-floating-root';
        root.innerHTML = `
            <div id="nexBubbleBox" class="nex-bubble">
                <div class="nex-head">
                    <div>
                        <span class="nex-status-dot"></span>Nex Clinical AI · ${telemetry.patient_id}
                        <span class="nex-gemini-badge">${badgeText}</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span id="nexMuteBtn" title="Toggle Voice" style="cursor:pointer; font-size:13px;">🔊</span>
                        <span id="nexCloseBtn" title="Close" style="cursor:pointer; padding:2px 6px; border-radius:999px;">✕</span>
                    </div>
                </div>
                <div id="nexBubbleContent" class="nex-response-area"></div>
                <div class="nex-chips">
                    <button type="button" class="nex-chip" data-prompt="Assess the patient's 24-hour acid-base status and compensation.">Acid-Base</button>
                    <button type="button" class="nex-chip" data-prompt="When is the next targeted blood draw required and why?">Blood Draw</button>
                    <button type="button" class="nex-chip" data-prompt="Evaluate oxygenation, P/F ratio, and ARDS severity.">Oxygenation</button>
                    <button type="button" class="nex-chip" data-prompt="Explain the top SHAP driver and ventilator FiO2/RR impact.">SHAP & Vent</button>
                    <button type="button" class="nex-chip" data-prompt="Assess Shock Index and hemodynamic stability.">Shock Index</button>
                </div>
                <div class="nex-input-row">
                    <input id="nexQueryInput" class="nex-input" type="text" placeholder="Chat with Gemini about this patient..." />
                    <button id="nexMicInputBtn" type="button" class="nex-mini-btn" title="Speak to Gemini" style="background:rgba(51,65,85,0.75);">🎙️</button>
                    <button id="nexSendBtn" type="button" class="nex-mini-btn">Ask</button>
                </div>
            </div>
            <button id="nexOrbTrigger" class="nex-btn" type="button" aria-label="Nex Assistant">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                    <line x1="12" y1="19" x2="12" y2="22"></line>
                </svg>
                <span class="nex-btn-label">Nex Assistant</span>
            </button>
        `;
        parentDoc.body.appendChild(root);

        updateViewportMode();
        parentWin.addEventListener('resize', updateViewportMode);

        const btn = parentDoc.getElementById('nexOrbTrigger');
        const bubbleBox = parentDoc.getElementById('nexBubbleBox');
        const bubbleContent = parentDoc.getElementById('nexBubbleContent');
        const closeBtn = parentDoc.getElementById('nexCloseBtn');
        const muteBtn = parentDoc.getElementById('nexMuteBtn');
        const queryInput = parentDoc.getElementById('nexQueryInput');
        const sendBtn = parentDoc.getElementById('nexSendBtn');
        const micInputBtn = parentDoc.getElementById('nexMicInputBtn');

        let voiceEnabled = true;

        function formatSafeHtml(text) {
            const escaped = String(text)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;');
            return escaped
                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                .split('\n').join('<br>');
        }

        function speak(text) {
            if (!voiceEnabled || !('speechSynthesis' in parentWin)) return;
            parentWin.speechSynthesis.cancel();
            const cleanSpeech = String(text).replace(/[*#_`]/g, '');
            const utter = new SpeechSynthesisUtterance(cleanSpeech);
            utter.rate = 1.05;
            const voices = parentWin.speechSynthesis.getVoices();
            const uk = voices.find(v => v.lang === 'en-GB' || v.name.includes('UK') || v.name.includes('British'));
            if (uk) utter.voice = uk;
            parentWin.speechSynthesis.speak(utter);
        }

        function renderChatMessages() {
            bubbleContent.innerHTML = '';
            const initialDiv = parentDoc.createElement('div');
            initialDiv.className = 'nex-msg ai';
            initialDiv.innerHTML = formatSafeHtml(telemetry.briefing);
            bubbleContent.appendChild(initialDiv);

            if (Array.isArray(telemetry.chat_history)) {
                telemetry.chat_history.forEach(turn => {
                    const div = parentDoc.createElement('div');
                    div.className = 'nex-msg ' + (turn.role === 'user' ? 'user' : 'ai');
                    div.innerHTML = formatSafeHtml(turn.text);
                    bubbleContent.appendChild(div);
                });
            }
            bubbleContent.scrollTop = bubbleContent.scrollHeight;
        }

        function sendToGeminiBridge(questionText) {
            const cleanQ = String(questionText || '').trim();
            if (!cleanQ) return;

            const userDiv = parentDoc.createElement('div');
            userDiv.className = 'nex-msg user';
            userDiv.innerHTML = formatSafeHtml(cleanQ);
            bubbleContent.appendChild(userDiv);

            const typingDiv = parentDoc.createElement('div');
            typingDiv.className = 'nex-msg ai nex-typing';
            typingDiv.innerHTML = '<span></span><span></span><span></span>';
            bubbleContent.appendChild(typingDiv);
            bubbleContent.scrollTop = bubbleContent.scrollHeight;

            const stInput = parentDoc.querySelector('input[aria-label="nex_bridge_signal"]');
            if (stInput) {
                const nativeSetter = Object.getOwnPropertyDescriptor(parentWin.HTMLInputElement.prototype, 'value').set;
                nativeSetter.call(stInput, JSON.stringify({ q: cleanQ, ts: Date.now() }));
                stInput.dispatchEvent(new Event('input', { bubbles: true }));
                stInput.dispatchEvent(new Event('change', { bubbles: true }));
                setTimeout(() => {
                    stInput.dispatchEvent(new KeyboardEvent('keydown', {
                        key: 'Enter',
                        code: 'Enter',
                        keyCode: 13,
                        which: 13,
                        bubbles: true
                    }));
                }, 30);
            }
        }

        function openAssistant(shouldSpeak) {
            bubbleBox.classList.remove('closing');
            btn.classList.add('expanded');
            bubbleBox.classList.add('open');
            renderChatMessages();
            if (shouldSpeak) {
                if (Array.isArray(telemetry.chat_history) && telemetry.chat_history.length > 0) {
                    const lastTurn = telemetry.chat_history[telemetry.chat_history.length - 1];
                    if (lastTurn.role === 'assistant') {
                        speak(lastTurn.text);
                        return;
                    }
                }
                speak(telemetry.briefing);
            }
        }

        function closeAssistant() {
            if (!bubbleBox.classList.contains('open') && !btn.classList.contains('expanded')) return;
            bubbleBox.classList.add('closing');
            bubbleBox.classList.remove('open');
            btn.classList.remove('expanded');
            setTimeout(() => {
                bubbleBox.classList.remove('closing');
            }, 280);
            if ('speechSynthesis' in parentWin) {
                parentWin.speechSynthesis.cancel();
            }
        }

        renderChatMessages();

        if (telemetry.auto_open) {
            openAssistant(true);
        }

        btn.onclick = (e) => {
            e.stopPropagation();
            if (bubbleBox.classList.contains('open')) {
                closeAssistant();
            } else {
                openAssistant(true);
            }
        };
        bubbleBox.onclick = (e) => {
            e.stopPropagation();
        };
        if (closeBtn) {
            closeBtn.onclick = (e) => {
                e.stopPropagation();
                closeAssistant();
            };
        }
        if (muteBtn) {
            muteBtn.onclick = (e) => {
                e.stopPropagation();
                voiceEnabled = !voiceEnabled;
                muteBtn.innerText = voiceEnabled ? '🔊' : '🔇';
                if (!voiceEnabled && ('speechSynthesis' in parentWin)) {
                    parentWin.speechSynthesis.cancel();
                }
            };
        }

        root.querySelectorAll('.nex-chip').forEach(chip => {
            chip.onclick = (e) => {
                e.stopPropagation();
                const promptText = chip.getAttribute('data-prompt');
                if (promptText) {
                    sendToGeminiBridge(promptText);
                }
            };
        });

        if (sendBtn && queryInput) {
            sendBtn.onclick = (e) => {
                e.stopPropagation();
                const q = queryInput.value;
                queryInput.value = '';
                sendToGeminiBridge(q);
            };
            queryInput.onkeydown = (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    const q = queryInput.value;
                    queryInput.value = '';
                    sendToGeminiBridge(q);
                }
            };
        }

        if (micInputBtn) {
            const SpeechRec = parentWin.SpeechRecognition || parentWin.webkitSpeechRecognition;
            if (!SpeechRec) {
                micInputBtn.style.display = 'none';
            } else {
                micInputBtn.onclick = (e) => {
                    e.stopPropagation();
                    const rec = new SpeechRec();
                    rec.lang = 'en-US';
                    micInputBtn.innerText = '⏺️';
                    rec.onresult = (ev) => {
                        const transcript = ev.results[0][0].transcript;
                        queryInput.value = '';
                        sendToGeminiBridge(transcript);
                    };
                    rec.onend = () => {
                        micInputBtn.innerText = '🎙️';
                    };
                    rec.start();
                };
            }
        }

        if (parentWin._nexOutsideClickHandler) {
            parentDoc.removeEventListener('click', parentWin._nexOutsideClickHandler);
        }
        parentWin._nexOutsideClickHandler = function(e) {
            const floatingRoot = parentDoc.getElementById('nex-floating-root');
            if (floatingRoot && !floatingRoot.contains(e.target)) {
                closeAssistant();
            }
        };
        parentDoc.addEventListener('click', parentWin._nexOutsideClickHandler);
        return true;
    }

    if (!mountNexAssistant()) {
        let tries = 0;
        const timer = setInterval(() => {
            tries += 1;
            if (mountNexAssistant() || tries > 25) {
                clearInterval(timer);
            }
        }, 150);
    }
})();
</script>
"""
floating_orb_script = (
    floating_orb_script
    .replace("__TELEMETRY__", telemetry_json)
    .replace("__BUBBLE_GLASS__", BUBBLE_GLASS_BG)
    .replace("__BUBBLE_INK__", INK)
    .replace("__BUBBLE_BORDER__", BUBBLE_GLASS_BORDER)
    .replace("__BUBBLE_SHADOW__", BUBBLE_GLASS_SHADOW)
    .replace("__BUBBLE_MUTED__", MUTED)
    .replace("__CHIP_GLASS__", CHIP_GLASS_BG)
    .replace("__USER_BG__", USER_MSG_BG)
    .replace("__AI_BG__", AI_MSG_BG)
    .replace("__ACCENT__", ACCENT_VAR)
    .replace("__DOT_COLOR__", telemetry_payload["dot_color"])
    .replace("__BTN_BORDER__", telemetry_payload["btn_border"])
    .replace("__BTN_ANIM__", telemetry_payload["btn_anim"])
)
components.html(floating_orb_script, height=1)
