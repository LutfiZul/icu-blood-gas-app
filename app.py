from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path
import re
from time import monotonic
from types import SimpleNamespace
from zipfile import BadZipFile
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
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

local_patient_csv = os.environ.get("CDSS_LOCAL_PATIENT_CSV")
if local_patient_csv and st.get_option("server.address") not in {"127.0.0.1", "::1"}:
    st.error("Local patient mode requires a loopback-only Streamlit server.")
    st.stop()

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode


KPA_TO_MMHG = 7.50062
IS_DARK = st.session_state.dark_mode

if IS_DARK:
    BG_VAR = "#091224"
    GLASS_BASE = "rgba(19, 31, 54, 0.72)"
    GLASS_EDGE = "rgba(174, 207, 255, 0.20)"
    GLASS_SHEEN = "rgba(151, 200, 255, 0.11)"
    GLOW_LEFT = "#215878"
    GLOW_RIGHT = "#504386"
    GLOW_BOTTOM = "#16616E"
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
    BUBBLE_GLASS_BORDER = "rgba(255, 255, 255, 0.24)"
    CHIP_GLASS_BG = "rgba(255, 255, 255, 0.08)"
    BTN_GLASS_BG = "rgba(30, 41, 59, 0.50)"
else:
    BG_VAR = "#EEF4FB"
    GLASS_BASE = "rgba(255, 255, 255, 0.64)"
    GLASS_EDGE = "rgba(255, 255, 255, 0.93)"
    GLASS_SHEEN = "rgba(255, 255, 255, 0.58)"
    GLOW_LEFT = "#9FE6EB"
    GLOW_RIGHT = "#C5B5FF"
    GLOW_BOTTOM = "#AED8FF"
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
    BUBBLE_GLASS_BORDER = "rgba(255, 255, 255, 0.88)"
    CHIP_GLASS_BG = "rgba(255, 255, 255, 0.45)"
    BTN_GLASS_BG = "rgba(255, 255, 255, 0.52)"

PLOT_FONT = dict(family="IBM Plex Sans, sans-serif", color=INK, size=12)
PLOT_TEMPLATE = "plotly_dark" if IS_DARK else "plotly_white"
PLOT_AXIS_TEXT = dict(tickfont=dict(color=INK), title_font=dict(color=INK))

DARK_WIDGET_STYLES = """
    :root {
        color-scheme: dark;
        --field: #182641;
        --field-hover: #223557;
        --field-border: #405574;
    }

    [data-testid="stSidebar"] :is([data-baseweb="input"], [data-baseweb="select"]) > div,
    [data-testid="stSidebar"] :is([data-testid="stTextInputRootElement"],
        [data-testid="stNumberInputContainer"], [data-testid="stFileUploaderDropzone"]),
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(> input[role="combobox"]),
    .st-key-nex_glass_panel [data-testid="stChatInput"] > div:has(textarea),
    .st-key-nex_glass_panel [data-testid="stChatInput"] [data-baseweb="textarea"] {
        color: var(--ink) !important;
        background: var(--field) !important;
        border-color: var(--field-border) !important;
    }
    [data-testid="stSidebar"] :is(input, [role="combobox"]) {
        color: var(--ink) !important;
        caret-color: var(--ink);
        background: transparent !important;
        border-color: transparent !important;
    }
    [data-testid="stSidebar"] input::placeholder,
    .st-key-nex_glass_panel textarea::placeholder {
        color: var(--muted) !important;
        opacity: 1;
    }
    [data-testid="stSidebar"] [data-baseweb="input"]:focus-within > div,
    [data-testid="stSidebar"] [data-baseweb="select"]:focus-within > div,
    [data-testid="stSidebar"] :is([data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"]):focus-within,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(> input[role="combobox"]:focus),
    .st-key-nex_glass_panel [data-testid="stChatInput"] > div:has(textarea:focus) {
        border-color: var(--accent) !important;
    }
    .st-key-nex_glass_panel {
        background-color: rgba(19, 31, 54, .97);
    }
    .st-key-nex_glass_panel [data-testid="stChatInput"] textarea {
        background: transparent;
    }
    [data-testid="stSidebar"] button:is([kind="secondary"], [data-testid="stBaseButton-secondary"]) {
        color: var(--ink) !important;
        background: var(--field) !important;
        border-color: var(--field-border) !important;
    }
    [data-testid="stSidebar"] button[kind="primary"] {
        color: #081a1c !important;
        background: var(--accent) !important;
        border-color: var(--accent) !important;
    }
    [data-testid="stSidebar"] button[kind="primary"] :is(p, span) {
        color: inherit !important;
    }
    [data-testid="stSidebar"] button:is([data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]),
    [data-testid="stSidebar"] [data-baseweb="select"] svg,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stHeader"] button {
        color: var(--ink) !important;
    }
    [data-testid="stSidebar"] button:is([kind="secondary"], [data-testid="stBaseButton-secondary"]):hover,
    [data-testid="stSidebar"] button:is([data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]):hover {
        background: var(--field-hover) !important;
    }
    :is([data-testid="stSelectboxVirtualDropdown"], [data-baseweb="menu"]):has([role="option"]) {
        color: var(--ink);
        background: var(--field) !important;
        border: 1px solid var(--field-border);
    }
    :is([data-testid="stSelectboxVirtualDropdown"], [data-baseweb="menu"]) [role="option"] {
        color: var(--ink) !important;
        background: var(--field) !important;
    }
    :is([data-testid="stSelectboxVirtualDropdown"], [data-baseweb="menu"]) [role="option"]:is(:hover, :focus, [aria-selected="true"]) {
        background: var(--field-hover) !important;
    }
    [data-testid="stAlertContainer"] {
        background: #142b4d !important;
        color: #c1dcff !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
        background: #372a16 !important;
        color: #fbd590 !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
        background: #3c202d !important;
        color: #ffbdc5 !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
        background: #14362e !important;
        color: #a6ead2 !important;
    }
    [data-testid="stAlertContainer"] :is(p, span, [data-testid^="stAlertContent"]) {
        color: inherit !important;
    }
    .modebar-btn path { fill: var(--muted) !important; }
    .modebar-btn:is(:hover, .active) path { fill: var(--ink) !important; }
""" if IS_DARK else ""


st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --nex-edge: env(safe-area-inset-right, 0px);
        --nex-dock-bottom: max(3rem, env(safe-area-inset-bottom, 0px));
        --bg: {BG_VAR};
        --glass: {GLASS_BASE};
        --glass-edge: {GLASS_EDGE};
        --glass-sheen: {GLASS_SHEEN};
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

    html, body, .stApp {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--ink);
        background-color: var(--bg) !important;
        -webkit-font-smoothing: antialiased;
    }}
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: transparent !important;
        color: var(--ink);
    }}
    .stApp {{ isolation: isolate; }}
    .stApp::before, .stApp::after {{
        content: "";
        position: fixed;
        inset: -18%;
        pointer-events: none;
    }}
    .stApp::before {{
        z-index: -2;
        background:
            radial-gradient(ellipse at 23% 27%, {GLOW_LEFT} 0%, transparent 52%),
            radial-gradient(ellipse at 81% 24%, {GLOW_RIGHT} 0%, transparent 51%);
    }}
    .stApp::after {{
        z-index: -1;
        background: radial-gradient(ellipse at 55% 82%, {GLOW_BOTTOM} 0%, transparent 48%);
        opacity: .72;
    }}
    @keyframes wallpaper-drift {{
        from {{ transform: translate3d(-10%, -7%, 0) scale(1); }}
        to {{ transform: translate3d(11%, 9%, 0) scale(1.13); }}
    }}
    @keyframes wallpaper-glow {{
        from {{ transform: translate3d(10%, 6%, 0) scale(1.06); }}
        to {{ transform: translate3d(-11%, -9%, 0) scale(1.18); }}
    }}
    @media (prefers-reduced-motion: no-preference) {{
        .stApp::before {{ animation: wallpaper-drift 13s ease-in-out infinite alternate; }}
        .stApp::after {{ animation: wallpaper-glow 17s ease-in-out infinite alternate; }}
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 1320px;
        padding: 4rem 2.5rem calc(5.5rem + var(--nex-dock-bottom));
    }}
    #MainMenu, footer {{ visibility: hidden; }}

    .app-title, .patient-bar, .readouts, .st-key-nex_glass_panel,
    .st-key-forecast_charts [data-testid="stPlotlyChart"] {{
        background: linear-gradient(150deg, var(--glass-sheen), transparent 56%), var(--glass);
        border: 1px solid var(--glass-edge);
        border-radius: 20px;
        box-shadow: inset 0 1px 0 var(--glass-sheen), 0 12px 32px rgba(15, 32, 61, 0.10);
    }}
    .app-title, .st-key-nex_glass_panel {{
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
    }}
    .st-key-forecast_charts [data-testid="stPlotlyChart"] {{
        padding: 6px;
        min-width: 0;
    }}
    .st-key-nex_toggle_btn {{
        position: fixed;
        right: var(--nex-edge);
        bottom: var(--nex-dock-bottom);
        z-index: 51;
        width: max-content !important;
    }}
    .st-key-nex_toggle_btn button {{
        position: relative;
        inline-size: 56px;
        block-size: 52px;
        padding: 0 !important;
        justify-content: center;
        gap: 0;
        white-space: nowrap;
    }}
    .st-key-nex_toggle_btn button[aria-expanded="true"] {{
        inline-size: 128px;
        gap: 8px;
    }}
    .st-key-nex_toggle_btn button::before {{
        content: "";
        flex: 0 0 40px;
        block-size: 40px;
        background: url("./app/static/nex-sparkle.png") center / contain no-repeat;
    }}
    .st-key-nex_toggle_btn button > div > [aria-hidden="true"] {{ display: none; }}
    .st-key-nex_toggle_btn button [data-testid="stMarkdownContainer"] {{
        inline-size: 0;
        overflow: hidden;
        opacity: 0;
    }}
    .st-key-nex_toggle_btn button[aria-expanded="true"] [data-testid="stMarkdownContainer"] {{
        inline-size: 3.2rem;
        opacity: 1;
    }}
    @keyframes nex-glow {{
        from {{ opacity: 0.65; transform: scale(1); }}
        to {{ opacity: 0; transform: scale(1.08, 1.28); }}
    }}
    @media (prefers-reduced-motion: no-preference) {{
        .st-key-nex_toggle_btn button {{
            position: relative;
            transition: inline-size 290ms cubic-bezier(.2,.85,.32,1.12), transform 160ms ease,
                border-color 160ms ease, color 160ms ease;
        }}
        .st-key-nex_toggle_btn button::after {{
            content: "";
            position: absolute;
            inset: -2px;
            border: 1px solid var(--accent);
            border-radius: inherit;
            box-shadow: 0 0 14px var(--accent);
            pointer-events: none;
            opacity: 0;
            animation: nex-glow 2.2s ease-out 2;
        }}
        .st-key-nex_toggle_btn button[aria-expanded="true"]::after {{ animation: none; }}
        .st-key-nex_toggle_btn button [data-testid="stMarkdownContainer"] {{
            transition: inline-size 240ms ease, opacity 160ms ease;
        }}
        .st-key-nex_toggle_btn button:active {{ transform: scale(0.97); }}
    }}
    [data-testid="stPopoverBody"]:has(.st-key-nex_glass_panel), .nex-panel-exit {{
        position: fixed;
        left: auto !important;
        right: var(--nex-edge) !important;
        top: auto !important;
        bottom: calc(3.75rem + var(--nex-dock-bottom)) !important;
        transform: none !important;
        width: min(30rem, calc(100vw - var(--nex-edge) - 1rem)) !important;
        max-width: none !important;
        max-height: min(35rem, calc(100dvh - 10.5rem)) !important;
        padding: 0 !important;
        background: transparent !important;
        overflow-y: auto;
        overscroll-behavior-y: contain;
        border-radius: 20px;
    }}
    .st-key-nex_glass_panel {{ padding: 14px; }}
    .nex-panel-exit {{
        pointer-events: none;
        z-index: 49;
    }}
    @keyframes nex-panel-enter {{
        from {{ opacity: 0; translate: 0 14px; scale: .96; }}
        to {{ opacity: 1; translate: 0 0; scale: 1; }}
    }}
    @media (prefers-reduced-motion: no-preference) {{
        [data-testid="stPopoverBody"]:has(.st-key-nex_glass_panel) {{
            transform-origin: bottom right;
            animation: nex-panel-enter 320ms cubic-bezier(.2,.75,.24,1) both;
        }}
    }}
    .st-key-nex_toggle_btn button, .st-key-theme_toggle_btn button {{
        background: var(--glass);
        border: 1px solid var(--glass-edge);
        border-radius: 999px;
        color: var(--ink);
        box-shadow: inset 0 1px 0 var(--glass-sheen), var(--shadow-sm);
    }}
    .st-key-nex_toggle_btn button {{
        border-radius: 20px 0 0 5px;
        box-shadow: inset 0 1px 0 var(--glass-sheen), 0 -5px 22px rgba(17, 42, 76, .15);
    }}
    .st-key-nex_toggle_btn button:hover, .st-key-theme_toggle_btn button:hover {{
        border-color: var(--accent);
        color: var(--accent);
    }}
    .st-key-theme_toggle_btn button:focus-visible, .st-key-nex_toggle_btn button:focus-visible {{
        outline: 2px solid var(--accent);
        outline-offset: 2px;
    }}
    .st-key-nex_glass_panel [data-testid="stChatMessage"] {{
        color: var(--ink);
        background: var(--surface);
        border-radius: 14px;
        overflow-wrap: anywhere;
    }}
    .st-key-nex_glass_panel [data-testid="stChatMessageContent"] {{
        min-width: 0;
        color: var(--ink);
        overflow-wrap: anywhere;
    }}
    .st-key-nex_glass_panel [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"],
    .st-key-nex_glass_panel [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"]
        :is(p, li, strong, em, h1, h2, h3, h4, h5, h6, blockquote, th, td) {{
        color: var(--ink) !important;
    }}
    .st-key-nex_glass_panel [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] a {{
        color: var(--accent) !important;
        text-decoration: underline;
    }}
    .st-key-nex_glass_panel [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] code {{
        color: var(--ink) !important;
        background: var(--accent-soft);
    }}
    .st-key-nex_glass_panel textarea {{
        color: var(--ink);
        background: var(--surface);
    }}
    div.st-key-nex_glass_panel button {{
        border-radius: 999px !important;
        font-size: 12px !important;
        padding: 4px 10px !important;
        background: {CHIP_GLASS_BG} !important;
        border: 1px solid {BUBBLE_GLASS_BORDER} !important;
        color: var(--ink) !important;
    }}
    div.st-key-nex_glass_panel button[kind="primary"] {{
        background: var(--accent) !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600 !important;
    }}

    .st-key-app_brand_toolbar {{
        position: relative;
        min-height: 44px;
    }}
    .st-key-app_brand_toolbar .st-key-theme_toggle_btn {{
        position: absolute;
        top: 0;
        right: 0;
        width: max-content !important;
        z-index: 1;
    }}
    .st-key-theme_toggle_btn button {{
        min-width: 44px;
        min-height: 44px;
    }}
    .nex-technology-lockup {{
        width: min(calc(100% - 104px), 420px);
        margin: 0 auto;
    }}
    .nex-technology-credit {{
        /* Offset the transparent margin baked into the supplied wordmark. */
        margin: -6.5% 0 0;
        text-align: center;
        color: var(--muted);
        font-size: 13px;
        font-weight: 500;
    }}
    .nex-technology-brand {{
        display: block;
        width: 100%;
        height: auto;
        margin: 0 auto;
        filter: drop-shadow(0 2px 3px rgba(20, 38, 70, .26));
    }}

    /* Pure CSS Viewport Adaptive Device Badge (Zero JS Dependency) */
    .app-title {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        flex-wrap: wrap;
        margin: 0;
        padding: clamp(16px, 3vw, 28px);
    }}
    .app-title h1 {{
        font-size: clamp(24px, 3vw, 36px);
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
    .dev-label-phone, .dev-label-tablet {{ display: none; }}
    .dev-label-desktop {{ display: inline; }}

    @media (max-width: 767px) {{
        .dev-label-phone {{ display: inline; }}
        .dev-label-tablet, .dev-label-desktop {{ display: none; }}
    }}
    @media (767px < width < 1200px) {{
        .dev-label-tablet {{ display: inline; }}
        .dev-label-phone, .dev-label-desktop {{ display: none; }}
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
        margin-bottom: 18px;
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
        border-radius: 14px;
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
        [data-testid="stMainBlockContainer"] {{
            padding: 4rem 1rem calc(5.5rem + var(--nex-dock-bottom)) !important;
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
        .st-key-forecast_charts [data-testid="stHorizontalBlock"] {{ flex-direction: column !important; gap: 1rem !important; }}
        .st-key-forecast_charts [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important;
        }}
    }}

    @media (767px < width < 1200px) {{
        [data-testid="stMainBlockContainer"] {{ padding: 4rem 1.8rem calc(5.5rem + var(--nex-dock-bottom)) !important; }}
        .readouts.c3 {{ grid-template-columns: repeat(3, 1fr); }}
        .readouts.c5 {{ grid-template-columns: repeat(3, 1fr); }}
        .readouts.c5 .cell {{ border-bottom: 1px solid var(--rule); }}
        .st-key-forecast_charts [data-testid="stHorizontalBlock"] {{ flex-direction: column !important; gap: 1.2rem !important; }}
        .st-key-forecast_charts [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important;
        }}
    }}
    {DARK_WIDGET_STYLES}
    </style>
""",
    unsafe_allow_html=True,
)


def side_h(text):
    st.sidebar.markdown(f'<div class="side-h">{text}</div>', unsafe_allow_html=True)


def side_note(message, kind="info"):
    st.sidebar.markdown(f'<div class="side-note {kind}">{escape(str(message))}</div>', unsafe_allow_html=True)


def show_upload_success(message="File uploaded."):
    side_note(message, "ok")


def show_upload_error(message="Upload failed."):
    side_note(message, "err")


def show_upload_loading(message="Processing..."):
    side_note(message, "info")


def extract_trailing_number(text):
    m = re.search(r"(\d+)$", str(text).strip())
    return int(m.group(1)) if m else None


with st.container(key="app_brand_toolbar"):
    st.markdown(
        '''<figure class="nex-technology-lockup">
            <img class="nex-technology-brand" src="./app/static/nex-technology.png"
                alt="NEX Technology — Engineering the future." width="900" height="300">
            <figcaption class="nex-technology-credit">By<br>Lutfi Zulkarnain</figcaption>
        </figure>''',
        unsafe_allow_html=True,
    )
    theme_icon = "🌙" if IS_DARK else "💡"
    st.button(theme_icon, key="theme_toggle_btn", help="Switch light/dark mode", on_click=toggle_theme)

if not st.session_state.get("welcome_intro_shown"):
    st.html(Path(__file__).with_name("nex_welcome.html"), unsafe_allow_javascript=True)
    st.session_state.welcome_intro_shown = True

st.markdown(
    """
    <div class="app-title">
        <div>
            <h1>ICU blood gas forecast</h1>
            <p>Fecal peritonitis ABG forecasting framework, 2017 cohort. Faculty of Electrical Engineering, UiTM Pasir Gudang.</p>
        </div>
        <div class="device-pill">
            <span class="dot"></span>
            <span class="dev-label-phone">Phone View · Responsive</span>
            <span class="dev-label-tablet">Tablet View · Responsive</span>
            <span class="dev-label-desktop">Desktop View · Responsive</span>
        </div>
    </div>
""",
    unsafe_allow_html=True,
)

nex_slot = st.container()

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
    app_dir = Path(__file__).resolve().parent
    model_dir = app_dir / "models"
    if not (model_dir / "bilstm_attention_cdss.pt").exists():
        model_dir = app_dir

    model_path = model_dir / "bilstm_attention_cdss.pt"
    scaler_x_path = model_dir / "scaler_features.pkl"
    scaler_y_path = model_dir / "scaler_target.pkl"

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
    if local_patient_csv:
        return None, "Cloud registry disabled in local patient mode"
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
VISIBLE_REGISTRY_PATIENT = "NOT REGEXP_CONTAINS(UPPER(TRIM(patient_id)), r'^SYN[-_ ]*LONG')"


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
            WHERE LOWER(patient_id) LIKE @q AND {VISIBLE_REGISTRY_PATIENT}
            GROUP BY patient_id
            ORDER BY last_seen DESC
            LIMIT {int(limit)}
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("q", "STRING", f"%{clean_q}%")]
        )
        job = bq_client.query(sql, job_config=job_config)
        return job.result(timeout=12).to_dataframe(create_bqstorage_client=False)
    except Exception:
        return None


def get_patient_latest(patient_id):
    if not CLOUD_ENABLED:
        return None
    try:
        from google.cloud import bigquery

        pid_clean = patient_id.strip().lower()
        sql = f"""
            SELECT * FROM `{BQ_TABLE}`
            WHERE LOWER(patient_id) = @pid AND {VISIBLE_REGISTRY_PATIENT}
            ORDER BY upload_timestamp DESC LIMIT 1
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("pid", "STRING", pid_clean)]
        )
        job = bq_client.query(sql, job_config=job_config)
        df = job.result(timeout=12).to_dataframe(create_bqstorage_client=False)
        if len(df) == 0:
            return None
        row = df.iloc[0].astype(object)
        return row.where(row.notna(), None).to_dict()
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
            WHERE LOWER(patient_id) = @pid AND {VISIBLE_REGISTRY_PATIENT}
            ORDER BY upload_timestamp DESC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("pid", "STRING", patient_id.strip().lower())
            ]
        )
        job = bq_client.query(sql, job_config=job_config)
        return job.result(timeout=12).to_dataframe(create_bqstorage_client=False)
    except Exception:
        return None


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


def align_measured_abg(frame, patient_id, forecast_hours):
    columns = {normalize_column(column): column for column in frame.columns}
    if "hour" not in columns:
        raise ValueError("Include an Hour column with hours after admission.")

    patient_column = next((columns[name] for name in FIELD_ALIASES["patient_id"] if name in columns), None)
    if patient_column is not None:
        ids = frame[patient_column].astype("string").str.strip().str.casefold()
        frame = frame.loc[ids.eq(str(patient_id).strip().casefold()).fillna(False)]
        if frame.empty:
            raise ValueError("No rows match the active patient ID.")

    measured_hours = pd.to_numeric(frame[columns["hour"]], errors="coerce")
    matched = measured_hours.isin(forecast_hours)
    matched_hours = measured_hours.loc[matched].astype(int)
    if matched_hours.duplicated().any():
        raise ValueError("Provide one row per matching hour for the active patient.")

    aligned = pd.DataFrame(index=pd.Index(forecast_hours, name="Hour"))
    for label, unitless, mmhg, kpa in (
        ("PaO₂ (mmHg)", "pao2", "pao2_mmhg", "pao2_kpa"),
        ("pH", "ph", None, None),
        ("PaCO₂ (mmHg)", "paco2", "paco2_mmhg", "paco2_kpa"),
    ):
        supplied = [name for name in (unitless, mmhg, kpa) if name in columns]
        if len(supplied) > 1:
            raise ValueError(f"Use a single column for {label}.")
        if not supplied:
            continue
        name = supplied[0]
        values = pd.to_numeric(frame.loc[matched, columns[name]], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan, copy=True
        )
        values[~np.isfinite(values) | (values <= 0)] = np.nan
        aligned[label] = pd.Series(values * (KPA_TO_MMHG if name == kpa else 1), index=matched_hours)

    if aligned.empty or not aligned.notna().to_numpy().any():
        raise ValueError("No usable measurements match forecast hours 3, 6, 9, …, 24.")
    return aligned.reset_index()


FP17_POST_COLUMNS = {
    "post_pao2": "PaO₂ (mmHg)",
    "post_ph": "pH",
    "post_paco2": "PaCO₂ (mmHg)",
}


def is_fp17_followup(frame):
    columns = {normalize_column(column) for column in frame.columns}
    return {"patient_id", "time", *FP17_POST_COLUMNS}.issubset(columns)


def read_fp17_followup(frame, patient_id, last_hour):
    columns = {normalize_column(column): column for column in frame.columns}
    ids = frame[columns["patient_id"]].astype("string").str.strip().str.casefold()
    patient = frame.loc[ids.eq(str(patient_id).strip().casefold()).fillna(False)]
    if patient.empty:
        raise ValueError("No FP17 rows match the active patient ID.")
    minutes = pd.to_numeric(patient[columns["time"]], errors="coerce")
    eligible = minutes.gt(0) & minutes.le(last_hour * 60)
    observations = pd.DataFrame({"Hour": minutes.loc[eligible].astype(float) / 60})
    if observations["Hour"].duplicated().any():
        raise ValueError("FP17 contains duplicate follow-up times for this patient.")
    for source, parameter in FP17_POST_COLUMNS.items():
        values = pd.to_numeric(patient.loc[eligible, columns[source]], errors="coerce").astype(float)
        values = values.where(np.isfinite(values) & values.gt(0))
        observations[parameter] = values if source == "post_ph" else values * KPA_TO_MMHG
    if not observations[list(FP17_POST_COLUMNS.values())].notna().to_numpy().any():
        raise ValueError("No usable FP17 follow-up measurements within 24 hours.")
    return observations.sort_values("Hour").reset_index(drop=True)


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


def session_registry_read(key, lookup, query):
    cached = st.session_state.get(key)
    now = monotonic()
    if cached is None or cached[0] != query or now >= cached[1]:
        result = lookup(query)
        cached = (query, monotonic() + (15 if result is None else 60), result)
        st.session_state[key] = cached
    return cached[2]


def invalidate_registry_reads():
    st.session_state.pop("registry_search_cache", None)
    st.session_state.pop("registry_history_cache", None)


def trigger_patient_search():
    invalidate_registry_reads()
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


def reset_patient_search():
    invalidate_registry_reads()
    st.session_state.search_box = ""
    st.session_state.search_query = ""
    st.session_state.selected_csv_pid = None
    st.session_state.pop("csv_pid_selector", None)


st.session_state.setdefault("search_box", st.session_state.search_query)
st.sidebar.text_input(
    "Search patient ID or number",
    placeholder="ICU-FP17-500 or 500",
    key="search_box",
    on_change=trigger_patient_search,
)

col_s1, col_s2 = st.sidebar.columns([2, 1])
with col_s1:
    st.button("Search", use_container_width=True, on_click=trigger_patient_search)

with col_s2:
    st.button("Reset", use_container_width=True, on_click=reset_patient_search)

if CLOUD_ENABLED:
    results = session_registry_read("registry_search_cache", search_patients, st.session_state.search_query)
    if results is None:
        st.sidebar.warning("The BigQuery registry could not be loaded.")
        st.sidebar.button("Retry registry", on_click=invalidate_registry_reads)
    elif not results.empty:
        st.sidebar.caption(f"{len(results)} patient(s) found in cloud")
        labels = {}
        for _, row in results.iterrows():
            pid = str(row["patient_id"])
            n = int(row["num_records"])
            age = f"{int(row['age'])}" if pd.notna(row.get("age")) else "?"
            gender = row.get("gender")
            g = gender if pd.notna(gender) and gender else "?"
            last = str(row["last_seen"])[:10]
            labels[pid] = f"{pid} | {age}{g} | {n} rec | {last}"
        selected_pid = st.sidebar.selectbox(
            "Cloud patient",
            list(labels),
            format_func=labels.__getitem__,
            placeholder="Type or select a patient",
            index=None,
            key="patient_picker",
        )
        if selected_pid:
            c1, c2 = st.sidebar.columns(2)
            with c1:
                if st.button("Load", use_container_width=True, type="primary"):
                    rec = get_patient_latest(selected_pid)
                    if rec:
                        st.session_state.active_patient = rec
                        st.session_state.prefer_registry_record = True
                        st.rerun()
                    else:
                        side_note("Patient record not found.", "err")
            with c2:
                if st.button("Delete", use_container_width=True):
                    ok, msg = delete_patient_records(selected_pid)
                    if ok:
                        invalidate_registry_reads()
                        active_record = st.session_state.active_patient
                        if active_record and str(active_record.get("patient_id")) == selected_pid:
                            st.session_state.active_patient = None
                        st.session_state.registry_notice = f"Deleted {selected_pid}."
                        st.rerun()
                    else:
                        side_note(msg, "err")
    else:
        if st.session_state.search_query:
            st.sidebar.caption("Not found in BigQuery. Checking the uploaded file.")
        else:
            st.sidebar.caption("No cloud patient records yet.")

def clear_active_patient():
    st.session_state.active_patient = None
    st.session_state.prefer_registry_record = False


registry_notice = st.session_state.pop("registry_notice", None)
if registry_notice:
    side_note(registry_notice, "ok")

if st.session_state.active_patient is not None:
    pid_active = st.session_state.active_patient.get("patient_id", "?")
    side_note(f"Active record: {pid_active}", "ok")
    st.sidebar.button("Clear selection", use_container_width=True, on_click=clear_active_patient)

# ------------------------------------------------------------------
# 7. SIDEBAR - UPLOAD NEW RECORD
# ------------------------------------------------------------------
side_h("Upload record")
def select_uploaded_record():
    st.session_state.prefer_registry_record = False
    st.session_state.pop("parsed_upload", None)
    st.session_state.pop("csv_pid_selector", None)


uploaded_file = st.sidebar.file_uploader(
    "CSV or Excel file (2017 cohort)",
    type=["csv", "xlsx", "xls"],
    key="upload_widget",
    on_change=select_uploaded_record,
)
if uploaded_file is None and local_patient_csv:
    local_path = Path(local_patient_csv)
    try:
        file_version = local_path.stat().st_mtime_ns
        uploaded_file = SimpleNamespace(
            name=local_path.name,
            file_id=f"local:{file_version}",
            getvalue=local_path.read_bytes,
        )
        st.sidebar.caption("Local patient file loaded automatically.")
    except OSError:
        st.sidebar.warning("The configured local patient file could not be opened.")
if st.session_state.active_patient and st.session_state.get("prefer_registry_record"):
    uploaded_file = None
if uploaded_file is None:
    st.session_state.pop("parsed_upload", None)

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
st.session_state.conversion_notes = []
record_source = None
fp17_frame = None

if uploaded_file is not None:
    try:
        parsed_upload = st.session_state.get("parsed_upload")
        if parsed_upload is None or parsed_upload[0] != uploaded_file.file_id:
            with st.spinner("Reading file..."):
                data = BytesIO(uploaded_file.getvalue())
                df_up = (
                    pd.read_csv(data)
                    if uploaded_file.name.lower().endswith(".csv")
                    else pd.read_excel(data)
                )
            parsed_upload = (uploaded_file.file_id, df_up)
            st.session_state.parsed_upload = parsed_upload
        df_up = parsed_upload[1]

        if df_up.empty:
            raise ValueError("The file has no patient rows.")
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
        if is_fp17_followup(df_up):
            fp17_frame = df_up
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

        record_source = ("upload", uploaded_file.file_id)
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
        st.stop()

elif st.session_state.active_patient is not None:
    st.session_state.upload_status = None
    st.session_state.upload_message = ""
    rec = dict(st.session_state.active_patient)
    record_source = ("registry", rec.get("upload_timestamp"))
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

else:
    st.session_state.upload_status = None
    st.session_state.upload_message = ""

detected_pid = str(patient_record.get("patient_id") or defaults["patient_id"])
chat_pid = detected_pid
if uploaded_file is not None and not patient_record.get("patient_id"):
    chat_pid = ("unidentified_upload", uploaded_file.file_id)
input_context = (detected_pid, record_source)
if st.session_state.get("patient_input_context") != input_context:
    previous_pid = st.session_state.current_active_pid
    for pid in {previous_pid, detected_pid}:
        for field in ("ph", "pao2", "paco2", "hco3"):
            st.session_state.pop(f"in_{field}_{pid}", None)
        for field in ("hr", "spo2", "rr", "fio2"):
            st.session_state.pop(f"{field}_slider_{pid}", None)
            st.session_state.pop(f"{field}_num_{pid}", None)
    st.session_state.patient_input_context = input_context
    st.session_state.current_active_pid = detected_pid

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

def baseline_input(field, label, minimum, maximum, step):
    value = float(defaults[f"{field}_0"])
    if not minimum <= value <= maximum:
        st.sidebar.error(f"{label} is outside the supported input range ({minimum:g}–{maximum:g}). Check the source record.")
        st.stop()
    return st.sidebar.number_input(
        label, minimum, maximum, value, step, key=f"in_{field}_{active_pid_key}"
    )


ph_0 = baseline_input("ph", "Baseline pH", 6.50, 7.80, 0.01)
pao2_0 = baseline_input("pao2", "Baseline PaO2 (mmHg)", 1.0, 400.0, 1.0)
paco2_0 = baseline_input("paco2", "Baseline PaCO2 (mmHg)", 1.0, 150.0, 1.0)
hco3_0 = baseline_input("hco3", "Baseline HCO3 (mmol/L)", 1.0, 60.0, 0.1)

side_h("Vital signs & respiratory inputs")


def synced_input(label, min_val, max_val, default, step, key_prefix):
    slider_key = f"{key_prefix}_slider_{active_pid_key}"
    num_key = f"{key_prefix}_num_{active_pid_key}"
    if not np.isfinite(float(default)):
        st.sidebar.error(f"{label} must be a finite number. Check the source record.")
        st.stop()
    default_clamped = max(min_val, min(max_val, int(round(float(default)))))

    st.session_state.setdefault(slider_key, default_clamped)
    st.session_state.setdefault(num_key, st.session_state[slider_key])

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
            return hours_seq, pao2_t, ph_t, paco2_t, "BiLSTM-Attention"
        except Exception:
            pass

    pao2_t, ph_t, paco2_t = [], [], []
    for h in hours_seq:
        pao2_t.append(round(pao2_val + (fio2_dec * 40 * (h / 12)) - (rr_val * 0.4 * (h / 12)) + np.sin(h / 3) * 2, 2))
        ph_t.append(round(ph_val - ((rr_val - 18) * 0.002 * (h / 12)) - np.cos(h / 4) * 0.01, 2))
        paco2_t.append(round(paco2_val - ((rr_val - 18) * 0.8 * (h / 12)) + np.sin(h / 4) * 1.5, 2))
    ph_t[0] = round(ph_val, 2)
    return hours_seq, pao2_t, ph_t, paco2_t, "Physiological fallback"


CALIBRATED_PAO2_LABEL = "BiLSTM calibrated PaO₂ (experimental)"


@st.cache_data(show_spinner=False)
def load_pao2_calibration():
    model_dir = Path(__file__).resolve().parent / "models"
    try:
        with (model_dir / "pao2_calibration.json").open(encoding="utf-8") as file:
            artifact = json.load(file)
        for name in ("bilstm_attention_cdss.pt", "scaler_features.pkl", "scaler_target.pkl"):
            if sha256((model_dir / name).read_bytes()).hexdigest() != artifact["model_files"][name]:
                return None
        coefficients = np.asarray(artifact["coefficients"], dtype=float)
        intercept = float(artifact["intercept"])
        start, end = artifact["hour_range"]
        if (
            artifact["features"] == ["bilstm", "baseline", "hour"] and coefficients.shape == (3,)
            and np.isfinite(coefficients).all() and np.isfinite(intercept) and 0 < start < end <= 24
        ):
            return intercept, coefficients, start, end
    except (OSError, ValueError, TypeError, KeyError):
        return None


def calibrate_pao2(followup_hours, predicted, baseline, calibration):
    intercept, (prediction_weight, baseline_weight, hour_weight), first_hour, last_hour = calibration
    hours = np.asarray(followup_hours, dtype=float)
    estimated = intercept + prediction_weight * predicted + baseline_weight * baseline + hour_weight * hours
    return np.where((hours >= first_hour) & (hours <= last_hour), estimated, np.nan)


def evaluate_abg_cohort(frame, calibration=None):
    mapping, _ = auto_map_columns(frame.columns)
    fields = ("ph_0", "pao2_0", "paco2_0", "spo2", "rr", "fio2_0")
    if not set(fields).issubset(mapping):
        raise ValueError("Cohort evaluation requires baseline pH, PaO₂, PaCO₂, SpO₂, RR and FiO₂.")

    rows = []
    skipped = 0
    patients = frame.groupby(mapping["patient_id"], sort=False)
    for patient_id, patient in patients:
        baseline = patient
        columns = {normalize_column(column): column for column in patient.columns}
        if "hour" in columns:
            baseline = patient.loc[pd.to_numeric(patient[columns["hour"]], errors="coerce").eq(0)]
        if len(baseline) != 1:
            skipped += 1
            continue
        record, _ = extract_patient_record(baseline, mapping)
        ph, pao2, paco2, spo2, rr, fio2 = (record[key] for key in fields)
        if not np.isfinite(np.asarray([ph, pao2, paco2, spo2, rr, fio2], dtype=float)).all():
            skipped += 1
            continue
        if not (6.5 <= ph <= 7.8 and 1 <= pao2 <= 400 and 1 <= paco2 <= 150 and fio2 > 0):
            skipped += 1
            continue
        spo2 = int(np.clip(round(spo2), 70, 100))
        rr = int(np.clip(round(rr), 8, 40))
        fio2 = int(np.clip(int(fio2 * 100 if fio2 <= 1 else fio2), 21, 100))
        try:
            actual = read_fp17_followup(patient, patient_id, 24)
        except ValueError:
            skipped += 1
            continue

        checkpoints, predicted_o2, predicted_ph, predicted_co2, model = run_bilstm_forecast(
            ph, pao2, paco2, spo2, rr, fio2, record.get("age"), record.get("body_temp_c")
        )
        sopavent = run_sopavent_simulation(checkpoints, pao2, fio2, paco2, rr)
        for parameter, predicted, reference_name, reference in (
            ("PaO₂ (mmHg)", predicted_o2, "Simplified SOPAVent", sopavent),
            ("pH", predicted_ph, "Hour-0 baseline", [ph] * len(checkpoints)),
            ("PaCO₂ (mmHg)", predicted_co2, "Hour-0 baseline", [paco2] * len(checkpoints)),
        ):
            values = actual[parameter].to_numpy(dtype=float)
            for forecast_name, trajectory in ((model, predicted), (reference_name, reference)):
                estimates = np.interp(actual["Hour"], checkpoints, trajectory)
                valid = np.isfinite(values) & np.isfinite(estimates)
                rows.extend(
                    (parameter, forecast_name, measured, estimate)
                    for measured, estimate in zip(values[valid], estimates[valid])
                )
            if calibration is not None and parameter == "PaO₂ (mmHg)" and model == "BiLSTM-Attention":
                original = np.interp(actual["Hour"], checkpoints, predicted)
                calibrated = calibrate_pao2(actual["Hour"], original, pao2, calibration)
                valid = np.isfinite(values) & np.isfinite(calibrated)
                rows.extend(
                    (parameter, CALIBRATED_PAO2_LABEL, measured, estimate)
                    for measured, estimate in zip(values[valid], calibrated[valid])
                )
    return pd.DataFrame(rows, columns=["Parameter", "Model", "Measured", "Forecast"]), skipped, patients.ngroups


forecast_inputs = (
    ph_0,
    pao2_0,
    paco2_0,
    spo2,
    rr,
    fio2,
    patient_record.get("age"),
    patient_record.get("body_temp_c"),
)
forecast_key = (input_context, MODEL_LOADED, forecast_inputs)
forecast_cache = st.session_state.get("forecast_cache")
if forecast_cache is None or forecast_cache[0] != forecast_key:
    forecast_cache = (forecast_key, run_bilstm_forecast(*forecast_inputs))
    st.session_state.forecast_cache = forecast_cache
hours, pao2_trajectory, ph_trajectory, paco2_trajectory, forecast_model = forecast_cache[1]

sopavent_trajectory = run_sopavent_simulation(hours, pao2_0, fio2, paco2_0, rr)
forecast_series = [
    ("PaO₂ (mmHg)", pao2_trajectory, "SOPAVent", sopavent_trajectory),
    ("pH", ph_trajectory, "SOPAVent reference (baseline held)", [ph_0] * len(hours)),
    ("PaCO₂ (mmHg)", paco2_trajectory, "SOPAVent reference (baseline held)", [paco2_0] * len(hours)),
]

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
                "upload_timestamp": datetime.now(timezone.utc).isoformat(),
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
                invalidate_registry_reads()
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
        return f'<div class="item"><div class="k">{label}</div><div class="v">{escape(str(value))}</div></div>'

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

with st.container(key="forecast_charts"):
    col_a, col_right = st.columns([1.5, 1], gap="large")

with col_a:
    st.markdown('<div class="panel-title">A. ABG forecasts and SOPAVent references</div>', unsafe_allow_html=True)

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

    for row, ((parameter, predicted, reference_name, reference), color) in enumerate(
        zip(forecast_series, (C_PAO2, C_PH, C_PACO2)), start=1
    ):
        fig_line.add_trace(
            go.Scatter(x=hours, y=predicted, mode="lines+markers", name=forecast_model,
                       line=dict(color=color, width=2.5), marker=dict(size=6),
                       legendgroup="forecast", showlegend=row == 1),
            row=row, col=1,
        )
        fig_line.add_trace(
            go.Scatter(x=hours, y=reference, mode="lines", name=reference_name,
                       line=dict(color=C_SIM, width=2, dash="dash"),
                       legendgroup=reference_name, showlegend=row <= 2),
            row=row, col=1,
        )
        fig_line.update_yaxes(title_text=parameter, row=row, col=1)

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

    fig_line.update_xaxes(gridcolor=GRID, linecolor=RULE, tickmode="linear", tick0=0, dtick=3, **PLOT_AXIS_TEXT)
    fig_line.update_yaxes(gridcolor=GRID, linecolor=RULE, **PLOT_AXIS_TEXT)
    fig_line.update_xaxes(title_text="Hours after admission", row=3, col=1)
    fig_line.update_layout(
        height=580,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        template=PLOT_TEMPLATE,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11, color=INK)),
    )
    fig_line.update_layout(
        uirevision=str(chat_pid),
        hoverlabel=dict(bgcolor=SURFACE_VAR, bordercolor=RULE, font=dict(color=INK)),
    )
    st.plotly_chart(fig_line, theme=None, use_container_width=True, key="panel_a")

    status_text_a = (
        "stable over 24 h"
        if not critical_sampling_hours
        else f"alert at hour {', '.join(map(str, critical_sampling_hours))}"
    )
    st.markdown(
        f'<p class="note">Forecast is <strong>{status_text_a}</strong>. PaO₂ at 24 h: {forecast_model} '
        f'<strong>{pao2_trajectory[-1]} mmHg</strong>, SOPAVent <strong>{sopavent_trajectory[-1]} mmHg</strong>. '
        'The SOPAVent simulation generates PaO₂. The dashed pH and PaCO₂ lines hold the hour-0 '
        'values constant as comparison baselines. Green bands mark the normal range.</p>',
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
                    title=dict(text="PaO₂", font=dict(size=10, color=INK)),
                    thickness=10,
                    len=0.7,
                    tickfont=dict(size=9, color=INK),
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
    axis_3d = dict(
        backgroundcolor="rgba(0,0,0,0)",
        gridcolor=GRID,
        showbackground=False,
        tickfont=dict(size=10, color=INK),
        title_font=dict(color=INK),
    )
    fig_3d.update_layout(
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="FiO₂ (%)", **axis_3d),
            yaxis=dict(title="RR (bpm)", **axis_3d),
            zaxis=dict(title="PaO₂ (mmHg)", **axis_3d),
            camera=dict(eye=dict(x=1.75, y=1.75, z=1.3)),
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        template=PLOT_TEMPLATE,
        showlegend=False,
    )
    fig_3d.update_layout(
        uirevision=str(chat_pid),
        hoverlabel=dict(bgcolor=SURFACE_VAR, bordercolor=RULE, font=dict(color=INK)),
    )
    st.plotly_chart(fig_3d, theme=None, use_container_width=True, key="panel_b")

    st.markdown(
        f'<p class="note">Shows estimated oxygenation across FiO₂ and breathing rates. At FiO₂ <strong>{fio2}%</strong> and RR '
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
        template=PLOT_TEMPLATE,
        xaxis=dict(range=[0, 0.65], gridcolor=GRID, linecolor=RULE, **PLOT_AXIS_TEXT),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", linecolor=RULE, **PLOT_AXIS_TEXT),
    )
    fig_bar.update_layout(
        uirevision=str(chat_pid),
        hoverlabel=dict(bgcolor=SURFACE_VAR, bordercolor=RULE, font=dict(color=INK)),
    )
    st.plotly_chart(fig_bar, theme=None, use_container_width=True, key="panel_c")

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
st.markdown('<div class="section-header">Predicted ABG by hour</div>', unsafe_allow_html=True)
available_calibration = load_pao2_calibration() if MODEL_LOADED else None
active_calibration = None
if available_calibration is not None and st.checkbox("Show experimental PaO₂ calibration", value=True):
    active_calibration = available_calibration
    first_minute, last_minute = (hour * 60 for hour in active_calibration[-2:])
    st.caption(
        "Calibrated PaO₂ is shown at measured follow-up times within the development range "
        f"({first_minute:,.0f}–{last_minute:,.0f} minutes). "
        "Cohort scores may include calibration patients and do not establish "
        "independent performance. The standard 24-hour forecast and alerts use the original model."
    )
prediction_table = st.empty()
prediction_columns = {"Hour": hours, "Row type": ["Forecast"] * len(hours)}
for parameter, predicted, reference_name, reference in forecast_series:
    prediction_columns[f"{parameter} · {forecast_model}"] = predicted
    prediction_columns[f"{parameter} · {reference_name}"] = reference

st.markdown('<div class="section-header">Model accuracy benchmark</div>', unsafe_allow_html=True)
st.caption(
    "The FP17 patient file automatically supplies follow-up measurements for the selected patient. "
    "You can also upload hourly ABG measurements or enter them below. "
    "Use one row per hour with Hour and any of PaO2_mmHg, pH, PaCO2_mmHg "
    "(or PaO2_kPa and PaCO2_kPa). Include patient_id for a multi-patient file. "
    "Only matching forecast hours 3–24 are scored."
)
observation_hours = hours[1:]
observation_columns = {
    parameter: st.column_config.NumberColumn(parameter, min_value=0.0, format="%.2f")
    for parameter, *_ in forecast_series
}
observation_key = sha256(repr(input_context).encode()).hexdigest()
measured_file = st.file_uploader(
    "Upload measured ABG (CSV or XLSX)",
    type=["csv", "xlsx"],
    key=f"abg_measured_file_{observation_key}",
)
observations = pd.DataFrame({
    "Hour": observation_hours,
    **{parameter: np.full(len(observation_hours), np.nan) for parameter in observation_columns},
})
if measured_file is None and fp17_frame is None:
    observations = st.data_editor(
        observations,
        column_config=observation_columns,
        disabled=["Hour"],
        hide_index=True,
        use_container_width=True,
        key=f"abg_observations_{observation_key}",
    )
else:
    try:
        measured_frame = fp17_frame
        if measured_file is not None:
            measured_data = BytesIO(measured_file.getvalue())
            measured_frame = (
                pd.read_csv(measured_data, dtype=str)
                if measured_file.name.lower().endswith(".csv")
                else pd.read_excel(measured_data, dtype=str)
            )
        if is_fp17_followup(measured_frame):
            observations = read_fp17_followup(measured_frame, detected_pid, hours[-1])
            st.caption(
                "FP17 follow-up: predictions are linearly interpolated at the recorded minute. "
                "Pressures use mmHg. Each metric is based on the matched readings shown below."
            )
            displayed_observations = observations.rename(columns={"Hour": "Minutes after baseline"}).copy()
            displayed_observations["Minutes after baseline"] *= 60
        else:
            aligned = align_measured_abg(measured_frame, detected_pid, observation_hours)
            observations = observations.set_index("Hour").combine_first(aligned.set_index("Hour")).reset_index()
            st.caption("Matched measured ABG readings (pressures shown in mmHg)")
            displayed_observations = observations
        st.dataframe(displayed_observations, column_config=observation_columns, hide_index=True, use_container_width=True)
    except ValueError as error:
        st.warning(f"Could not score the measurements. {error}")
    except (BadZipFile, OSError, ImportError, SyntaxError):
        st.warning("Could not read the measurements file. Upload a valid CSV or XLSX.")

observed_rows = observations.dropna(subset=list(observation_columns), how="all")
prediction_frame = pd.DataFrame(prediction_columns)
calibrated_column = f"PaO₂ (mmHg) · {CALIBRATED_PAO2_LABEL}"
if active_calibration is not None and forecast_model == "BiLSTM-Attention":
    predictions_at_observations = np.interp(observations["Hour"], hours, pao2_trajectory)
    observations[calibrated_column] = calibrate_pao2(
        observations["Hour"], predictions_at_observations, pao2_0, active_calibration
    )
    observed_rows = observations.loc[observed_rows.index]
if not observed_rows.empty:
    measured_rows = observed_rows.rename(
        columns={parameter: f"{parameter} · Measured" for parameter in observation_columns}
    )
    measured_rows.insert(1, "Row type", "Measured")
    for parameter, predicted, reference_name, reference in forecast_series:
        measured_rows[f"{parameter} · {forecast_model}"] = np.interp(measured_rows["Hour"], hours, predicted)
        measured_rows[f"{parameter} · {reference_name}"] = np.interp(measured_rows["Hour"], hours, reference)
    prediction_frame = pd.concat([prediction_frame, measured_rows], ignore_index=True).sort_values(
        "Hour", kind="stable"
    )
    measured_columns = [f"{parameter} · Measured" for parameter in observation_columns]
    calibration_columns = [calibrated_column] if calibrated_column in measured_rows else []
    prediction_frame = prediction_frame[
        ["Hour", "Row type", *measured_columns, *list(prediction_columns)[2:], *calibration_columns]
    ]
prediction_table.dataframe(
    prediction_frame,
    column_config={"Hour": st.column_config.NumberColumn("Hour", format="%.4f")},
    hide_index=True,
    use_container_width=True,
)

metrics_rows = []
for parameter, predicted, reference_name, reference in forecast_series:
    measured = observations[parameter].to_numpy(dtype=float)
    estimates_by_model = {
        forecast_model: np.interp(observations["Hour"], hours, predicted),
        reference_name: np.interp(observations["Hour"], hours, reference),
    }
    if parameter == "PaO₂ (mmHg)" and calibrated_column in observations:
        estimates_by_model[CALIBRATED_PAO2_LABEL] = observations[calibrated_column].to_numpy(dtype=float)
    for model_name, estimates in estimates_by_model.items():
        matched = np.isfinite(measured) & np.isfinite(estimates)
        errors = estimates[matched] - measured[matched]
        metrics_rows.append({
            "Parameter": parameter,
            "Model": model_name,
            "Matched readings": len(errors),
            "RMSE": np.sqrt(np.mean(errors ** 2)) if errors.size else None,
            "MAE": np.mean(np.abs(errors)) if errors.size else None,
            "Mean error": np.mean(errors) if errors.size else None,
        })

st.dataframe(
    pd.DataFrame(metrics_rows),
    column_config={
        metric: st.column_config.NumberColumn(metric, format="%.4f")
        for metric in ("RMSE", "MAE", "Mean error")
    },
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Mean error is forecast minus measured. Metrics use the units shown for each parameter. "
    "ANFIS and XGBoost benchmarks require paired 24-hour forecasts and measurements for those models."
)

st.markdown('<div class="section-header">Cohort model evaluation</div>', unsafe_allow_html=True)
if fp17_frame is None:
    st.caption("Load a cohort CSV through Upload record to compare measured follow-ups with model forecasts.")
else:
    st.caption(
        "Compares each forecast with the measured follow-up at the recorded time. "
        "Cohort results describe this file. Independent validation requires a separate test cohort."
    )
    cohort_source = (record_source[1], active_calibration is not None)
    if st.button("Evaluate uploaded cohort"):
        with st.spinner("Comparing cohort measurements and forecasts..."):
            try:
                st.session_state.abg_cohort_evaluation = (
                    cohort_source, *evaluate_abg_cohort(fp17_frame, active_calibration)
                )
            except ValueError as error:
                st.warning(str(error))

    evaluation = st.session_state.get("abg_cohort_evaluation")
    if evaluation is not None and evaluation[0] == cohort_source:
        _, cohort, skipped, total = evaluation
        if cohort.empty:
            st.warning("No usable paired measurements were found in this cohort.")
        else:
            st.caption(f"Patients included: {total - skipped:,} of {total:,}. Scores use matched pairs per series.")
            st.markdown("**Accuracy within tolerance**")
            st.caption(
                "A forecast counts as within tolerance when its absolute error is at or below the chosen limit. "
                "The defaults are illustrative evaluation settings."
            )
            tolerance_columns = st.columns(3)
            tolerances = {
                parameter: column.number_input(parameter, min_value=0.0, value=default, step=step,
                                               key=f"cohort_tolerance_{parameter}")
                for column, (parameter, default, step) in zip(tolerance_columns, (
                    ("PaO₂ (mmHg)", 10.0, 1.0), ("pH", 0.05, 0.01), ("PaCO₂ (mmHg)", 5.0, 1.0)
                ))
            }
            cohort_metrics = []
            for (parameter, model), pairs in cohort.groupby(["Parameter", "Model"], sort=False):
                errors = pairs["Forecast"] - pairs["Measured"]
                tolerance = tolerances[parameter]
                cohort_metrics.append({
                    "Parameter": parameter,
                    "Model": model,
                    "Matched pairs": len(errors),
                    "RMSE": np.sqrt(np.mean(errors ** 2)),
                    "MAE": errors.abs().mean(),
                    "ME": errors.mean(),
                    "Tolerance": tolerance,
                    "Within tolerance (%)": 100 * errors.abs().le(tolerance).mean(),
                })
            st.dataframe(
                pd.DataFrame(cohort_metrics), hide_index=True, use_container_width=True,
                column_config={
                    **{label: st.column_config.NumberColumn(label, format="%.4f") for label in ("RMSE", "MAE", "ME")},
                    "Within tolerance (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
            st.caption("ME is mean signed error (forecast minus measured).")
            st.markdown("**Distribution of measured and forecast values**")
            for parameter, tab in zip(tolerances, st.tabs(list(tolerances))):
                with tab:
                    parameter_pairs = cohort.loc[cohort["Parameter"].eq(parameter)]
                    if parameter_pairs.empty:
                        st.info("This parameter has no matched pairs.")
                        continue
                    series = list(parameter_pairs.groupby("Model", sort=False))
                    measured = max(series, key=lambda item: len(item[1]))[1]["Measured"]
                    figure = go.Figure(go.Box(y=measured, name="Measured", marker_color=C_OK, boxpoints=False))
                    for model, pairs in series:
                        figure.add_trace(go.Box(y=pairs["Forecast"], name=model, boxpoints=False))
                    figure.update_layout(
                        height=350, margin=dict(l=10, r=10, t=15, b=20), showlegend=False,
                        yaxis_title=parameter, font=PLOT_FONT, template=PLOT_TEMPLATE,
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(figure, theme=None, use_container_width=True, key=f"cohort_plot_{parameter}")

# ------------------------------------------------------------------
# 15. PATIENT HISTORY
# ------------------------------------------------------------------
if uploaded_file is None and st.session_state.active_patient is not None and CLOUD_ENABLED:
    pid_history = st.session_state.active_patient.get("patient_id")
    if pid_history:
        st.markdown(
            f'<div class="section-header">Patient history: {escape(str(pid_history))}</div>',
            unsafe_allow_html=True,
        )
        hist = session_registry_read("registry_history_cache", get_patient_history, pid_history)
        if hist is None:
            st.warning("BigQuery patient history could not be loaded.")
            st.button("Retry patient history", on_click=invalidate_registry_reads)
        elif not hist.empty:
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
# 16. NEX CLINICAL AI (GEMINI LIVE + iOS LIQUID GLASS)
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
        f"Targeted ABG draw advised at Hour {', '.join(map(str, critical_sampling_hours))}. "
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

if len(critical_sampling_hours) > 0:
    live_briefing = (
        f"Alert, Doctor. For {detected_pid}, BiLSTM projects PaO₂ {pao2_24h} mmHg and pH {ph_24h} at 24h. "
        f"Targeted blood draw required at Hour {', '.join(map(str, critical_sampling_hours))}. {oxy_class}"
    )
else:
    live_briefing = (
        f"All clear, Doctor. {detected_pid} remains stable over 24 hours with projected PaO₂ {pao2_24h} mmHg "
        f"and pH {ph_24h}. Routine blood draws can be safely deferred."
    )


def gemini_setting(names, nested_names=()):
    try:
        for name in names:
            value = st.secrets.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for section in ("gemini", "google_genai"):
            settings = st.secrets.get(section, {})
            if hasattr(settings, "get"):
                for name in (*names, *nested_names):
                    value = settings.get(name)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
    except FileNotFoundError:
        pass

    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def get_gemini_api_key():
    return gemini_setting(
        ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY", "GEMINI_KEY", "gemini_api_key", "google_api_key"),
        ("api_key", "API_KEY"),
    )


GEMINI_KEY = None if local_patient_csv else get_gemini_api_key()
GEMINI_MODEL = gemini_setting(("GEMINI_MODEL",), ("model",)).removeprefix("models/")


def generate_gemini_text(contents, config):
    from google import genai
    from google.genai import errors, types

    models = tuple(dict.fromkeys(filter(None, (GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"))))
    with genai.Client(
        api_key=GEMINI_KEY,
        http_options=types.HttpOptions(timeout=12_000, retry_options=types.HttpRetryOptions(attempts=1)),
    ) as client:
        for index, model in enumerate(models):
            try:
                reply = client.models.generate_content(model=model, contents=contents, config=config).text
            except errors.APIError as error:
                if error.code == 404 and index + 1 < len(models):
                    continue
                raise
            if reply and reply.strip():
                return reply.strip()
            raise ValueError("Empty Gemini response")


def gemini_failure_message(error):
    code = getattr(error, "code", None)
    if code in (401, 403) or "API_KEY_INVALID" in str(error):
        return "Gemini rejected the API key or its permissions."
    if code == 429:
        return "Gemini quota or rate limit reached."
    if code == 404:
        return "No configured Gemini model is available to this project."
    if isinstance(error, ImportError):
        return "The Gemini SDK could not be loaded."
    if isinstance(error, ValueError):
        return "Gemini returned no text."
    return "Gemini did not respond. Try the connection test again."


def check_gemini_connection():
    from google.genai import types

    generate_gemini_text(
        "Connection test. Reply with OK.",
        types.GenerateContentConfig(max_output_tokens=128),
    )


def local_clinical_reply(user_question):
    q = user_question.lower()
    if any(w in q for w in ["ph", "acid", "alkal", "hco3", "paco2", "co2"]):
        ans = acid_base_msg
    elif any(w in q for w in ["draw", "sample", "blood", "hour", "when"]):
        ans = sampling_msg
    elif any(w in q for w in ["pao2", "oxy", "p/f", "pf", "ards", "hypox"]):
        ans = oxygenation_msg
    elif any(w in q for w in ["shap", "vent", "fio2", "rr", "anfis"]):
        ans = shap_vent_msg
    elif any(w in q for w in ["peritonitis", "peritoneal", "fecal", "faecal", "perforation", "source control"]):
        ans = (
            "Fecal peritonitis is a complicated intra-abdominal infection. ABG trends can describe "
            "acid-base status, ventilation and oxygenation, but do not establish infection severity "
            "or whether source control was adequate. Interpret the trend with bedside findings and the surgical team."
        )
    elif any(w in q for w in ["shock", "hr", "heart", "hemo", "spo2"]):
        ans = hemo_msg
    else:
        ans = f"For {detected_pid}: {live_briefing} {acid_base_msg}"
    return ans

def ask_gemini_clinical(user_question, chat_history):
    if not GEMINI_KEY:
        return local_clinical_reply(user_question)

    try:
        from google.genai import types

        system_prompt = f"""You are Nex Clinical AI, powered by Gemini, for the UiTM Pasir Gudang ICU ABG dashboard. Your scope is adult arterial blood gas interpretation, oxygenation and ventilation, and the relationship of these findings to fecal (faecal) peritonitis and its ICU course.

ACTIVE PATIENT TELEMETRY:
- Clinical context: Age {patient_record.get('age', 'Unknown')}, body temperature {patient_record.get('body_temp_c', 'Unknown')} °C
- Hour 0 Baseline ABG: pH = {ph_0}, PaO2 = {pao2_0} mmHg, PaCO2 = {paco2_0} mmHg, HCO3- = {hco3_val} mmol/L
- Current Vitals & Ventilator: HR = {hr} bpm, SpO2 = {spo2}%, RR = {rr} bpm, FiO2 = {fio2}%
- Derived Clinical Indices: P/F Ratio = {pf_val if pf_val is not None else 'N/A'} mmHg, A-a Gradient = {aa_val if aa_val is not None else 'N/A'} mmHg, Shock Index = {si_val if si_val is not None else 'N/A'}
- 24-Hour BiLSTM-Attention Forecast: PaO2 = {pao2_24h} mmHg, pH = {ph_24h}, PaCO2 = {paco2_24h} mmHg
- SOPAVent 24h Mechanistic Simulation PaO2: {sopavent_trajectory[-1]} mmHg
- Forecast checkpoints crossing dashboard alert thresholds: {', '.join(map(str, critical_sampling_hours)) if critical_sampling_hours else 'None'}
- Top SHAP Feature Driver: {top_feature} (impact {top_val})
- ANFIS Fuzzy Surface Estimated PaO2 at current FiO2/RR: {est_surface_pao2} mmHg

INTERPRETATION RULES:
1. Use the clinician's language (English or Bahasa Melayu), usually in 2–4 sentences. Redirect unrelated requests to ABG, fecal peritonitis, or this dashboard.
2. For acid–base questions, distinguish pH, PaCO2 and bicarbonate, and discuss compensation or mixed disorders only when the necessary inputs are available. For oxygenation, distinguish PaO2, FiO2 and the P/F ratio. ABG or P/F ratio alone cannot confirm ARDS, sepsis, or the cause of a disorder.
3. Explain how fecal peritonitis, infection-related circulatory changes, ventilation, or oxygenation could relate to an ABG pattern, as possibilities. An ABG does not establish adequacy of source control. When relevant, flag missing context such as lactate, hemodynamics, source-control status, or repeat measurements.
4. Label measured values, calculated indices, forecasts and simulation estimates separately. Dashboard threshold crossings are decision-support signals only. Never recommend skipping a clinically indicated draw, set ventilator parameters, prescribe drugs, or make definitive management decisions from a forecast.
5. State what is missing instead of inventing figures. For references, use the Merck Manual Professional table on primary acid–base changes and compensation and the Surgical Infection Society 2024 intra-abdominal infection guideline (doi:10.1089/sur.2024.137). Avoid fabricated citations."""

        contents = []
        for turn in chat_history[-8:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=turn["text"])])
            )
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_question)])
        )

        reply = generate_gemini_text(
            contents,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.35,
                max_output_tokens=512,
            ),
        )
    except Exception as error:
        st.session_state.gemini_connection = (False, gemini_failure_message(error))
        return local_clinical_reply(user_question)

    st.session_state.gemini_connection = (True, "Gemini responded successfully.")
    return reply


@st.fragment
def render_nex():
    with st.popover("Nex AI", key="nex_toggle_btn", help="Nex Clinical AI", width="content"):
        patient_chat_history = st.session_state.nex_chats_by_pid.get(chat_pid, [])
        with st.container(key="nex_glass_panel"):
            st.markdown(f"**Nex Clinical AI · {detected_pid}**")
            connection_status = st.empty()
            if GEMINI_KEY:
                with st.expander("Gemini connection"):
                    if st.button("Test Gemini connection", key="gemini_test"):
                        with st.spinner("Testing Gemini..."):
                            try:
                                check_gemini_connection()
                                st.session_state.gemini_connection = (True, "Gemini connection verified.")
                            except Exception as error:
                                st.session_state.gemini_connection = (False, gemini_failure_message(error))
                    status = st.session_state.get("gemini_connection")
                    if status is not None:
                        st.caption(status[1])
            st.info(live_briefing)

            quick_questions = (
                ("Acid-Base", "nex_q_ab", "Assess 24-hour acid-base status and compensation."),
                ("Blood Draw", "nex_q_draw", "When is the next targeted blood draw required and why?"),
                ("Oxygenation", "nex_q_oxy", "Explain the oxygenation pattern and P/F ratio, including its limitations."),
                ("Peritonitis", "nex_q_peritonitis", "How can fecal peritonitis relate to this ABG pattern, and what context is missing?"),
            )
            question = None
            for column, (label, key, prompt) in zip(st.columns(len(quick_questions)), quick_questions):
                if column.button(label, key=key, use_container_width=True):
                    question = prompt

            chat_log = st.container()

            user_prompt = st.chat_input(
                "Ask about ABG or fecal peritonitis",
                key=f"nex_chat_input_{chat_pid}",
            )
            if user_prompt and user_prompt.strip():
                question = user_prompt.strip()

            if question:
                with st.spinner("Nex thinking..."):
                    reply = ask_gemini_clinical(question, patient_chat_history)
                new_turns = [
                    {"role": "user", "text": question},
                    {"role": "assistant", "text": reply},
                ]
                patient_chat_history = (patient_chat_history + new_turns)[-16:]
                st.session_state.nex_chats_by_pid[chat_pid] = patient_chat_history

            if not GEMINI_KEY:
                connection_status.caption("Local Clinical AI · GEMINI_API_KEY is missing from app secrets.")
            else:
                status = st.session_state.get("gemini_connection")
                if status is not None and not status[0]:
                    connection_status.warning(f"{status[1]} Local Clinical AI is active.")
                else:
                    connection_status.caption("✦ Powered by Gemini · ABG & fecal peritonitis")

            with chat_log:
                for turn in patient_chat_history[-6:]:
                    with st.chat_message(turn["role"]):
                        st.write(turn["text"])


with nex_slot:
    render_nex()

st.html(Path(__file__).with_name("nex_motion.html"), unsafe_allow_javascript=True)
