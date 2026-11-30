import os
import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ==========================================
# 1. KONFIGURASI HALAMAN & STATE TEMA
# ==========================================
st.set_page_config(
    page_title="ICU Blood Gas Forecast | CDSS",
    page_icon="nex_logo.png",
    layout="wide",
    initial_sidebar_state="collapsed"
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# ==========================================
# 2. BUTANG BULAT DARK / LIGHT MODE (ATAS KANAN)
# ==========================================
theme_icon = "🌙" if st.session_state.dark_mode else "💡"
if st.button(theme_icon, key="theme_toggle_btn", help="Tukar Dark / Light Mode"):
    st.session_state.dark_mode = not st.session_state.dark_mode
    st.rerun()

# ==========================================
# 3. PALET WARNA DINAMIK (DARK VS LIGHT)
# ==========================================
if st.session_state.dark_mode:
    BG_MAIN = "#0B1120"
    BG_SIDEBAR = "#0F172A"
    BG_CARD = "#131C31"
    BG_ALERT = "#2A1215"
    BORDER_COLOR = "#1E293B"
    TEXT_PRIMARY = "#F8FAFC"
    TEXT_SECONDARY = "#94A3B8"
    ALERT_TEXT = "#FCA5A5"
    ALERT_BORDER = "#EF4444"
    BTN_BG = "#1E293B"
    PLOTLY_TEMPLATE = "plotly_dark"
    GRID_COLOR = "#1E293B"
else:
    BG_MAIN = "#F1F5F9"
    BG_SIDEBAR = "#FFFFFF"
    BG_CARD = "#FFFFFF"
    BG_ALERT = "#FEF2F2"
    BORDER_COLOR = "#CBD5E1"
    TEXT_PRIMARY = "#0F172A"
    TEXT_SECONDARY = "#475569"
    ALERT_TEXT = "#991B1B"
    ALERT_BORDER = "#DC2626"
    BTN_BG = "#FFFFFF"
    PLOTLY_TEMPLATE = "plotly_white"
    GRID_COLOR = "#E2E8F0"

# ==========================================
# 4. SUNTIKAN CSS GLOBAL & PENYELARASAN KAD
# ==========================================
st.markdown(f"""
<style>
    /* Latar belakang utama & sidebar */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {{
        background-color: {BG_MAIN} !important;
        color: {TEXT_PRIMARY} !important;
    }}

    header[data-testid="stHeader"] {{
        background-color: {BG_MAIN} !important;
    }}

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {{
        background-color: {BG_SIDEBAR} !important;
        border-right: 1px solid {BORDER_COLOR} !important;
    }}

    /* Butang bulat terapung di penjuru atas kanan */
    div.st-key-theme_toggle_btn {{
        position: fixed !important;
        top: 56px !important;
        right: 16px !important;
        z-index: 999999 !important;
        width: auto !important;
    }}

    div.st-key-theme_toggle_btn button {{
        width: 42px !important;
        height: 42px !important;
        min-height: 42px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        background-color: {BTN_BG} !important;
        border: 1.5px solid {BORDER_COLOR} !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25) !important;
        font-size: 20px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: transform 0.2s ease !important;
    }}

    div.st-key-theme_toggle_btn button:hover {{
        transform: scale(1.1);
        border-color: #38BDF8 !important;
    }}

    /* Tipografi umum */
    h1, h2, h3, h4, h5, h6, p, label, li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] span {{
        color: {TEXT_PRIMARY} !important;
    }}

    .sub-caption {{
        color: {TEXT_SECONDARY} !important;
        font-size: 0.92rem;
        margin-bottom: 12px;
    }}

    .section-title {{
        color: {TEXT_PRIMARY} !important;
        font-size: 1.15rem;
        font-weight: 700;
        margin-top: 18px;
        margin-bottom: 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid {BORDER_COLOR};
    }}

    /* Pil Pengesan Peranti */
    .device-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: {BG_CARD};
        border: 1px solid {BORDER_COLOR};
        color: {TEXT_PRIMARY};
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 10px;
    }}

    /* Kotak Amaran Klinikal */
    .clinical-alert-box {{
        background-color: {BG_ALERT};
        border-left: 4px solid {ALERT_BORDER};
        border-top: 1px solid {BORDER_COLOR};
        border-right: 1px solid {BORDER_COLOR};
        border-bottom: 1px solid {BORDER_COLOR};
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 16px;
    }}
    .clinical-alert-title {{
        color: {ALERT_TEXT} !important;
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 6px;
    }}
    .clinical-alert-desc {{
        color: {TEXT_PRIMARY} !important;
        font-size: 0.9rem;
        line-height: 1.45;
    }}

    /* Kad KPI & Derived Parameters */
    .kpi-card {{
        background-color: {BG_CARD};
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 10px;
    }}
    .kpi-label {{
        color: {TEXT_SECONDARY} !important;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 4px;
    }}
    .kpi-value {{
        color: {TEXT_PRIMARY} !important;
        font-size: 1.85rem;
        font-weight: 800;
    }}
    .kpi-unit {{
        color: {TEXT_SECONDARY} !important;
        font-size: 0.9rem;
        font-weight: 500;
    }}

    /* Jadual Benchmark */
    .bench-table {{
        width: 100%;
        border-collapse: collapse;
        background-color: {BG_CARD};
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid {BORDER_COLOR};
        margin-bottom: 80px;
    }}
    .bench-table th {{
        background-color: {BG_SIDEBAR};
        color: {TEXT_PRIMARY} !important;
        text-align: left;
        padding: 12px;
        font-size: 0.85rem;
        border-bottom: 1px solid {BORDER_COLOR};
    }}
    .bench-table td {{
        color: {TEXT_PRIMARY} !important;
        padding: 12px;
        font-size: 0.85rem;
        border-bottom: 1px solid {BORDER_COLOR};
    }}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. SIDEBAR: PATIENT REGISTRY & UPLOAD
# ==========================================
with st.sidebar:
    st.markdown("### 🏥 Patient Registry")
    st.caption("Connected to BigQuery (2017 Cohort)")
    uploaded_file = st.file_uploader("Upload CSV / XLSX Telemetry", type=["csv", "xlsx"])
    patient_id = st.selectbox("Select Patient ID", ["ICU-FP17-001", "ICU-FP17-002", "ICU-FP17-003"])
    st.divider()
    fio2_val = st.slider("FiO₂ Setting (%)", 21, 100, 35)
    rr_val = st.slider("Respiratory Rate (bpm)", 8, 40, 15)

# ==========================================
# 6. HEADER & DEVICE DETECTION BADGE
# ==========================================
st.markdown("## ICU blood gas forecast")
st.markdown(
    '<div class="sub-caption">Fecal peritonitis ABG forecasting framework, 2017 cohort.<br>'
    'Faculty of Electrical Engineering, UiTM Pasir Gudang.</div>',
    unsafe_allow_html=True
)

st.markdown('<div id="device-pill-container"><div class="device-badge">🟢 Detecting device...</div></div>', unsafe_allow_html=True)

components.html(f"""
<script>
    const parentDoc = window.parent.document;
    const container = parentDoc.getElementById('device-pill-container');
    if (container) {{
        const w = window.parent.innerWidth;
        const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || w <= 768;
        const label = isMobile ? `Phone · ${{w}}px` : `Desktop · ${{w}}px`;
        container.innerHTML = `<div class="device-badge"><span style="color:#10B981;">●</span> ${{label}}</div>`;
    }}
</script>
""", height=0, width=0)

# ==========================================
# 7. KEPUTUSAN RAMALAN 24-JAM & KPI
# ==========================================
st.markdown('<div class="section-title">24-hour forecast and sampling decision</div>', unsafe_allow_html=True)

st.markdown("""
<div class="clinical-alert-box">
    <div class="clinical-alert-title">Targeted blood draw recommended at hour 18, 21, 24</div>
    <div class="clinical-alert-desc">
        The forecast crosses an alert limit at these hours: PaO₂ below 70 mmHg, pH outside 7.30 to 7.50, or PaCO₂ outside 30 to 50 mmHg.
    </div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="kpi-card"><div class="kpi-label">PaO₂ at 24 h</div><div class="kpi-value">86.84 <span class="kpi-unit">mmHg</span></div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="kpi-card"><div class="kpi-label">pH at 24 h</div><div class="kpi-value">7.24 <span class="kpi-unit">pH</span></div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="kpi-card"><div class="kpi-label">PaCO₂ at 24 h</div><div class="kpi-value">39.06 <span class="kpi-unit">mmHg</span></div></div>', unsafe_allow_html=True)

# Derived Biomarkers
st.markdown('<div class="section-title">Derived physiological biomarkers</div>', unsafe_allow_html=True)
d1, d2, d3, d4, d5 = st.columns(5)
biomarkers = [
    ("H⁺ (nmol/L)", "42.7"),
    ("HCO₃⁻ (mmol/L)", "23.3"),
    ("P/F ratio", "250.0"),
    ("A-a gradient", "111.0"),
    ("Shock index", "0.71")
]
for col, (lbl, val) in zip([d1, d2, d3, d4, d5], biomarkers):
    with col:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">{lbl}</div><div class="kpi-value" style="font-size:1.4rem;">{val}</div></div>', unsafe_allow_html=True)

# ==========================================
# 8. VISUALISASI & EXPLAINABLE AI (PLOTLY)
# ==========================================
st.markdown('<div class="section-title">Trajectory and explainability</div>', unsafe_allow_html=True)

hours = [0, 3, 6, 9, 12, 15, 18, 21, 24]
bilstm_pao2 = [87.5, 88.2, 87.9, 86.5, 85.4, 85.1, 85.8, 86.4, 86.84]
sopavent_pao2 = [87.5, 88.8, 89.5, 90.0, 90.3, 90.5, 90.6, 90.7, 90.8]

# Panel A: BiLSTM vs SOPAVent
st.markdown("**A. BiLSTM trajectory against SOPAVent**")
fig_traj = go.Figure()
fig_traj.add_trace(go.Scatter(x=hours, y=bilstm_pao2, mode="lines+markers", name="BiLSTM", line=dict(color="#38BDF8", width=3)))
fig_traj.add_trace(go.Scatter(x=hours, y=sopavent_pao2, mode="lines", name="SOPAVent", line=dict(color="#94A3B8", dash="dash")))
fig_traj.add_trace(go.Scatter(x=[18, 21, 24], y=[85.8, 86.4, 86.84], mode="markers", name="Draw recommended", marker=dict(color="#EF4444", size=11, symbol="x")))
fig_traj.update_layout(
    template=PLOTLY_TEMPLATE,
    height=300,
    margin=dict(l=10, r=10, t=20, b=10),
    font=dict(color=TEXT_PRIMARY),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(title="Hours after admission", color=TEXT_PRIMARY, gridcolor=GRID_COLOR),
    yaxis=dict(title="PaO₂ (mmHg)", color=TEXT_PRIMARY, gridcolor=GRID_COLOR),
    legend=dict(orientation="h", y=1.15, font=dict(color=TEXT_PRIMARY))
)
st.plotly_chart(fig_traj, use_container_width=True)

# Panel B & C
col_b, col_c = st.columns(2)
with col_b:
    st.markdown("**B. ANFIS fuzzy surface**")
    fio2_grid = np.linspace(21, 100, 20)
    rr_grid = np.linspace(10, 35, 20)
    F, R = np.meshgrid(fio2_grid, rr_grid)
    Z = 55 + 1.45 * F - 0.35 * R
    fig_3d = go.Figure(data=[go.Surface(z=Z, x=F, y=R, colorscale="Blues")])
    fig_3d.update_layout(
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        font=dict(color=TEXT_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(title="FiO₂ (%)", color=TEXT_PRIMARY, gridcolor=GRID_COLOR),
            yaxis=dict(title="RR (bpm)", color=TEXT_PRIMARY, gridcolor=GRID_COLOR),
            zaxis=dict(title="PaO₂ (mmHg)", color=TEXT_PRIMARY, gridcolor=GRID_COLOR)
        )
    )
    st.plotly_chart(fig_3d, use_container_width=True)

with col_c:
    st.markdown("**C. Feature importance (SHAP)**")
    features = ["Heart rate", "Resp. rate", "SpO₂ level", "FiO₂ setting"]
    impacts = [0.08, 0.30, 0.31, 0.43]
    fig_shap = go.Figure(go.Bar(x=impacts, y=features, orientation="h", marker_color="#2563EB"))
    fig_shap.update_layout(
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(color=TEXT_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Impact on prediction", color=TEXT_PRIMARY, gridcolor=GRID_COLOR),
        yaxis=dict(color=TEXT_PRIMARY, gridcolor=GRID_COLOR)
    )
    st.plotly_chart(fig_shap, use_container_width=True)

# ==========================================
# 9. JADUAL BENCHMARK MODEL
# ==========================================
st.markdown('<div class="section-title">Model accuracy benchmark</div>', unsafe_allow_html=True)
st.markdown("""
<table class="bench-table">
    <thead>
        <tr>
            <th>Algorithm</th>
            <th>Forecast type</th>
            <th>RMSE</th>
            <th>MAE</th>
            <th>Clinical impact</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><b>BiLSTM-Attention (Proposed)</b></td>
            <td>24h continuous</td>
            <td><b>0.2612</b></td>
            <td><b>0.2239</b></td>
            <td>Up to 75% draw reduction</td>
        </tr>
        <tr>
            <td>ANFIS (Literature)</td>
            <td>Fuzzy mapping</td>
            <td>0.2840</td>
            <td>0.2420</td>
            <td>Moderate</td>
        </tr>
        <tr>
            <td>SOPAVent (Mechanistic)</td>
            <td>Steady-state shunt</td>
            <td>0.3120</td>
            <td>0.2750</td>
            <td>Baseline guardrail</td>
        </tr>
        <tr>
            <td>XGBoost</td>
            <td>Static snapshot</td>
            <td>0.4210</td>
            <td>0.3500</td>
            <td>High variance</td>
        </tr>
    </tbody>
</table>
""", unsafe_allow_html=True)

# ==========================================
# 10. FLOATING NEX ASSISTANT BUTTON (LOGO NEX)
# ==========================================
logo_html = '<span style="font-size:22px;">🎙️</span>'
if os.path.exists("nex_logo.png"):
    with open("nex_logo.png", "rb") as f:
        b64_logo = base64.b64encode(f.read()).decode()
    logo_html = f'<img src="data:image/png;base64,{b64_logo}" style="width:46px; height:46px; object-fit:contain; border-radius:50%;">'

st.markdown(f"""
<style>
.nex-float-btn {{
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 99999;
    width: 60px;
    height: 60px;
    border-radius: 50%;
    background-color: #050811;
    border: 2px solid #00A3FF;
    box-shadow: 0 0 18px rgba(0, 163, 255, 0.65);
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
}}
</style>
<div class="nex-float-btn" title="Tap to talk to NEX">{logo_html}</div>
""", unsafe_allow_html=True)
