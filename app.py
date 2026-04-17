"""
FELAHA-Agent v4 — War Room Dashboard (UI/UX Fixed Edition)
==========================================================
Professional command-center interface for agricultural price prediction.

Tabs:
  1. Command Center — War Room with metrics, forecast chart, feature importance
  2. Validation Lab — Backtesting, model comparison, confidence bands, Money Slide
  3. What-If Analysis — Crisis simulator (5 scenarios) + overview table
  4. Agent Debate — Multi-agent discussion with pipeline flow and decision trace
  5. Arbitrage — Cross-city opportunity detector with gradient scoring

UI Philosophy: "Command Center, not News Site"
  - Dark green sidebar (military/intelligence feel)
  - Burnt orange accents for alerts
  - Clean white content area with subtle card depths
  - st.metric with deltas everywhere
  - st.spinner for loading states
  - st.expander for decision trace

v4 UI/UX Fixes:
  - FIXED: Syntax error in Tab 4 (broken list comprehension)
  - FIXED: Prediction chart smooth transition (no visual jump)
  - FIXED: Unified color palette (consistent Material Design greens)
  - FIXED: Bilingual labels (Arabic primary, French secondary)
  - FIXED: Removed redundant summary badges row
  - FIXED: Misleading "Live Ticker" renamed to "Market Overview"
  - FIXED: Confidence metric split into Lower/Upper for readability
  - FIXED: Money Slide reframed as savings (not loss)
  - FIXED: Arbitrage table cleaned (no emoji in dataframe)
  - FIXED: Welcome banner more concise
  - FIXED: Responsive column layouts
  - FIXED: Feature importance chart margin (auto-margin for Arabic)
  - FIXED: Proper empty states for all tabs
  - FIXED: Consistent sidebar section styling
  - FIXED: Chart hover templates bilingual
  - FIXED: Footer simplified
  - FIXED: .env.example added

Author: FELAHA-Agent Team | ENSAO 2026
"""

import streamlit as st
import json
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

import plotly.graph_objects as go
import plotly.express as px

# ── Local Imports ──────────────────────────────────────────────────────
from math_models import PricePredictor
from agent import (
    simulate_crisis_impact,
    apply_crisis_adjustment,
    get_available_crisis_types,
    build_system_prompt,
    build_analysis_prompt,
    build_crisis_analysis_prompt,
    run_local_analysis,
    CRISIS_SCENARIOS,
)

# ── Page Configuration (MUST be first Streamlit call) ─────────────────
st.set_page_config(
    page_title="FELAHA-Agent v4 — War Room",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
# DESIGN TOKENS (Unified Color Palette)
# ══════════════════════════════════════════════════════════════════════
# FIX #4: Unified Material Design color palette
COLOR = {
    "primary_dark":   "#1B5E20",   # Dark green (sidebar bg)
    "primary":        "#2E7D32",   # Medium green (accents)
    "primary_light":  "#4CAF50",   # Light green (charts, highlights)
    "primary_pale":   "#81C784",   # Pale green (subtle highlights)
    "primary_faint":  "#E8F5E9",   # Very faint green (backgrounds)
    "accent_dark":    "#E65100",   # Dark orange (crisis)
    "accent":         "#FF6D00",   # Bright orange (alerts)
    "accent_pale":    "#FFF3E0",   # Pale orange (warning bg)
    "text_dark":      "#1A1A1A",   # Primary text
    "text_medium":    "#424242",   # Secondary text
    "text_light":     "#757575",   # Tertiary text
    "text_muted":     "#9E9E9E",   # Muted text
    "bg_white":       "#FFFFFF",
    "bg_surface":     "#FAFAFA",
    "bg_card":        "#F5F5F5",
    "border":         "#E0E0E0",
    "border_green":   "#C8E6C9",
    "success":        "#2E7D32",
    "warning":        "#F9A825",
    "danger":         "#C62828",
    "info":           "#1565C0",
}

# ══════════════════════════════════════════════════════════════════════
# PRODUCT DISPLAY NAMES (Bilingual — FIX #5)
# ══════════════════════════════════════════════════════════════════════

PRODUCT_DISPLAY_NAMES = {
    "tomate":         "طماطم / Tomate",
    "pomme_de_terre": "بطاطا / Pomme de Terre",
    "oignon":         "بصل / Oignon",
    "carotte":        "جزر / Carotte",
    "courgette":      "كوسا / Courgette",
}

SEVERITY_COLORS = {
    "low":      COLOR["success"],
    "medium":   COLOR["warning"],
    "high":     COLOR["accent"],
    "critical": COLOR["danger"],
}

SEVERITY_LABELS = {
    "low":      "منخفض / Low",
    "medium":   "متوسط / Medium",
    "high":     "مرتفع / High",
    "critical": "حرج / Critical",
}

# ══════════════════════════════════════════════════════════════════════
# CUSTOM CSS — WAR ROOM THEME (v4 Unified)
# ══════════════════════════════════════════════════════════════════════

WAR_ROOM_CSS = f"""
<style>
    /* ── Global ─────────────────────────────────────── */
    .main .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 1rem;
        max-width: 1440px;
    }}

    /* ── Sidebar: Unified Dark Green ───────────────── */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {COLOR["primary_dark"]} 0%, #1A3A1A 50%, {COLOR["primary_dark"]} 100%);
        color: #E8F5E9;
    }}
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {{
        color: #C8E6C9 !important;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label {{
        color: {COLOR["primary_pale"]} !important;
    }}
    [data-testid="stSidebar"] [data-baseweb="select"] {{
        background-color: #1A2E1A !important;
        color: #E8F5E9 !important;
    }}
    [data-testid="stSidebar"] .stMetricLabel {{
        color: {COLOR["primary_pale"]} !important;
        font-size: 0.78rem;
    }}
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {{
        color: #C8E6C9 !important;
    }}

    /* ── Metric Cards: Clean with Depth ────────────── */
    [data-testid="stMetric"] {{
        background-color: {COLOR["bg_white"]};
        padding: 14px 18px;
        border-radius: 10px;
        border-left: 4px solid {COLOR["primary"]};
        box-shadow: 0 1px 6px rgba(0,0,0,0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(0,0,0,0.08);
    }}
    [data-testid="stMetricValue"] {{
        color: {COLOR["text_dark"]} !important;
        font-weight: 700 !important;
    }}
    [data-testid="stMetricDelta"] {{
        font-weight: 600 !important;
    }}

    /* ── Tabs: Pill Style ──────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 3px;
        background: {COLOR["primary_faint"]};
        border-radius: 10px;
        padding: 3px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 0.88rem;
        color: {COLOR["text_medium"]};
        background: transparent;
        transition: all 0.15s ease;
    }}
    .stTabs [aria-selected="true"] {{
        background: {COLOR["bg_white"]} !important;
        color: {COLOR["primary_dark"]} !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }}

    /* ── Alerts ────────────────────────────────────── */
    .stAlert {{
        border-radius: 8px;
        border-left: 4px solid;
    }}
    [data-baseweb="tag"] {{
        border-radius: 6px;
    }}

    /* ── Expander ──────────────────────────────────── */
    .streamlit-expanderHeader {{
        background-color: {COLOR["primary_faint"]};
        border-radius: 8px;
        font-weight: 600;
    }}

    /* ── Divider ───────────────────────────────────── */
    hr {{
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, {COLOR["border_green"]}, transparent);
        margin: 0.75rem 0;
    }}

    /* ── Crisis Badge ──────────────────────────────── */
    .crisis-badge {{
        background: linear-gradient(135deg, {COLOR["accent_dark"]}, {COLOR["accent"]});
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.82rem;
        display: inline-block;
        animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.7; }}
    }}

    /* ── Market Overview Bar ───────────────────────── */
    .ticker-bar {{
        background: linear-gradient(90deg, {COLOR["primary_dark"]}, #1A3A1A);
        color: #E8F5E9;
        padding: 10px 16px;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-bottom: 0.75rem;
        overflow-x: auto;
        white-space: nowrap;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: thin;
    }}
    .ticker-bar::-webkit-scrollbar {{
        height: 3px;
    }}
    .ticker-bar::-webkit-scrollbar-thumb {{
        background: {COLOR["primary"]};
        border-radius: 3px;
    }}
    .ticker-item {{
        display: inline-block;
        margin-right: 20px;
        padding: 3px 0;
    }}
    .ticker-up {{ color: #EF5350; font-weight: 700; }}
    .ticker-down {{ color: {COLOR["primary_light"]}; font-weight: 700; }}
    .ticker-stable {{ color: {COLOR["text_muted"]}; }}

    /* ── Welcome Banner (Compact) ──────────────────── */
    .welcome-banner {{
        background: {COLOR["primary_faint"]};
        border: 1px solid {COLOR["border_green"]};
        border-radius: 10px;
        padding: 12px 20px;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}

    /* ── Money Card (Savings-framed) ───────────────── */
    .money-card {{
        background: linear-gradient(135deg, {COLOR["primary_dark"]}, {COLOR["primary"]});
        color: white;
        padding: 18px;
        border-radius: 10px;
        margin: 6px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }}
    .money-card.accent {{
        background: linear-gradient(135deg, #1A3A1A, {COLOR["primary_light"]});
    }}
    .money-card.highlight {{
        background: linear-gradient(135deg, {COLOR["primary"]}, {COLOR["primary_light"]});
    }}
    .money-card h4 {{ margin: 0 0 6px 0; color: {COLOR["primary_pale"]}; font-size: 0.85rem; }}
    .money-card .amount {{
        font-size: 1.8rem;
        font-weight: 800;
        color: #ffffff;
    }}
    .money-card .sub {{
        font-size: 0.78rem;
        opacity: 0.8;
        margin-top: 4px;
    }}

    /* ── Weakness Box ──────────────────────────────── */
    .weakness-box {{
        background: {COLOR["accent_pale"]};
        border-left: 4px solid {COLOR["accent"]};
        padding: 14px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
    }}
    .weakness-box h4 {{ color: {COLOR["accent_dark"]}; margin: 0 0 6px 0; }}

    /* ── Report Box ───────────────────────────────── */
    .report-box {{
        background: {COLOR["bg_surface"]};
        border: 1px solid {COLOR["primary"]};
        border-radius: 8px;
        padding: 18px;
        font-family: 'Courier New', monospace;
        white-space: pre-wrap;
        font-size: 0.82rem;
        line-height: 1.5;
        max-height: 500px;
        overflow-y: auto;
    }}

    /* ── Sidebar Section Headers ───────────────────── */
    .sidebar-section {{
        color: {COLOR["primary_pale"]};
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 10px 0 4px 0;
        padding-bottom: 3px;
        border-bottom: 1px solid rgba(129,199,132,0.2);
    }}

    /* ── Sidebar Data Info ─────────────────────────── */
    .sidebar-data-info {{
        background: rgba(46,125,50,0.15);
        border-radius: 8px;
        padding: 10px 12px;
        margin-top: 6px;
        font-size: 0.73rem;
        color: {COLOR["primary_pale"]};
    }}

    /* ── Card Depth Containers ─────────────────────── */
    .card-depth {{
        background: {COLOR["bg_surface"]};
        border: 1px solid {COLOR["border"]};
        border-radius: 8px;
        padding: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}

    /* ── Trend Pill Badge ──────────────────────────── */
    .trend-pill {{
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.78rem;
    }}
    .trend-up {{ background: #FFEBEE; color: {COLOR["danger"]}; }}
    .trend-down {{ background: {COLOR["primary_faint"]}; color: {COLOR["success"]}; }}
    .trend-stable {{ background: #F5F5F5; color: {COLOR["text_light"]}; }}

    /* ── Pipeline Step ─────────────────────────────── */
    .pipeline-step {{
        border-left: 4px solid {COLOR["primary"]};
        padding: 10px 14px;
        margin: 6px 0;
        background: {COLOR["primary_faint"]};
        border-radius: 0 8px 8px 0;
    }}
    .pipeline-step-critic {{
        border-left: 4px solid {COLOR["accent"]};
        padding: 10px 14px;
        margin: 6px 0;
        background: {COLOR["accent_pale"]};
        border-radius: 0 8px 8px 0;
    }}
    .pipeline-step-final {{
        border-left: 4px solid {COLOR["primary_dark"]};
        padding: 10px 14px;
        margin: 6px 0;
        background: {COLOR["primary_faint"]};
        border-radius: 0 8px 8px 0;
    }}

    /* ── Health Dot ────────────────────────────────── */
    .health-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        animation: healthPulse 2s infinite;
    }}
    .health-green {{ background: {COLOR["success"]}; box-shadow: 0 0 6px rgba(46,125,50,0.4); }}
    .health-yellow {{ background: {COLOR["warning"]}; box-shadow: 0 0 6px rgba(249,168,37,0.4); }}
    .health-red {{ background: {COLOR["danger"]}; box-shadow: 0 0 6px rgba(198,40,40,0.4); }}
    @keyframes healthPulse {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.6; }}
    }}

    /* ── Progress Bar ──────────────────────────────── */
    .progress-track {{
        background: {COLOR["bg_card"]};
        border-radius: 8px;
        height: 10px;
        overflow: hidden;
    }}
    .progress-fill {{
        height: 100%;
        border-radius: 8px;
        transition: width 0.6s ease;
    }}

    /* ── Footer ────────────────────────────────────── */
    .app-footer {{
        text-align: center;
        padding: 16px 0 6px 0;
        margin-top: 1.5rem;
        border-top: 1px solid {COLOR["border_green"]};
        color: {COLOR["text_muted"]};
        font-size: 0.75rem;
    }}

    /* ── Step Number Circle ────────────────────────── */
    .step-number {{
        display: inline-block;
        width: 24px;
        height: 24px;
        line-height: 24px;
        text-align: center;
        border-radius: 50%;
        font-weight: 700;
        font-size: 0.78rem;
        margin-right: 8px;
        color: white;
    }}
    .step-green {{ background: {COLOR["primary"]}; }}
    .step-orange {{ background: {COLOR["accent"]}; }}
    .step-dark-green {{ background: {COLOR["primary_dark"]}; }}

    /* ── DataFrame Styling ─────────────────────────── */
    .stDataFrame {{
        border-radius: 8px;
        overflow: hidden;
    }}
</style>
"""

st.markdown(WAR_ROOM_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
# DATA LOADING & CACHING
# ══════════════════════════════════════════════════════════════════════

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@st.cache_data(show_spinner="جاري تحميل بيانات الأسعار...")
def load_data():
    """Load price data from JSON. Generate if not found."""
    prices_path = os.path.join(DATA_DIR, "prices.json")
    if os.path.exists(prices_path):
        with open(prices_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        return df

    # Auto-generate if missing
    with st.spinner("جاري توليد البيانات التركيبية (9,125 نقطة)..."):
        try:
            from data_generator import generate_synthetic_data
            df = generate_synthetic_data(days=365)
            os.makedirs(DATA_DIR, exist_ok=True)
            df.to_json(prices_path, orient='records', force_ascii=False, indent=2, date_format='iso')
            return df
        except Exception as e:
            st.error(f"فشل في تحميل أو توليد البيانات: {e}")
            return pd.DataFrame()


@st.cache_resource
def get_predictor():
    """Initialize the prediction engine."""
    return PricePredictor()


@st.cache_data
def get_products(df):
    return sorted(df['produit'].unique().tolist()) if len(df) > 0 else []


@st.cache_data
def get_cities(df, product):
    if len(df) == 0:
        return []
    return sorted(df[df['produit'] == product]['ville'].unique().tolist())


@st.cache_data
def get_product_city_df(df, product, city):
    if len(df) == 0:
        return pd.DataFrame()
    mask = (df['produit'] == product) & (df['ville'] == city)
    return df[mask].sort_values('date').reset_index(drop=True)


@st.cache_data
def run_backtest_cached(df, product, city, days_ahead):
    """Cached backtest results for ensemble model."""
    sub_df = get_product_city_df(df, product, city)
    if len(sub_df) < 50:
        return None
    predictor = get_predictor()
    result = predictor.backtest_model(
        lambda sub, da=days_ahead: predictor.ensemble_predict(sub, days_ahead=da),
        sub_df, days_ahead
    )
    return result


@st.cache_data
def run_full_backtest_cached(df, product, city, days_ahead):
    """Cached full backtest for all models."""
    sub_df = get_product_city_df(df, product, city)
    if len(sub_df) < 50:
        return None
    predictor = get_predictor()
    results = predictor.full_backtest(sub_df, days_ahead)
    return results if results else None


# ── Load Data ──────────────────────────────────────────────────────────
df = load_data()

# ══════════════════════════════════════════════════════════════════════
# SIDEBAR — Command & Control
# FIX #5: Bilingual labels
# FIX #12: Consistent section styling
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    # ── Logo & Title ────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 8px 0;">
        <h1 style="color:#81C784; font-size:1.5rem; margin:0;">🌾 FELAHA-Agent</h1>
        <p style="color:#66BB6A; font-size:0.78rem; margin:2px 0;">v4.0 — War Room Edition</p>
        <p style="color:#4CAF50; font-size:0.68rem;">ENSAO 2026 | نظام ذكاء الأسعار</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Section: Product & City Selection ───────────
    st.markdown('<div class="sidebar-section">📦 المنتج والمدينة</div>', unsafe_allow_html=True)

    products = get_products(df)
    if products:
        selected_product = st.selectbox(
            "المنتج / Produit",
            products,
            format_func=lambda x: PRODUCT_DISPLAY_NAMES.get(x, x),
        )
        cities = get_cities(df, selected_product)
        if cities:
            selected_city = st.selectbox("المدينة / Ville", cities)
        else:
            selected_city = "Casablanca"
    else:
        selected_product = "tomate"
        selected_city = "Casablanca"
        st.warning("لا توجد بيانات. شغّل data_generator.py أولاً.")

    st.divider()

    # ── Section: Prediction Settings ───────────────
    st.markdown('<div class="sidebar-section">🎯 إعدادات التوقع</div>', unsafe_allow_html=True)

    days_ahead = st.slider("أفق التوقع / Horizon", min_value=1, max_value=30, value=7, step=1)

    confidence_level = st.selectbox("مستوى الثقة / Confiance", [0.80, 0.90, 0.95],
                                     format_func=lambda x: f"{int(x*100)}%")
    confidence_level = float(confidence_level)

    st.divider()

    # ── Section: What-If Analysis ──────────────────
    st.markdown('<div class="sidebar-section">🚨 تحليل السيناريوهات</div>', unsafe_allow_html=True)

    crisis_mode = st.toggle("تفعيل وضع الأزمة / Crisis Mode", value=False)
    crisis_type = None

    if crisis_mode:
        st.markdown('<span class="crisis-badge">⚠️ الأزمة مفعّلة</span>', unsafe_allow_html=True)
        scenarios = get_available_crisis_types()
        scenario_labels = {
            s['key']: f"{s['name_ar']} ({s['severity']})"
            for s in scenarios
        }
        crisis_type = st.selectbox(
            "السيناريو / Scénario",
            list(scenario_labels.keys()),
            format_func=lambda x: scenario_labels[x]
        )
        if crisis_type:
            st.caption(f"المدة: {CRISIS_SCENARIOS[crisis_type]['duration_days']}")
            st.caption(f"التأثير: +{CRISIS_SCENARIOS[crisis_type]['price_impact_pct']}%")

    st.divider()

    # ── Section: Export ─────────────────────────────
    st.markdown('<div class="sidebar-section">📄 تصدير</div>', unsafe_allow_html=True)

    if st.button("إنشاء التقرير / Rapport", use_container_width=True, type="secondary"):
        st.session_state['generate_report'] = True

    st.divider()

    # ── Section: System Limitations ─────────────────
    st.markdown('<div class="sidebar-section">⚠️ محدوديات النظام</div>', unsafe_allow_html=True)

    with st.expander("System Limitations"):
        st.markdown("""
        <div class="weakness-box">
            <h4>إفصاح استباقي</h4>
            <ul style="margin:4px 0; padding-left:20px; font-size:0.82rem; color:#555;">
                <li>بيانات معايرة على أسعار حقيقية، ليست مباشرة</li>
                <li>نسبة الثقة ~80% في الظروف العادية، ~55% في الأزمات</li>
                <li>لا يغني عن الحكم البشري</li>
                <li>التوقعات لأسعار الجملة فقط</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # ── Data Info at Bottom ─────────────────────────
    if len(df) > 0:
        total_points = len(df)
        date_range_start = df['date'].min().strftime('%Y-%m-%d')
        date_range_end = df['date'].max().strftime('%Y-%m-%d')
        st.markdown(
            f'<div class="sidebar-data-info">'
            f'📊 <b>ملخص البيانات</b><br>'
            f'• {total_points:,} سجل إجمالي<br>'
            f'• {date_range_start} → {date_range_end}<br>'
            f'• آخر تحديث: {df["date"].max().strftime("%b %d, %Y")}'
            f'</div>',
            unsafe_allow_html=True
        )


# ══════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════

if len(df) > 0:
    # Get filtered data
    sub_df = get_product_city_df(df, selected_product, selected_city)
    predictor = get_predictor()

    # ── Run Predictions ─────────────────────────────
    with st.spinner("جاري تحليل البيانات وتوليد التوقعات..."):
        if len(sub_df) < 30:
            st.error(f"بيانات غير كافية: {len(sub_df)} نقطة فقط (الحد الأدنى: 30)")
            st.stop()

        # Normal prediction
        prediction = predictor.ensemble_predict(sub_df, days_ahead)
        confidence_band = predictor.calculate_confidence_band(sub_df, prediction, days_ahead, confidence_level)
        feature_importance = predictor.calculate_feature_importance(sub_df)
        last_price = sub_df['prix_gros'].iloc[-1]
        last_date = sub_df['date'].iloc[-1]
        delta = round(prediction - last_price, 3)
        delta_pct = round((delta / last_price) * 100, 1) if last_price > 0 else 0
        trend = 'up' if delta > 0.05 else ('down' if delta < -0.05 else 'stable')

        # Crisis adjustment
        crisis_result = None
        crisis_scenario = None
        if crisis_mode and crisis_type:
            crisis_result = apply_crisis_adjustment(prediction, crisis_type)
            crisis_scenario = CRISIS_SCENARIOS.get(crisis_type)

        # Backtest
        backtest = run_backtest_cached(df, selected_product, selected_city, days_ahead)
        money_impact = predictor.calculate_money_impact(backtest) if backtest else None

        # Full backtest for comparison table
        full_backtest = run_full_backtest_cached(df, selected_product, selected_city, days_ahead)

    # ── MARKET OVERVIEW BAR (FIX #7: renamed from "Live Ticker") ──
    all_predictions = predictor.predict_all_cities(df, selected_product, days_ahead)
    ticker_items = []
    for city_name, city_pred in all_predictions.items():
        if city_pred['trend'] == 'up':
            cls = 'ticker-up'
            arrow = '▲'
        elif city_pred['trend'] == 'down':
            cls = 'ticker-down'
            arrow = '▼'
        else:
            cls = 'ticker-stable'
            arrow = '●'
        ticker_items.append(
            f'<span class="ticker-item"><b>{city_name}</b> '
            f'{city_pred["prediction"]:.2f} <span class="{cls}">{arrow} {city_pred["delta_pct"]:+.1f}%</span></span>'
        )

    if ticker_items:
        display_product_name = PRODUCT_DISPLAY_NAMES.get(selected_product, selected_product)
        st.markdown(
            f'<div class="ticker-bar">📊 نظرة عامة — {display_product_name} | '
            + " | ".join(ticker_items) + '</div>',
            unsafe_allow_html=True
        )

    # ── WELCOME BANNER (FIX #7: more compact) ──────
    data_points = len(sub_df)
    cv = confidence_band.get('cv', 0)
    if data_points >= 300 and cv < 0.10:
        health_class = "health-green"
        health_label = "ممتاز / Excellent"
    elif data_points >= 100 and cv < 0.15:
        health_class = "health-yellow"
        health_label = "مقبول / Acceptable"
    else:
        health_class = "health-red"
        health_label = "محدود / Limited"

    trend_pill_class = "trend-up" if trend == 'up' else ("trend-down" if trend == 'down' else "trend-stable")
    trend_label = "▲ ارتفاع" if trend == 'up' else ("▼ انخفاض" if trend == 'down' else "● استقرار")

    display_product_name = PRODUCT_DISPLAY_NAMES.get(selected_product, selected_product)
    st.markdown(
        f'<div class="welcome-banner">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">'
        f'<div>'
        f'<span style="font-size:1.05rem; font-weight:700; color:{COLOR["primary_dark"]};">'
        f'🌾 {display_product_name} — {selected_city}</span> '
        f'<span class="trend-pill {trend_pill_class}">{trend_label} ({delta_pct:+.1f}%)</span>'
        f'<br>'
        f'<span style="font-size:0.8rem; color:{COLOR["text_light"]};">'
        f'{data_points} نقطة بيانات | آخر: {last_date.strftime("%b %d, %Y")}'
        f'</span>'
        f'</div>'
        f'<div style="text-align:right;">'
        f'<span class="health-dot {health_class}"></span>'
        f'<span style="font-size:0.8rem; font-weight:600; color:{COLOR["text_medium"]};">جودة البيانات: {health_label}</span>'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True
    )

    # ── TABS ────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 مركز القيادة",
        "🧪 مختبر التحقق",
        "⚡ تحليل السيناريوهات",
        "🗣️ نقاش الوكلاء",
        "💰 التحكيم المكاني",
    ])

    # ══════════════════════════════════════════════════════════════════
    # TAB 1: COMMAND CENTER
    # FIX #6: Removed redundant badges row
    # FIX #8: Confidence split into two metrics
    # FIX #3: Smooth prediction line transition
    # FIX #11: Better responsive columns
    # ══════════════════════════════════════════════════════════════════
    with tab1:
        # ── Top Metrics Row ────────────────────────
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label=f"السعر الحالي — {selected_city}",
                value=f"{last_price:.2f} MAD/kg",
                help="آخر سعر جملة مسجل / Last recorded wholesale price"
            )

        with col2:
            if crisis_mode and crisis_result:
                display_pred = crisis_result['crisis_prediction']
                display_delta = crisis_result['adjustment_abs']
                display_delta_pct = crisis_result['adjustment_pct']
            else:
                display_pred = prediction
                display_delta = delta
                display_delta_pct = delta_pct

            st.metric(
                label=f"توقع FELAHA ({days_ahead}j)",
                value=f"{display_pred:.2f} MAD/kg",
                delta=f"{display_delta:+.3f} ({display_delta_pct:+.1f}%)",
                delta_color="normal" if abs(delta_pct) < 5 else ("inverse" if trend == 'up' else "off"),
                help="توقع المجموع الموزون / Ensemble prediction with seasonal + trend adjustment"
            )

        with col3:
            st.metric(
                label=f"خط الأساس البسيط ({days_ahead}j)",
                value=f"{last_price:.2f} MAD/kg",
                delta="0.000 (0.0%)",
                delta_color="off",
                help="النموذج البسيط: غداً = اليوم / The 'stupid' model: predicts tomorrow = today"
            )

        # ── Second metrics row: Confidence ──────────
        # FIX #8: Split confidence into two readable metrics
        col_cb1, col_cb2, col_cb3 = st.columns(3)

        with col_cb1:
            st.metric(
                label=f"الحد الأدنى ({int(confidence_level*100)}% ثقة)",
                value=f"{confidence_band['lower']:.2f} MAD/kg",
                help="الحد الأدنى لفترة الثقة"
            )

        with col_cb2:
            st.metric(
                label=f"الحد الأعلى ({int(confidence_level*100)}% ثقة)",
                value=f"{confidence_band['upper']:.2f} MAD/kg",
                help="الحد الأعلى لفترة الثقة"
            )

        with col_cb3:
            st.metric(
                label="هامش الخطأ",
                value=f"+/-{confidence_band['margin']:.3f} MAD",
                delta=f"تقلب: {confidence_band.get('cv', 0):.4f}",
                delta_color="off",
                help="هامش الخطأ الإحصائي ومعامل الاختلاف"
            )

        st.divider()

        # ── KILLER CHART ───────────────────────────
        # FIX #3: Smooth transition from actual to predicted
        st.markdown("#### 📈 Price Forecast Chart / رسم التوقعات")

        if len(sub_df) >= 30:
            with st.spinner("جاري رسم المخطط..."):
                chart_df = sub_df.tail(60).copy()
                dates = pd.to_datetime(chart_df['date'])
                actual_prices = chart_df['prix_gros'].values

                last_chart_date = dates.iloc[-1]
                future_dates = [last_chart_date + timedelta(days=i+1) for i in range(days_ahead)]

                fig = go.Figure()

                # 1. Historical actual
                fig.add_trace(go.Scatter(
                    x=dates, y=actual_prices,
                    mode='lines', name='السعر الفعلي / Actual',
                    line=dict(color=COLOR["text_dark"], width=2.5),
                    hovertemplate='%{x|%b %d}<br>%{y:.2f} MAD/kg<extra></extra>'
                ))

                # 2. FELAHA prediction — SMOOTH TRANSITION (FIX #3)
                # Interpolate from last actual price to predicted price over 3 days
                transition_days = min(3, days_ahead)
                pred_line = []
                pred_dates_plot = []
                for i in range(days_ahead):
                    fdate = last_chart_date + timedelta(days=i+1)
                    pred_dates_plot.append(fdate)
                    if i < transition_days:
                        # Smooth interpolation: last_actual → prediction
                        alpha = (i + 1) / (transition_days + 1)
                        pred_line.append(actual_prices[-1] * (1 - alpha) + prediction * alpha)
                    else:
                        pred_line.append(prediction)

                fig.add_trace(go.Scatter(
                    x=pred_dates_plot, y=pred_line,
                    mode='lines+markers', name='FELAHA Ensemble',
                    line=dict(color=COLOR["primary"], width=2, dash='dash'),
                    marker=dict(symbol='diamond', size=7, color=COLOR["primary"]),
                    hovertemplate='%{x|%b %d}<br>%{y:.2f} MAD/kg<extra></extra>'
                ))

                # 3. Naive baseline
                naive_line = [actual_prices[-1]] + [last_price] * (days_ahead - 1)
                fig.add_trace(go.Scatter(
                    x=pred_dates_plot, y=naive_line,
                    mode='lines', name='الخط الأساسي / Naïve',
                    line=dict(color=COLOR["danger"], width=1.5, dash='dot'),
                    hovertemplate='%{x|%b %d}<br>%{y:.2f} MAD/kg<extra></extra>'
                ))

                # 4. Confidence band
                band_dates = pred_dates_plot
                upper_band = [confidence_band['upper']] * len(band_dates)
                lower_band = [confidence_band['lower']] * len(band_dates)
                fig.add_trace(go.Scatter(
                    x=band_dates, y=upper_band,
                    mode='lines', showlegend=False,
                    line=dict(width=0),
                    hoverinfo='skip'
                ))
                fig.add_trace(go.Scatter(
                    x=band_dates, y=lower_band,
                    mode='lines', name=f'{int(confidence_level*100)}% Confidence',
                    fill='tonexty', fillcolor='rgba(46,125,50,0.12)',
                    line=dict(width=0, color='rgba(46,125,50,0.3)'),
                    hovertemplate='Upper: %{y:.2f}<extra></extra>'
                ))

                # 5. Crisis adjustment
                if crisis_mode and crisis_result:
                    crisis_line = [actual_prices[-1]] + [crisis_result['crisis_prediction']] * (days_ahead - 1)
                    crisis_name = crisis_scenario['name_ar'] if crisis_scenario else 'Unknown'
                    fig.add_trace(go.Scatter(
                        x=pred_dates_plot, y=crisis_line,
                        mode='lines+markers', name=f'أزمة: {crisis_name}',
                        line=dict(color=COLOR["accent_dark"], width=2.5, dash='longdash'),
                        marker=dict(symbol='triangle-up', size=9, color=COLOR["accent_dark"]),
                        hovertemplate='%{x|%b %d}<br>%{y:.2f} MAD/kg<extra></extra>'
                    ))

                    fig.add_trace(go.Scatter(
                        x=band_dates, y=[crisis_result['crisis_prediction'] + 0.5] * len(band_dates),
                        mode='lines', showlegend=False, line=dict(width=0), hoverinfo='skip'
                    ))
                    fig.add_trace(go.Scatter(
                        x=band_dates, y=[crisis_result['crisis_prediction'] - 0.5] * len(band_dates),
                        mode='lines', name='Crisis Zone',
                        fill='tonexty', fillcolor='rgba(230,81,0,0.08)',
                        line=dict(width=0, color='rgba(230,81,0,0.2)'),
                        hoverinfo='skip'
                    ))

                fig.update_layout(
                    height=400,
                    margin=dict(l=50, r=30, t=25, b=50),
                    legend=dict(
                        orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5, font=dict(size=10)
                    ),
                    xaxis=dict(
                        title="", showgrid=True, gridcolor='#EEEEEE',
                        tickformat='%b %d'
                    ),
                    yaxis=dict(
                        title="السعر (MAD/kg)", showgrid=True, gridcolor='#EEEEEE',
                        tickformat='.2f'
                    ),
                    hovermode='x unified',
                    plot_bgcolor=COLOR["bg_surface"],
                    paper_bgcolor=COLOR["bg_white"],
                )

                st.plotly_chart(fig, use_container_width=True)

            if backtest:
                st.caption(
                    f"✅ اختبار الإرجاع: {backtest['test_samples']} عينة | "
                    f"MAPE: {backtest['mape']:.2f}% | "
                    f"الدقة (+/-10%): {backtest['accuracy_within_10pct']:.1f}%"
                )
            else:
                st.caption(
                    f"ℹ️ الرسم يستخدم {len(sub_df)} نقطة بيانات. "
                    "اختبار الإرجاع يتطلب 50 نقطة كحد أدنى."
                )

        else:
            st.info("بيانات غير كافية لرسم المخطط (الحد الأدنى: 30 نقطة)")

        st.divider()

        # ── Feature Importance + Agent Interpretation ──
        # FIX #11: Better responsive columns
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("#### 🎯 أهمية العوامل / Feature Importance")
            if feature_importance:
                fi_df = pd.DataFrame(list(feature_importance.items()), columns=['Feature', 'Importance'])
                fi_df = fi_df.sort_values('Importance', ascending=True)

                fig_fi = px.bar(
                    fi_df, x='Importance', y='Feature',
                    orientation='h',
                    color='Importance',
                    color_continuous_scale=[COLOR["primary_pale"], COLOR["primary_dark"]],
                    range_color=[0, max(fi_df['Importance'].max(), 1)],
                )
                fig_fi.update_layout(
                    height=max(280, len(fi_df) * 40),
                    margin=dict(l=10, r=30, t=10, b=10),
                    showlegend=False,
                    xaxis_title="الأهمية (%) / Importance",
                    yaxis_title="",
                    plot_bgcolor=COLOR["bg_white"],
                    paper_bgcolor=COLOR["bg_white"],
                )
                # FIX: Auto-margin for Arabic text
                fig_fi.update_yaxes(
                    tickfont=dict(size=10),
                    automargin=True,
                )
                fig_fi.update_traces(marker_line_color='white', marker_line_width=0.5)
                st.plotly_chart(fig_fi, use_container_width=True)
            else:
                st.info("بيانات غير كافية لحساب أهمية العوامل")

        with col_right:
            with st.container():
                st.markdown("#### 🤖 تفسير الوكيل / Agent Interpretation")
                with st.spinner("جاري التحليل..."):
                    analysis_prompt = build_analysis_prompt(
                        product=selected_product, city=selected_city,
                        prediction={
                            'last_price': last_price,
                            'prediction': prediction,
                            'delta': delta, 'delta_pct': delta_pct,
                            'trend': trend, 'days_ahead': days_ahead,
                        },
                        confidence_band=confidence_band,
                        feature_importance=feature_importance,
                        backtest_result=backtest,
                        crisis_context=str(crisis_scenario) if crisis_scenario else None,
                    )
                    analysis = run_local_analysis(analysis_prompt, "analyst")
                    st.markdown(analysis)

            with st.expander("🔍 تتبع القرار / Decision Trace"):
                z_score = 1.28 if confidence_level == 0.80 else (1.645 if confidence_level == 0.90 else 1.96)
                top_feature = list(feature_importance.keys())[0] if feature_importance else 'N/A'
                crisis_line = ""
                if crisis_scenario:
                    crisis_line = f"7. وضع الأزمة: {crisis_scenario['name_ar']} — تعديل +{crisis_scenario['price_impact_pct']}%"
                else:
                    crisis_line = "7. وضع الأزمة: غير مفعّل"

                st.markdown(f"""
                **تم تنفيذ خط التحليل:**
                1. تحميل البيانات: {len(sub_df)} نقطة لـ {selected_product} في {selected_city}
                2. هندسة الميزات: 15 ميزة (زمنية، تأخير، متوسطات متحركة، زخم)
                3. تنفيذ النماذج: 4 نماذج إحصائية (SMA, EMA, انحدار خطي, موسمية)
                4. المجموع الموزون: أوزان [0.40, 0.30, 0.20, 0.10]
                5. فترة الثقة: {int(confidence_level * 100)}% (z={z_score:.2f}, CV={confidence_band.get('cv', 0):.4f})
                6. أهم الميزات: {top_feature}
                {crisis_line}
                """)

    # ══════════════════════════════════════════════════════════════════
    # TAB 2: VALIDATION LAB
    # FIX #9: Money Slide reframed as savings
    # ══════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("#### 🧪 مختبر التحقق / Validation Laboratory")
        st.caption("نتائج اختبار الإرجاع ومقارنة النماذج وتحليل الأثر الاقتصادي")

        if backtest:
            # ── Metrics Comparison ───────────────────
            st.markdown("##### مقارنة النموذج / Model vs Naïve")
            col_v1, col_v2, col_v3, col_v4 = st.columns(4)

            with col_v1:
                st.metric(
                    "FELAHA MAPE",
                    f"{backtest['mape']:.2f}%",
                    delta=f"vs Naïve {backtest['naive_mape']:.2f}%",
                    delta_color="inverse" if backtest['mape'] < backtest['naive_mape'] else "normal",
                )
            with col_v2:
                st.metric(
                    "FELAHA MAE",
                    f"{backtest['mae']:.4f} MAD/kg",
                    delta=f"vs Naïve {backtest['naive_mae']:.4f}",
                    delta_color="inverse" if backtest['mae'] < backtest['naive_mae'] else "normal",
                )
            with col_v3:
                improvement = backtest.get('mape_improvement_pct', 0)
                st.metric(
                    "التحسن / Improvement",
                    f"{improvement:+.1f}%",
                    delta="النظام يضيف قيمة" if improvement > 0 else "لا تحسن",
                    delta_color="normal" if improvement > 0 else "inverse",
                )
            with col_v4:
                st.metric(
                    "الدقة (+/-10%)",
                    f"{backtest['accuracy_within_10pct']:.1f}%",
                    delta=f"{backtest['test_samples']} عينة اختبار",
                    delta_color="off",
                )

            # ── Accuracy Progress Bar ───────────────
            acc = backtest['accuracy_within_10pct']
            bar_color = COLOR["success"] if acc >= 70 else (COLOR["warning"] if acc >= 50 else COLOR["danger"])
            st.markdown(
                f'<div style="margin:6px 0 0 0;">'
                f'<span style="font-size:0.82rem; font-weight:600; color:{COLOR["text_medium"]};">'
                f'دقة النموذج: {acc:.1f}%</span>'
                f'<div class="progress-track" style="margin-top:4px;">'
                f'<div class="progress-fill" style="width:{min(acc, 100)}%; background:{bar_color};"></div>'
                f'</div></div>',
                unsafe_allow_html=True
            )

            st.divider()

            # ── Model Comparison Table ──────────────
            st.markdown("##### ملخص مقارنة النماذج")
            st.caption("FELAHA Ensemble مقابل النماذج الفردية والخط الأساسي")

            if full_backtest:
                comp_data = []
                model_display_names = {
                    'Naive Baseline': 'الخط الأساسي',
                    'SMA (30-day)': 'SMA (30d)',
                    'EMA (12-span)': 'EMA (12)',
                    'Linear Regression': 'انحدار خطي',
                    'Ensemble (FELAHA)': '🏆 FELAHA',
                }
                for model_name, result in full_backtest.items():
                    display_name = model_display_names.get(model_name, model_name)
                    is_ensemble = 'Ensemble' in model_name
                    comp_data.append({
                        "النموذج / Model": display_name,
                        "MAPE (%)": f"{result['mape']:.2f}",
                        "MAE (MAD)": f"{result['mae']:.4f}",
                        "R²": f"{result.get('r_squared', 0):.4f}",
                        "الدقة (+/-10%)": f"{result['accuracy_within_10pct']:.1f}%",
                        "vs الأساسي": f"{result.get('mape_improvement_pct', 0):+.1f}%" if not is_ensemble else "—",
                    })
                comp_df = pd.DataFrame(comp_data)
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            st.divider()

            # ── Backtest Chart ──────────────────────
            st.markdown("##### اختبار الإرجاع: التوقعات مقابل الفعلي")
            with st.spinner("جاري رسم مخطط الاختبار..."):
                if 'predictions' in backtest and 'actuals' in backtest:
                    bt_fig = go.Figure()
                    test_start_idx = len(sub_df) - backtest['test_samples']
                    if test_start_idx >= 0 and test_start_idx < len(sub_df):
                        bt_dates = sub_df['date'].iloc[test_start_idx:test_start_idx + len(backtest['actuals'])].tolist()
                    else:
                        bt_dates = list(range(len(backtest['actuals'])))

                    bt_fig.add_trace(go.Scatter(
                        x=bt_dates, y=backtest['actuals'],
                        mode='lines', name='السعر الفعلي',
                        line=dict(color=COLOR["text_dark"], width=2),
                    ))
                    bt_fig.add_trace(go.Scatter(
                        x=bt_dates, y=backtest['predictions'],
                        mode='lines', name='توقع FELAHA',
                        line=dict(color=COLOR["primary"], width=2, dash='dash'),
                    ))
                    bt_fig.add_trace(go.Scatter(
                        x=bt_dates, y=backtest['naive_predictions'],
                        mode='lines', name='الخط الأساسي',
                        line=dict(color=COLOR["danger"], width=1.5, dash='dot'),
                    ))

                    errors = [a - p for a, p in zip(backtest['actuals'], backtest['predictions'])]
                    upper_err = [p + abs(e) for p, e in zip(backtest['predictions'], errors)]
                    lower_err = [p - abs(e) for p, e in zip(backtest['predictions'], errors)]

                    bt_fig.add_trace(go.Scatter(
                        x=bt_dates, y=upper_err,
                        mode='lines', showlegend=False, line=dict(width=0),
                    ))
                    bt_fig.add_trace(go.Scatter(
                        x=bt_dates, y=lower_err,
                        mode='lines', name='نطاق الخطأ',
                        fill='tonexty', fillcolor='rgba(46,125,50,0.1)',
                        line=dict(width=0),
                    ))

                    bt_fig.update_layout(
                        height=320,
                        xaxis_title="التاريخ",
                        yaxis_title="السعر (MAD/kg)",
                        legend=dict(orientation="h", y=1.02),
                        hovermode='x unified',
                        plot_bgcolor=COLOR["bg_surface"],
                        paper_bgcolor=COLOR["bg_white"],
                    )

                    if bt_dates and isinstance(bt_dates[0], pd.Timestamp):
                        bt_fig.update_xaxes(tickformat='%b %d', tickangle=-30)

                    st.plotly_chart(bt_fig, use_container_width=True)

            st.divider()

            # ── MONEY SLIDE (FIX #9: reframed as savings) ──
            st.markdown("##### 💰 الأثر الاقتصادي / Economic Impact")
            st.caption("تحويل الدقة الإحصائية إلى دراهم مغربية")

            if money_impact:
                col_m1, col_m2, col_m3 = st.columns(3)

                with col_m1:
                    # FIX #9: Frame as "Cost without FELAHA" (negative framing)
                    st.markdown(
                        f'<div class="money-card">'
                        f'<h4>بدون FELAHA (خسارة)</h4>'
                        f'<div class="amount">{money_impact["naive_loss_per_shipment"]:,.0f} MAD</div>'
                        f'<div class="sub">خسارة لكل شحنة (5 طن)</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                with col_m2:
                    st.markdown(
                        f'<div class="money-card accent">'
                        f'<h4>مع FELAHA (خسارة)</h4>'
                        f'<div class="amount">{money_impact["felaha_loss_per_shipment"]:,.0f} MAD</div>'
                        f'<div class="sub">خسارة لكل شحنة (5 طن)</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                with col_m3:
                    # FIX #9: Highlight SAVINGS prominently
                    savings = money_impact["savings_per_shipment"]
                    st.markdown(
                        f'<div class="money-card highlight">'
                        f'<h4>التوفير لكل شحنة</h4>'
                        f'<div class="amount">{savings:,.0f} MAD</div>'
                        f'<div class="sub">شهرياً: {money_impact["monthly_savings"]:,.0f} | سنوياً: {money_impact["annual_savings"]:,.0f}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                st.markdown("---")
                col_vol1, col_vol2 = st.columns(2)
                with col_vol1:
                    st.info(
                        f"**تأثير الحجم:** على حجم تجارة شهري 1,000,000 MAD:\n\n"
                        f"- الخسارة بدون FELAHA: {money_impact['naive_monthly_volume_loss']:,.0f} MAD\n"
                        f"- الخسارة مع FELAHA: {money_impact['felaha_monthly_volume_loss']:,.0f} MAD\n"
                        f"- **التوفير السنوي: {money_impact['annual_volume_savings']:,.0f} MAD**"
                    )
                with col_vol2:
                    st.info(
                        f"**التأثير لكل وحدة:**\n\n"
                        f"- الخطأ لكل كغ (بدون FELAHA): {money_impact['naive_loss_per_kg']:.3f} MAD\n"
                        f"- الخطأ لكل كغ (مع FELAHA): {money_impact['felaha_loss_per_kg']:.3f} MAD\n"
                        f"- تحسن MAPE: {money_impact['mape_improvement']:+.1f}%"
                    )

            # ── Confidence Band Analysis ─────────────
            st.divider()
            st.markdown("##### تحليل فترة الثقة")
            col_cb1, col_cb2, col_cb3 = st.columns(3)
            with col_cb1:
                st.metric("الحد الأدنى", f"{confidence_band['lower']:.3f} MAD")
            with col_cb2:
                st.metric("الحد الأعلى", f"{confidence_band['upper']:.3f} MAD")
            with col_cb3:
                st.metric("هامش الخطأ", f"+/-{confidence_band['margin']:.3f} MAD",
                          delta=f"CV: {confidence_band.get('cv', 0):.4f}", delta_color="off")

        else:
            # FIX #13: Proper empty state
            st.warning(
                "⚠️ بيانات غير كافية لإجراء اختبار الإرجاع.\n\n"
                f"البيانات المتاحة: {len(sub_df)} نقطة\n"
                "الحد الأدنى المطلوب: 50 نقطة بيانات.\n\n"
                "💡 حاول اختيار منتج ومدينة آخرين."
            )

    # ══════════════════════════════════════════════════════════════════
    # TAB 3: WHAT-IF ANALYSIS
    # ══════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("#### ⚡ تحليل السيناريوهات — محاكاة الأزمات")
        st.caption("تحليل السيناريوهات: ماذا سيحدث لو حدثت أزمة؟")

        # ── All Scenarios Overview ──────────────────
        st.markdown("##### نظرة عامة على جميع السيناريوهات")

        scenario_df_data = []
        for s_key, s_val in CRISIS_SCENARIOS.items():
            adj = apply_crisis_adjustment(prediction, s_key)
            is_active = (crisis_mode and crisis_type == s_key)
            severity_label = SEVERITY_LABELS.get(s_val['severity'], s_val['severity'])
            affected = "، ".join(s_val['affected_cities']) if s_val['affected_cities'] else "جميع المدن"
            scenario_df_data.append({
                "السيناريو": f"{'🔴 ' if is_active else ''}{s_val['name_ar']}",
                "الشدة": severity_label,
                "التأثير": f"+{s_val['price_impact_pct']}%",
                "العادي → الأزمة": f"{prediction:.2f} → {adj['crisis_prediction']:.2f}",
                "المدة": s_val['duration_days'],
                "المدن المتأثرة": affected,
            })

        scenario_df = pd.DataFrame(scenario_df_data)
        st.dataframe(scenario_df, use_container_width=True, hide_index=True)

        # ── Visual Chart ────────────────────────────
        st.markdown("##### مقارنة تأثير الأزمات على الأسعار")

        crisis_chart_names = []
        crisis_chart_prices = []
        crisis_chart_colors = []
        for s_key, s_val in CRISIS_SCENARIOS.items():
            adj = apply_crisis_adjustment(prediction, s_key)
            crisis_chart_names.append(s_val['name_ar'])
            crisis_chart_prices.append(adj['crisis_prediction'])
            crisis_chart_colors.append(SEVERITY_COLORS.get(s_val['severity'], '#888'))

        fig_crisis = go.Figure()
        fig_crisis.add_hline(
            y=prediction,
            line_dash="dash", line_color=COLOR["primary"],
            annotation_text=f"السعر العادي: {prediction:.2f}",
            annotation_position="top left"
        )
        fig_crisis.add_trace(go.Bar(
            x=crisis_chart_names,
            y=crisis_chart_prices,
            marker_color=crisis_chart_colors,
            text=[f"{p:.2f}" for p in crisis_chart_prices],
            textposition='auto',
            hovertemplate='%{x}<br>%{y:.2f} MAD/kg<extra></extra>',
            opacity=0.85,
        ))
        fig_crisis.update_layout(
            height=320,
            xaxis_title="سيناريو الأزمة",
            yaxis_title="السعر المتوقع (MAD/kg)",
            plot_bgcolor=COLOR["bg_surface"],
            paper_bgcolor=COLOR["bg_white"],
            showlegend=False,
            xaxis_tickangle=-15,
        )
        st.plotly_chart(fig_crisis, use_container_width=True)

        st.divider()

        # ── Active Crisis Detail ───────────────────
        if not crisis_mode:
            st.info(
                "💡 فعّل **وضع الأزمة** من الشريط الجانبي لإجراء تحليل مفصل "
                "مع توصيات الوكلاء."
            )
        elif crisis_type:
            scenario = CRISIS_SCENARIOS.get(crisis_type)
            if not scenario:
                st.error(f"سيناريو غير معروف: {crisis_type}")
            else:
                sev_color = SEVERITY_COLORS.get(scenario['severity'], '#888')

                st.markdown(
                    f'<div style="background:{sev_color}; color:white; padding:14px; '
                    f'border-radius:10px; margin-bottom:12px;">'
                    f'<h3 style="margin:0;">⚠️ {scenario["name_ar"]} — الشدة: {scenario["severity"].upper()}</h3>'
                    f'<p style="margin:4px 0 0 0; opacity:0.9;">{scenario["name_fr"]}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("التوقع العادي", f"{prediction:.2f} MAD/kg")
                with c2:
                    if crisis_result:
                        st.metric("التوقع في الأزمة", f"{crisis_result['crisis_prediction']:.2f} MAD/kg",
                                  delta=f"+{crisis_result['adjustment_abs']:.2f} ({crisis_result['adjustment_pct']}%)",
                                  delta_color="inverse")
                with c3:
                    st.metric("غرامة الثقة", f"-{scenario['confidence_penalty']}%",
                              delta="انخفاض في الثقة", delta_color="inverse")
                with c4:
                    st.metric("المدة المتوقعة", scenario['duration_days'])

                st.divider()

                col_desc, col_rec = st.columns([1, 1])
                with col_desc:
                    st.markdown("##### وصف التأثير")
                    st.markdown(scenario['description_ar'])

                    if scenario['affected_cities']:
                        st.markdown("**المدن الأكثر تأثراً:**")
                        cities_html = ""
                        for city in scenario['affected_cities']:
                            is_selected = (city == selected_city)
                            highlight = f'background:{COLOR["accent_pale"]}; border:1px solid {COLOR["accent"]}; font-weight:700;' if is_selected else f'background:{COLOR["bg_card"]};'
                            cities_html += (
                                f'<span style="display:inline-block; padding:3px 10px; margin:2px; '
                                f'border-radius:6px; font-size:0.82rem; {highlight}">'
                                f'{"📍 " if is_selected else ""}{city}</span>'
                            )
                        st.markdown(cities_html, unsafe_allow_html=True)
                    else:
                        st.markdown('*جميع المدن متأثرة*')

                with col_rec:
                    st.markdown("##### التوصية الرسمية")
                    st.markdown(scenario['recommendation'])

                    with st.spinner("تحليل وكيل الأزمة..."):
                        if crisis_result:
                            crisis_prompt = build_crisis_analysis_prompt(
                                crisis_type=crisis_type,
                                normal_prediction=prediction,
                                city=selected_city,
                                adjustment_result=crisis_result,
                            )
                            crisis_analysis = run_local_analysis(crisis_prompt, "crisis")
                            st.markdown(crisis_analysis)

    # ══════════════════════════════════════════════════════════════════
    # TAB 4: AGENT DEBATE
    # FIX #2: Critical syntax error fixed (broken list comprehension)
    # ══════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("#### 🗣️ نقاش الوكلاء / Multi-Agent Debate")
        st.caption("خط أنابيب LangGraph: خبير السوق → محلل البيانات → خبير الموسمية → الناقد → التوصية")

        # ── Pipeline Flow Diagram ──────────────────
        st.markdown(
            '<div style="background:{COLOR["primary_faint"]}; border:1px solid {COLOR["border_green"]}; '
            'border-radius:8px; padding:14px 20px; margin-bottom:0.75rem; text-align:center;">'
            '<span style="font-weight:700; color:{COLOR["primary_dark"]}; font-size:0.88rem;">'
            '📋 مسار التحليل</span><br>'
            '<span style="font-size:0.8rem; color:{COLOR["text_medium"]};">'
            '<span style="background:#C8E6C9; padding:3px 10px; border-radius:6px; margin:0 3px;">'
            '1️⃣ خبير السوق</span>'
            ' → '
            '<span style="background:#C8E6C9; padding:3px 10px; border-radius:6px; margin:0 3px;">'
            '2️⃣ محلل البيانات</span>'
            ' → '
            '<span style="background:#C8E6C9; padding:3px 10px; border-radius:6px; margin:0 3px;">'
            '3️⃣ خبير الموسمية</span>'
            ' → '
            '<span style="background:{COLOR["accent_pale"]}; padding:3px 10px; border-radius:6px; margin:0 3px;">'
            '4️⃣ الناقد</span>'
            ' → '
            '<span style="background:#A5D6A7; padding:3px 10px; border-radius:6px; margin:0 3px;">'
            '5️⃣ التوصية</span>'
            '</span></div>',
            unsafe_allow_html=True
        )

        # Run the LangGraph pipeline
        with st.spinner("جاري تشغيل خط أنابيب النقاش..."):
            try:
                from langgraph_pipeline import run_pipeline, AgentState

                pipeline_state = AgentState(
                    product=selected_product,
                    city=selected_city,
                    prediction=prediction,
                    confidence_band=confidence_band,
                    feature_importance=feature_importance,
                    backtest_result=backtest or {},
                    crisis_active=crisis_mode,
                    crisis_type=crisis_type,
                    days_ahead=days_ahead,
                )

                result_state = run_pipeline(pipeline_state)

                # FIX #2: Was `len( for m in ...)` — SYNTAX ERROR!
                # Now properly: `len([m for m in ...])`
                contradictions_count = len([
                    m for m in result_state.messages
                    if 'CONTRADICTION' in m.upper() or 'contradiction' in m.lower()
                ])
                badge_style = f"background:#FFEBEE; color:{COLOR['danger']};" if contradictions_count > 0 else f"background:{COLOR['primary_faint']}; color:{COLOR['success']};"
                st.markdown(
                    f'<span style="{badge_style} padding:4px 14px; border-radius:12px; '
                    f'font-size:0.8rem; font-weight:700; display:inline-block;">'
                    f'🔍 التناقضات: {contradictions_count}</span>',
                    unsafe_allow_html=True
                )

                agents_output = [
                    ("1️⃣ خبير السوق", result_state.market_analysis, "pipeline-step", "step-green"),
                    ("2️⃣ محلل البيانات", result_state.data_interpretation, "pipeline-step", "step-green"),
                    ("3️⃣ خبير الموسمية", result_state.seasonal_analysis, "pipeline-step", "step-green"),
                ]

                for agent_name, agent_output, step_class, num_class in agents_output:
                    with st.expander(f"🗣️ {agent_name}", expanded=(agent_name == "1️⃣ خبير السوق")):
                        st.markdown(
                            f'<div class="{step_class}">'
                            f'<span class="step-number {num_class}">'
                            f'{agent_name[0]}</span>'
                            f'{agent_output}</div>',
                            unsafe_allow_html=True
                        )

                with st.expander("🔎 4️⃣ وكيل النقد — التحقق المتقاطع", expanded=True):
                    st.markdown(
                        f'<div class="pipeline-step-critic">'
                        f'<span class="step-number step-orange">4</span>'
                        f'{result_state.critic_review}</div>',
                        unsafe_allow_html=True
                    )

                st.divider()
                st.markdown("##### 5️⃣ التوصية النهائية")
                st.markdown(
                    f'<div class="pipeline-step-final">'
                    f'<span class="step-number step-dark-green">5</span>'
                    f'{result_state.final_recommendation}</div>',
                    unsafe_allow_html=True
                )

                with st.expander("🔍 تتبع خط التحليل"):
                    for msg in result_state.messages:
                        st.markdown(f"- {msg}")

            except Exception as e:
                st.warning(f"خط أنابيب LangGraph غير متاح، استخدام الوكلاء المحليين. ({e})")
                st.markdown("**البديل: تحليل الوكيل المحلي**")
                analysis_prompt = build_analysis_prompt(
                    product=selected_product, city=selected_city,
                    prediction={
                        'last_price': last_price,
                        'prediction': prediction,
                        'delta': delta, 'delta_pct': delta_pct,
                        'trend': trend, 'days_ahead': days_ahead,
                    },
                    confidence_band=confidence_band,
                    feature_importance=feature_importance,
                    backtest_result=backtest,
                )
                analysis = run_local_analysis(analysis_prompt, "analyst")
                st.markdown(
                    f'<div class="pipeline-step">'
                    f'<span class="step-number step-green">1</span>'
                    f'{analysis}</div>',
                    unsafe_allow_html=True
                )

                critic_analysis = run_local_analysis(analysis_prompt, "critic")
                with st.expander("🔎 2️⃣ مراجعة الناقد"):
                    st.markdown(
                        f'<div class="pipeline-step-critic">'
                        f'<span class="step-number step-orange">2</span>'
                        f'{critic_analysis}</div>',
                        unsafe_allow_html=True
                    )

    # ══════════════════════════════════════════════════════════════════
    # TAB 5: ARBITRAGE
    # FIX #10: Clean arbitrage table (no emoji in dataframe)
    # ══════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("#### 💰 التحكيم المكاني / Spatial Arbitrage")
        st.caption("البحث عن أفضل فرص الشراء الرخيص والبيع الغالي")
        st.markdown(
            f'<span style="font-size:0.8rem; color:{COLOR["text_light"]};">'
            '<b>التحكيم المكاني</b> يستغل فروق الأسعار بين المدن لنفس المنتج. '
            'اشترِ من الأسواق الرخيصة وبِع في الأسواق الغالية.</span>',
            unsafe_allow_html=True
        )

        all_city_preds = predictor.predict_all_cities(df, selected_product, days_ahead)

        if len(all_city_preds) >= 2:
            arbitrage_data = []
            city_list = list(all_city_preds.keys())

            for i in range(len(city_list)):
                for j in range(i + 1, len(city_list)):
                    c1, c2 = city_list[i], city_list[j]
                    p1 = all_city_preds[c1]['prediction']
                    p2 = all_city_preds[c2]['prediction']
                    diff = p2 - p1
                    diff_pct = (diff / p1 * 100) if p1 > 0 else 0

                    if abs(diff) > 0.05:
                        buy_city = c1 if diff > 0 else c2
                        sell_city = c2 if diff > 0 else c1
                        profit_per_kg = abs(diff)
                        profit_pct = abs(diff_pct)

                        # FIX #10: Text-based opportunity score (no emoji in dataframe)
                        if profit_pct >= 8:
                            opportunity_score = "مرتفعة / High"
                            score_color = COLOR["success"]
                        elif profit_pct >= 4:
                            opportunity_score = "متوسطة / Medium"
                            score_color = COLOR["warning"]
                        else:
                            opportunity_score = "منخفضة / Low"
                            score_color = COLOR["danger"]

                        arbitrage_data.append({
                            "اشترِ من": buy_city,
                            "بِع في": sell_city,
                            "سعر الشراء (MAD/kg)": f"{min(p1, p2):.2f}",
                            "سعر البيع (MAD/kg)": f"{max(p1, p2):.2f}",
                            "الربح / كغ (MAD)": f"{profit_per_kg:.3f}",
                            "الربح / طن (MAD)": f"{profit_per_kg * 1000:,.0f}",
                            "الربح / 5 طن (MAD)": f"{profit_per_kg * 5000:,.0f}",
                            "الفرق (%)": f"{profit_pct:.1f}%",
                            "الفرصة": opportunity_score,
                        })

            if arbitrage_data:
                arb_df = pd.DataFrame(arbitrage_data)
                arb_df = arb_df.sort_values('الربح / كغ (MAD)', ascending=False).reset_index(drop=True)

                # Top opportunity highlight
                top = arb_df.iloc[0]
                st.markdown(
                    f'<div class="card-depth" style="margin-bottom:10px;">'
                    f'<span style="font-size:0.82rem; color:{COLOR["text_light"]};">🏆 أفضل فرصة</span><br>'
                    f'<span style="font-size:1.05rem; font-weight:700; color:{COLOR["primary_dark"]};">'
                    f'اشترِ من <b>{top["اشترِ من"]}</b> بـ {top["سعر الشراء (MAD/kg)"]} → '
                    f'بِع في <b>{top["بِع في"]}</b> بـ {top["سعر البيع (MAD/kg)"]} → '
                    f'الربح: <b>{top["الربح / 5 طن (MAD)"]}</b> لكل شحنة 5 طن</span><br>'
                    f'<span style="font-size:0.8rem; color:{COLOR["text_muted"]};">'
                    f'الفرق: {top["الفرق (%)"]} | {top["الفرصة"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.dataframe(arb_df, use_container_width=True, hide_index=True)

                # Arbitrage chart
                st.divider()
                st.markdown("##### مقارنة الأسعار بين المدن")

                chart_cities = sorted(all_city_preds.keys())
                chart_prices = [all_city_preds[c]['prediction'] for c in chart_cities]

                # Color gradient: green = cheapest, red = most expensive
                min_price = min(chart_prices)
                max_price = max(chart_prices)
                price_range = max_price - min_price if max_price > min_price else 1
                gradient_colors = []
                for p in chart_prices:
                    norm = (p - min_price) / price_range
                    if norm < 0.5:
                        r = int(102 + norm * 2 * 102)
                        g = int(187 - norm * 2 * 17)
                        b = int(68)
                    else:
                        r = int(204 + (norm - 0.5) * 2 * 0)
                        g = int(170 - (norm - 0.5) * 2 * 102)
                        b = int(68)
                    gradient_colors.append(f'rgb({r},{g},{b})')

                arb_fig = go.Figure()
                arb_fig.add_trace(go.Bar(
                    x=chart_cities,
                    y=chart_prices,
                    marker_color=gradient_colors,
                    text=[f"{p:.2f}" for p in chart_prices],
                    textposition='auto',
                    hovertemplate='%{x}<br>%{y:.2f} MAD/kg<extra></extra>'
                ))

                arb_fig.add_hline(
                    y=last_price,
                    line_dash="dot", line_color=COLOR["danger"],
                    annotation_text=f"الحالي: {last_price:.2f}"
                )

                arb_fig.update_layout(
                    height=320,
                    xaxis_title="المدينة",
                    yaxis_title="السعر المتوقع (MAD/kg)",
                    plot_bgcolor=COLOR["bg_surface"],
                    paper_bgcolor=COLOR["bg_white"],
                    showlegend=False,
                )
                st.plotly_chart(arb_fig, use_container_width=True)

                # Arbitrage score summary
                if len(arb_df) > 0:
                    best_spread = float(arb_df.iloc[0]['الفرق (%)'].replace('%', ''))
                    avg_spread = arb_df['الفرق (%)'].str.replace('%', '').astype(float).mean()
                    st.markdown(
                        f'<div class="card-depth" style="margin-top:10px;">'
                        f'<span style="font-size:0.82rem; color:{COLOR["primary_dark"]}; font-weight:700;">'
                        f'📊 نقاط التحكيم</span><br>'
                        f'<span style="font-size:0.82rem; color:{COLOR["text_medium"]};">'
                        f'أفضل فرق: <b>{best_spread:.1f}%</b> | '
                        f'متوسط الفرق: <b>{avg_spread:.1f}%</b> | '
                        f'أزواج نشطة: <b>{len(arb_df)}</b></span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
            else:
                st.info("لا توجد فروق أسعار معنوية بين المدن لهذا المنتج.")
        else:
            st.warning("يجب توفر بيانات لمدنتين على الأقل للكشف عن فرص التحكيم.")

    # ══════════════════════════════════════════════════════════════════
    # EXPORT REPORT
    # ══════════════════════════════════════════════════════════════════
    if st.session_state.get('generate_report'):
        st.session_state['generate_report'] = False

        with st.spinner("جاري إنشاء التقرير الشامل..."):
            now = datetime.now().strftime("%Y-%m-%d %H:%M")
            display_product_name = PRODUCT_DISPLAY_NAMES.get(selected_product, selected_product)
            report_lines = [
                "=" * 70,
                f"  FELAHA-Agent v4 — تقرير الاستخبارات",
                f"  Generated: {now}",
                f"  المنتج: {display_product_name} | المدينة: {selected_city}",
                f"  أفق التوقع: {days_ahead} يوم",
                "=" * 70,
                "",
                "## 1. توقع السعر",
                f"   السعر الحالي:       {last_price:.2f} MAD/kg",
                f"   توقع FELAHA:        {prediction:.2f} MAD/kg",
                f"   الخط الأساسي:       {last_price:.2f} MAD/kg (بدون تغيير)",
                f"   التغير:              {delta:+.3f} MAD ({delta_pct:+.1f}%)",
                f"   الاتجاه:            {trend.upper()}",
                "",
                f"## 2. فترة الثقة ({int(confidence_level*100)}%)",
                f"   الحد الأدنى:         {confidence_band['lower']:.3f} MAD",
                f"   الحد الأعلى:         {confidence_band['upper']:.3f} MAD",
                f"   هامش الخطأ:         +/-{confidence_band['margin']:.3f} MAD",
                f"   التقلب (CV):         {confidence_band.get('cv', 0):.4f}",
                "",
                "## 3. أهمية العوامل",
            ]

            if feature_importance:
                for feat, imp in feature_importance.items():
                    report_lines.append(f"   - {feat}: {imp}%")

            report_lines.append("")

            if backtest:
                report_lines.extend([
                    "## 4. نتائج اختبار الإرجاع",
                    f"   FELAHA MAPE:             {backtest['mape']:.2f}%",
                    f"   Naive MAPE:              {backtest['naive_mape']:.2f}%",
                    f"   التحسن مقابل الأساسي:    {backtest.get('mape_improvement_pct', 0):+.1f}%",
                    f"   FELAHA MAE:              {backtest['mae']:.4f} MAD/kg",
                    f"   الدقة ضمن +/-10%:        {backtest['accuracy_within_10pct']:.1f}%",
                    f"   عينات الاختبار:          {backtest['test_samples']}",
                    "",
                ])

            if money_impact:
                report_lines.extend([
                    "## 5. الأثر الاقتصادي",
                    f"   الخسارة لكل شحنة (بدون FELAHA): {money_impact['naive_loss_per_shipment']:,.0f} MAD",
                    f"   الخسارة لكل شحنة (مع FELAHA):    {money_impact['felaha_loss_per_shipment']:,.0f} MAD",
                    f"   التوفير لكل شحنة:                 {money_impact['savings_per_shipment']:,.0f} MAD",
                    f"   التوفير الشهري:                    {money_impact['monthly_savings']:,.0f} MAD",
                    f"   التوفير السنوي:                    {money_impact['annual_savings']:,.0f} MAD",
                    "",
                ])

            if crisis_mode and crisis_result and crisis_scenario:
                report_lines.extend([
                    "## 6. سيناريو الأزمة (مفعّل)",
                    f"   السيناريو:   {crisis_scenario.get('name_ar', 'N/A')}",
                    f"   الشدة:       {crisis_scenario.get('severity', 'N/A')}",
                    f"   العادي:      {prediction:.2f} MAD/kg",
                    f"   في الأزمة:   {crisis_result['crisis_prediction']:.2f} MAD/kg",
                    f"   التعديل:     +{crisis_result['adjustment_abs']:.2f} MAD ({crisis_result['adjustment_pct']}%)",
                    f"   المدة:       {crisis_scenario.get('duration_days', 'N/A')}",
                    "",
                ])

            report_lines.extend(["## 7. التحكيم المكاني"])

            all_city_preds_report = predictor.predict_all_cities(df, selected_product, days_ahead)
            for city_name, city_pred in sorted(all_city_preds_report.items(),
                                               key=lambda x: x[1]['prediction']):
                report_lines.append(
                    f"   {city_name}: {city_pred['prediction']:.2f} MAD/kg "
                    f"({city_pred['delta_pct']:+.1f}%)"
                )

            report_lines.extend([
                "",
                "=" * 70,
                "  FELAHA-Agent v4 | ENSAO 2026 | نظام استخبارات الأسعار",
                "  تنبيه: لدعم القرار فقط. ليس نصيحة مالية.",
                "=" * 70,
            ])

            report_text = "\n".join(report_lines)

            st.markdown('<div class="report-box">' + report_text + '</div>',
                       unsafe_allow_html=True)

            st.download_button(
                label="📥 تحميل التقرير (TXT)",
                data=report_text,
                file_name=f"FELAHA_Report_{selected_product}_{selected_city}_{now.replace(' ', '_').replace(':', '')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

    # ══════════════════════════════════════════════════════════════════
    # FOOTER (FIX: simplified)
    # ══════════════════════════════════════════════════════════════════
    st.markdown(
        '<div class="app-footer">'
        '<b>🌾 FELAHA-Agent v4</b> — نظام استخبارات الأسعار الفلاحية<br>'
        '<span>ENSAO 2026</span>'
        '</div>',
        unsafe_allow_html=True
    )

else:
    # FIX #13: Better empty state
    st.error("⚠️ لم يتم تحميل أي بيانات.")
    st.info(
        "يرجى تشغيل مولّد البيانات أولاً:\n\n"
        "```bash\n"
        "cd FELAHA-Agent-v4\n"
        "python data_generator.py\n"
        "streamlit run app.py\n"
        "```"
    )
