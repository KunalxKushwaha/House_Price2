"""
app.py — Streamlit frontend for House Price Prediction.

Run:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from backend import (
    DATASET_PATH,
    MODEL_PATH,
    OCEAN_PROXIMITY_OPTIONS,
    HousePricePredictor,
    fmt_currency,
    train,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Light theme CSS ───────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #f8fafc;
        color: #1e293b;
    }

    /* ── Hero ── */
    .hero {
        background: linear-gradient(135deg, #e0f2fe 0%, #f0fdf4 50%, #fef9c3 100%);
        border-radius: 20px;
        padding: 2.8rem 2.5rem;
        text-align: center;
        margin-bottom: 2rem;
        border: 1px solid #bae6fd;
        box-shadow: 0 4px 24px rgba(56,189,248,0.10);
    }
    .hero h1 {
        color: #0f172a;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0 0 .5rem;
        letter-spacing: -.03em;
    }
    .hero p { color: #475569; font-size: 1.05rem; margin: 0; }
    .hero .badge {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        border-radius: 999px;
        padding: .25rem .9rem;
        font-size: .78rem;
        font-weight: 600;
        margin-top: .8rem;
        letter-spacing: .05em;
    }

    /* ── Section headers ── */
    .section-header {
        color: #d7fcdc;
        font-size: 1rem;
        font-weight: 700;
        border-left: 4px solid #38bdf8;
        padding-left: .65rem;
        margin-bottom: 1rem;
        margin-top: .5rem;
    }

    /* ── Result box ── */
    .result-box {
        background: linear-gradient(135deg, #e0f2fe 0%, #f0fdf4 100%);
        border: 1.5px solid #7dd3fc;
        border-radius: 20px;
        padding: 2.2rem 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(56,189,248,0.13);
    }
    .result-label {
        color: #64748b;
        font-size: .95rem;
        font-weight: 500;
        margin-bottom: .4rem;
        text-transform: uppercase;
        letter-spacing: .08em;
    }
    .result-price {
        color: #0369a1;
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -.03em;
    }
    .result-note {
        color: #94a3b8;
        font-size: .85rem;
        margin-top: .7rem;
    }

    /* ── Placeholder card ── */
    .placeholder-card {
        background: #f1f5f9;
        border: 1.5px dashed #cbd5e1;
        border-radius: 20px;
        padding: 3.5rem 2rem;
        text-align: center;
        color: #94a3b8;
    }

    /* ── Sidebar: background ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #e0f2fe 0%, #f0f9ff 60%, #f8fafc 100%);
        border-right: 1px solid #bae6fd;
    }
    /* Force every text node inside sidebar to be dark */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] small {
        color: #0f172a !important;
    }
    /* Metric values + labels in sidebar */
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #0369a1 !important; }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #475569 !important; }
    /* Slider label */
    section[data-testid="stSidebar"] .stSlider span { color: #0f172a !important; }
    /* Checkbox label */
    section[data-testid="stSidebar"] .stCheckbox span { color: #0f172a !important; }
    /* Divider line */
    section[data-testid="stSidebar"] hr { border-color: #bae6fd !important; }
    /* Hyperparameters table */
    section[data-testid="stSidebar"] table,
    section[data-testid="stSidebar"] th,
    section[data-testid="stSidebar"] td {
        color: #1e293b !important;
        border-color: #cbd5e1 !important;
    }

    /* ── Inputs (main + sidebar) ── */
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        border-radius: 10px !important;
        background-color: #ffffff !important;
        border-color: #e2e8f0 !important;
        color: #0f172a !important;
    }
    /* Slider value labels */
    .stSlider span { color: #0f172a !important; }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 12px;
        font-weight: 700;
        font-size: .95rem;
        transition: all .2s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0ea5e9, #38bdf8) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(14,165,233,.30);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 20px rgba(14,165,233,.45);
        transform: translateY(-1px);
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 1.2rem;
        padding-top: .5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────

if "predictor" not in st.session_state:
    st.session_state.predictor = HousePricePredictor(MODEL_PATH)
if "train_results" not in st.session_state:
    st.session_state.train_results = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = {}
if "auto_trained" not in st.session_state:
    st.session_state.auto_trained = False

predictor: HousePricePredictor = st.session_state.predictor

# ── Auto-train on first launch (no model.pkl present) ─────────────────────────
# This ensures the model is always trained against the *current* sklearn version
# in the deployment environment, avoiding pickle compatibility errors.

if not MODEL_PATH.exists() and DATASET_PATH.exists() and not st.session_state.auto_trained:
    with st.spinner("First launch — training model on the server scikit-learn version ..."):
        try:
            results = train(
                csv_path=DATASET_PATH,
                model_save_path=MODEL_PATH,
                run_cross_val=False,   # skip CV for faster cold start
            )
            st.session_state.train_results  = results
            st.session_state.auto_trained   = True
            predictor.reload()
        except Exception as exc:
            st.error(f"Auto-training failed: {exc}")

# ── Hero ──────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <h1>🏡 House Price Predictor</h1>
    <p>Enter California housing block details to instantly estimate the median house value.</p>
    <span class="badge">HistGradientBoosting · scikit-learn · California Housing Dataset</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Model Controls")
    st.divider()

    dataset_exists = DATASET_PATH.exists()
    model_exists   = MODEL_PATH.exists()

    st.markdown("**📁 Dataset**")
    if dataset_exists:
        st.success("✅ `dataset/housing.csv` found")
    else:
        st.error("❌ `dataset/housing.csv` missing")
        st.info("Place the California housing CSV in the `dataset/` folder.")

    st.markdown("**🤖 Model**")
    if model_exists:
        st.success("✅ Trained model ready")
    else:
        st.warning("⚠️ No trained model — train first")

    st.divider()
    st.markdown("**🛠️ Training Options**")
    run_cv  = st.checkbox("Run cross-validation", value=True)
    n_folds = st.slider("CV folds", 3, 10, 5, disabled=not run_cv)
    st.markdown("")

    train_btn = st.button(
        "🚀 Train Model",
        disabled=not dataset_exists,
        use_container_width=True,
        type="primary",
    )

    if train_btn:
        with st.spinner("Training pipeline … ~30 s"):
            try:
                results = train(
                    csv_path=DATASET_PATH,
                    model_save_path=MODEL_PATH,
                    run_cross_val=run_cv,
                    n_cv_splits=n_folds,
                )
                st.session_state.train_results = results
                predictor.reload()
                st.success("✅ Model trained & saved!")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed:\n{exc}")

    if st.session_state.train_results:
        r = st.session_state.train_results
        st.divider()
        st.markdown("**📊 Last Training Results**")
        if "cv" in r:
            st.caption("Cross-Validation")
            c1, c2 = st.columns(2)
            c1.metric("CV RMSE", f"${r['cv']['cv_rmse']:,.0f}")
            c2.metric("CV R²",   f"{r['cv']['cv_r2']:.4f}")
        st.caption("Test Set")
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE", f"${r['test']['rmse']:,.0f}")
        c2.metric("MAE",  f"${r['test']['mae']:,.0f}")
        c3.metric("R²",   f"{r['test']['r2']:.4f}")
        st.caption(f"⏱ Completed in {r['elapsed_s']} s")

    st.divider()
    st.markdown("**📖 Best Hyperparameters**")
    st.markdown("""
| Parameter | Value |
|---|---|
| learning_rate | 0.1 |
| max_leaf_nodes | 63 |
| min_samples_leaf | 20 |
| l2_regularization | 0.1 |
| max_depth | None |
""")

# ── Main layout ───────────────────────────────────────────────────────────────

col_form, col_result = st.columns([1.1, 0.9], gap="large")

# ── Left column: Input form ───────────────────────────────────────────────────

with col_form:
    st.markdown('<div class="section-header">🗺️ Location Details</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        longitude = st.number_input(
            "Longitude", value=-118.25, min_value=-125.0, max_value=-113.0,
            step=0.01, format="%.4f",
            help="How far west — more negative = farther west. CA range: –124 to –114."
        )
    with c2:
        latitude = st.number_input(
            "Latitude", value=34.05, min_value=32.0, max_value=42.0,
            step=0.01, format="%.4f",
            help="How far north — higher = farther north. CA range: 32 to 42."
        )

    ocean_proximity = st.selectbox(
        "Ocean Proximity", options=OCEAN_PROXIMITY_OPTIONS, index=0,
        help="Distance category of the block from the ocean."
    )

    st.markdown("")
    st.markdown('<div class="section-header">🏘️ Block Statistics</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        housing_median_age = st.number_input(
            "Housing Median Age (yrs)", value=28, min_value=1, max_value=52,
            help="Median age of houses within the block."
        )
        total_rooms = st.number_input(
            "Total Rooms", value=2000, min_value=1, max_value=40000,
            help="Sum of all rooms across every household in the block."
        )
        population = st.number_input(
            "Population", value=1200, min_value=1, max_value=40000,
            help="Total residents in the block."
        )
    with c2:
        total_bedrooms = st.number_input(
            "Total Bedrooms", value=400, min_value=0, max_value=7000,
            help="Total bedrooms in the block. Set to 0 to let the model auto-impute."
        )
        households = st.number_input(
            "Households", value=400, min_value=1, max_value=7000,
            help="Number of home units in the block."
        )
        median_income = st.number_input(
            "Median Income (×$10k)", value=3.50, min_value=0.50, max_value=15.0,
            step=0.10, format="%.2f",
            help="Median household income in tens of thousands. 3.5 → $35,000."
        )

    if households > 0 and total_rooms > 0:
        with st.expander("📐 Derived block ratios (auto-calculated)"):
            r1, r2, r3 = st.columns(3)
            r1.metric("Rooms / HH",    round(total_rooms / households, 2))
            r2.metric("People / HH",   round(population  / households, 2))
            r3.metric("Bedroom ratio", round(total_bedrooms / total_rooms, 3) if total_bedrooms else "—")

    st.markdown("")
    predict_btn = st.button(
        "🏠 Predict House Price",
        type="primary",
        use_container_width=True,
    )

# ── Right column: Result ──────────────────────────────────────────────────────

with col_result:
    st.markdown('<div class="section-header style="color:#ffffff">📈 Prediction Result</div>', unsafe_allow_html=True)

    if predict_btn:
        if not model_exists and not predictor.is_loaded:
            st.error("No trained model found. Train first → sidebar **🚀 Train Model**.")
        else:
            with st.spinner("Calculating …"):
                try:
                    bd = None if total_bedrooms == 0 else float(total_bedrooms)
                    price = predictor.predict(
                        longitude=float(longitude),
                        latitude=float(latitude),
                        housing_median_age=float(housing_median_age),
                        total_rooms=float(total_rooms),
                        total_bedrooms=bd,
                        population=float(population),
                        households=float(households),
                        median_income=float(median_income),
                        ocean_proximity=ocean_proximity,
                    )
                    st.session_state.last_prediction = price
                    st.session_state.last_inputs = dict(
                        ocean_proximity=ocean_proximity,
                        latitude=latitude, longitude=longitude,
                        median_income=median_income,
                        housing_median_age=housing_median_age,
                        households=households, total_rooms=total_rooms,
                        population=population, total_bedrooms=total_bedrooms,
                    )
                except FileNotFoundError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Prediction error: {exc} = Please Train the Model Again → sidebar **🚀 Train Model**.")

    if st.session_state.last_prediction is not None:
        price  = st.session_state.last_prediction
        inp    = st.session_state.last_inputs

        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">Estimated Median House Value</div>
            <div class="result-price">{fmt_currency(price)}</div>
            <div class="result-note">
                📍 {inp.get('ocean_proximity','—')} &nbsp;·&nbsp;
                Lat {inp.get('latitude',0):.3f}, Lon {inp.get('longitude',0):.3f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Median Income", f"${inp.get('median_income', 0) * 10_000:,.0f}")
        m2.metric("Housing Age",   f"{inp.get('housing_median_age', 0)} yrs")
        m3.metric("Households",    f"{inp.get('households', 0):,}")

        m4, m5, m6 = st.columns(3)
        m4.metric("Total Rooms",  f"{inp.get('total_rooms', 0):,}")
        m5.metric("Population",   f"{inp.get('population', 0):,}")
        bd_v = inp.get("total_bedrooms", 0)
        m6.metric("Bedrooms",     f"{bd_v:,}" if bd_v else "Auto-imputed")

        st.markdown("")
        low, high = price * 0.90, price * 1.10
        st.info(
            f"💡 **Estimated range:** {fmt_currency(low)} – {fmt_currency(high)}\n\n"
            "Typical test MAE ≈ $33 k · Actual value likely falls within ±10 %."
        )

    else:
        st.markdown("""
        <div class="placeholder-card">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🏡</div>
            <div style="font-size: 1.1rem; font-weight: 600; color: #64748b; margin-bottom: .5rem;">
                No prediction yet
            </div>
            <div style="font-size: .9rem;">
                Fill in the property details on the left<br>
                and click <b>🏠 Predict House Price</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if not model_exists:
            st.markdown("")
            st.warning(
                "⚠️ **No trained model found.**  \n"
                "Go to the sidebar → **🚀 Train Model** first."
            )

# ── Footer ────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    '<div class="footer">House Price Predictor · HistGradientBoostingRegressor · '
    'California Housing Dataset · Built with Streamlit</div>'
    '<p style="text-align:center">Made with 💖 by Kunal Kushwaha</p>',
    
    unsafe_allow_html=True,
)