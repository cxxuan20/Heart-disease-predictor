import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="wide",
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("heart_disease_model.pkl")
    scaler = joblib.load("heart_disease_scaler.pkl")
    return model, scaler

model, scaler = load_model()

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(160deg, #0f2942 0%, #1a3f6f 50%, #0f2942 100%);
    min-height: 100vh;
}

/* Hide streamlit default elements */
#MainMenu, footer, header { visibility: hidden; }

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.5rem;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 1rem;
    color: rgba(255,255,255,0.6);
    margin: 0;
}
.hero-badges {
    display: flex;
    justify-content: center;
    gap: 10px;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.badge {
    background: rgba(46,117,182,0.4);
    border: 1px solid rgba(46,117,182,0.6);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.78rem;
    color: #93C5FD;
    font-weight: 500;
}

/* Card */
.glass-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.card-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #60A5FA;
    margin-bottom: 1rem;
}

/* Result boxes */
.result-high {
    background: linear-gradient(135deg, rgba(220,38,38,0.25), rgba(239,68,68,0.15));
    border: 2px solid rgba(239,68,68,0.6);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    animation: pulse-red 2s infinite;
}
.result-low {
    background: linear-gradient(135deg, rgba(22,163,74,0.25), rgba(34,197,94,0.15));
    border: 2px solid rgba(34,197,94,0.6);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.3); }
    50% { box-shadow: 0 0 20px 6px rgba(239,68,68,0.15); }
}
@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 0 0 rgba(34,197,94,0.3); }
    50% { box-shadow: 0 0 20px 6px rgba(34,197,94,0.15); }
}
.result-icon { font-size: 3rem; margin-bottom: 0.5rem; }
.result-label-high { font-size: 1.8rem; font-weight: 700; color: #FCA5A5; }
.result-label-low  { font-size: 1.8rem; font-weight: 700; color: #86EFAC; }
.result-prob { font-size: 1rem; color: rgba(255,255,255,0.7); margin-top: 0.4rem; }

/* Metric cards */
.metric-row {
    display: flex;
    gap: 8px;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.metric-card {
    flex: 1;
    min-width: 80px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 0.75rem 0.5rem;
    text-align: center;
}
.metric-val { font-size: 1.1rem; font-weight: 600; color: #93C5FD; }
.metric-lbl { font-size: 0.7rem; color: rgba(255,255,255,0.5); margin-top: 3px; }

/* Risk bar */
.risk-bar-wrap {
    margin-top: 1.2rem;
    padding: 0 0.2rem;
}
.risk-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    color: rgba(255,255,255,0.5);
    margin-bottom: 6px;
}
.risk-bar-bg {
    background: rgba(255,255,255,0.1);
    border-radius: 99px;
    height: 12px;
    overflow: hidden;
}
.risk-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.8s ease;
}

/* Risk factors */
.factor-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.factor-name { font-size: 0.85rem; color: rgba(255,255,255,0.8); width: 180px; flex-shrink: 0; }
.factor-bar-bg {
    flex: 1;
    background: rgba(255,255,255,0.08);
    border-radius: 99px;
    height: 8px;
    overflow: hidden;
}
.factor-bar-fill {
    height: 100%;
    border-radius: 99px;
}
.factor-val { font-size: 0.8rem; color: #60A5FA; width: 50px; text-align: right; flex-shrink: 0; }

/* Input labels */
.stSlider label, .stSelectbox label, .stNumberInput label {
    color: rgba(255,255,255,0.8) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    width: 100% !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1D4ED8, #1E40AF) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(37,99,235,0.4) !important;
}

/* Disclaimer */
.disclaimer {
    background: rgba(251,191,36,0.1);
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.78rem;
    color: rgba(255,255,255,0.6);
    margin-top: 1rem;
    line-height: 1.6;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(10,25,47,0.9) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
}
section[data-testid="stSidebar"] * { color: rgba(255,255,255,0.8) !important; }

/* White text for all */
h1, h2, h3, h4, p, label, div { color: rgba(255,255,255,0.9); }

/* Fix selectbox text and background */
div[data-baseweb="select"] * {
    color: #000000 !important;
    background-color: white !important;
}
div[data-baseweb="select"] > div {
    background-color: white !important;
    border-color: rgba(255,255,255,0.3) !important;
}
div[data-baseweb="popover"] * {
    color: #000000 !important;
    background-color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🫀 Heart Disease Risk Predictor</div>
    <div class="hero-sub">Clinical Decision Support System — WQD7003 Data Analytics · Group 6</div>
    <div class="hero-badges">
        <span class="badge">SVM Model</span>
        <span class="badge">Recall: 0.6512</span>
        <span class="badge">ROC-AUC: 0.6983</span>
        <span class="badge">4,238 Patient Records</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Layout: Left inputs | Right results ──────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Patient Information</div>', unsafe_allow_html=True)

    age        = st.slider("🎂  Age (years)",                    32, 70, 50)
    sysBP      = st.slider("💉  Systolic Blood Pressure (mmHg)", 80, 300, 130)
    glucose    = st.slider("🩸  Glucose Level (mg/dL)",          40, 400, 80)
    cigsPerDay = st.slider("🚬  Cigarettes Per Day",              0, 70, 0)

    c1, c2 = st.columns(2)
    with c1:
        gender_label = st.selectbox("👤  Gender", ["Female", "Male"])
    with c2:
        stroke_label = st.selectbox("🧠  Previous Stroke?", ["No", "Yes"])

    st.markdown("</div>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  Predict Heart Disease Risk")

# ── Sidebar: model info ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Model Info")
    st.markdown("**Algorithm:** Support Vector Machine (SVM)")
    st.markdown("**Kernel:** RBF")
    st.markdown("**Training samples:** 5,750 (SMOTE-balanced)")
    st.markdown("**Test samples:** 1,438")
    st.markdown("---")
    st.markdown("### 📈 Performance")
    st.markdown("| Metric | Score |")
    st.markdown("|--------|-------|")
    st.markdown("| Recall | 0.6512 |")
    st.markdown("| ROC-AUC | 0.6983 |")
    st.markdown("| F1-Score | 0.3725 |")
    st.markdown("| Precision | 0.2609 |")
    st.markdown("---")
    st.markdown("### 🔬 Top Risk Factors")
    st.markdown("1. Age")
    st.markdown("2. Systolic BP")
    st.markdown("3. Glucose")
    st.markdown("4. Cigarettes/Day")
    st.markdown("5. Gender")
    st.markdown("6. Prev. Stroke")
    st.markdown("---")

# ── Results panel ─────────────────────────────────────────────────────────────
with right:
    if predict_btn:
        gender_val = 1 if gender_label == "Male" else 0
        stroke_val = 1 if stroke_label == "Yes" else 0

        input_df = pd.DataFrame([[age, sysBP, glucose, cigsPerDay, gender_val, stroke_val]],
                                  columns=["age", "sysBP", "glucose", "cigsPerDay", "Gender", "prevalentStroke"])

        input_scaled = scaler.transform(input_df)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0][1] * 100
        prob_low     = 100 - probability

        # Result box
        if prediction == 1:
            st.markdown(f"""
            <div class="result-high">
                <div class="result-icon">⚠️</div>
                <div class="result-label-high">HIGH RISK</div>
                <div class="result-prob">This patient shows elevated heart disease risk.<br>
                Recommend further clinical evaluation.</div>
            </div>""", unsafe_allow_html=True)
            bar_color = "linear-gradient(90deg, #F87171, #DC2626)"
        else:
            st.markdown(f"""
            <div class="result-low">
                <div class="result-icon">✅</div>
                <div class="result-label-low">LOW RISK</div>
                <div class="result-prob">No elevated heart disease risk detected.<br>
                Continue routine health monitoring.</div>
            </div>""", unsafe_allow_html=True)
            bar_color = "linear-gradient(90deg, #4ADE80, #16A34A)"

        # Risk probability bar
        st.markdown(f"""
        <div class="risk-bar-wrap">
            <div class="risk-bar-label">
                <span>Risk Probability</span>
                <span style="color:white;font-weight:600">{probability:.1f}%</span>
            </div>
            <div class="risk-bar-bg">
                <div class="risk-bar-fill" style="width:{probability}%;background:{bar_color}"></div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Patient summary metrics
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card"><div class="metric-val">{age}</div><div class="metric-lbl">Age</div></div>
            <div class="metric-card"><div class="metric-val">{sysBP}</div><div class="metric-lbl">Sys BP</div></div>
            <div class="metric-card"><div class="metric-val">{glucose}</div><div class="metric-lbl">Glucose</div></div>
            <div class="metric-card"><div class="metric-val">{cigsPerDay}</div><div class="metric-lbl">Cigs/Day</div></div>
            <div class="metric-card"><div class="metric-val">{gender_label[0]}</div><div class="metric-lbl">Gender</div></div>
            <div class="metric-card"><div class="metric-val">{stroke_label[0]}</div><div class="metric-lbl">Stroke</div></div>
        </div>""", unsafe_allow_html=True)

        # Feature contribution bars
        st.markdown('<br><div class="card-title">Feature Contribution</div>', unsafe_allow_html=True)

        # Normalize each feature relative to its range for visual bar
        features = {
            "Age":                (age,        32,  70,  "#60A5FA"),
            "Systolic BP":        (sysBP,      80,  300, "#F472B6"),
            "Glucose":            (glucose,    40,  400, "#34D399"),
            "Cigarettes/Day":     (cigsPerDay, 0,   70,  "#FBBF24"),
            "Gender (Male=1)":    (gender_val, 0,   1,   "#A78BFA"),
            "Prev. Stroke (Y=1)": (stroke_val, 0,   1,   "#FB923C"),
        }

        for name, (val, lo, hi, color) in features.items():
            pct = int(((val - lo) / (hi - lo)) * 100) if hi != lo else 0
            st.markdown(f"""
            <div class="factor-row">
                <div class="factor-name">{name}</div>
                <div class="factor-bar-bg">
                    <div class="factor-bar-fill" style="width:{pct}%;background:{color}"></div>
                </div>
                <div class="factor-val">{val}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="disclaimer">
            ⚠️ <b>Clinical Disclaimer:</b> This tool is a screening support system only and does not provide a clinical diagnosis.
            All results must be reviewed and confirmed by a qualified healthcare professional before any clinical action is taken.
        </div>""", unsafe_allow_html=True)

    else:
        # Placeholder before prediction
        st.markdown("""
        <div class="glass-card" style="text-align:center;padding:3rem 2rem">
            <div style="font-size:3.5rem;margin-bottom:1rem">🫀</div>
            <div style="font-size:1.1rem;font-weight:600;color:rgba(255,255,255,0.8);margin-bottom:0.5rem">
                Ready to Assess
            </div>
            <div style="font-size:0.85rem;color:rgba(255,255,255,0.4);line-height:1.6">
                Fill in the patient details on the left<br>and click <b>Predict</b> to get the risk assessment.
            </div>
        </div>
        <div class="glass-card" style="margin-top:1rem">
            <div class="card-title">About This Tool</div>
            <div style="font-size:0.82rem;color:rgba(255,255,255,0.55);line-height:1.8">
                • Uses a trained <b>SVM model</b> with RBF kernel<br>
                • Optimized to minimize missed diagnoses (Recall)<br>
                • Based on 6 key clinical risk factors from EDA<br>
                • SMOTE-balanced training for class imbalance<br>
                • For screening support — not clinical diagnosis
            </div>
        </div>
        """, unsafe_allow_html=True)