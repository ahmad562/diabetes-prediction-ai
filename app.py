# ============================================================
# NAVTTC AI Project — Disease Prediction System
# Step 5: Streamlit Web Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title = "Diabetes Risk Predictor",
    page_icon  = "🏥",
    layout     = "wide"
)

# ── LOAD MODEL & SCALER ──────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl',  'rb') as f: model  = pickle.load(f)
    with open('scaler.pkl', 'rb') as f: scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ── CUSTOM CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        color: #0D9488; text-align: center; margin-bottom: 0;
    }
    .sub-title {
        text-align: center; color: #64748B;
        font-size: 1rem; margin-bottom: 2rem;
    }
    .result-high {
        background: #FEE2E2; border-left: 5px solid #EF4444;
        padding: 1.2rem 1.5rem; border-radius: 8px;
        font-size: 1.2rem; font-weight: 600; color: #991B1B;
    }
    .result-low {
        background: #DCFCE7; border-left: 5px solid #22C55E;
        padding: 1.2rem 1.5rem; border-radius: 8px;
        font-size: 1.2rem; font-weight: 600; color: #166534;
    }
    .metric-box {
        background: #F0FDFA; border: 1px solid #99F6E4;
        border-radius: 10px; padding: 1rem;
        text-align: center;
    }
    .section-header {
        font-size: 1.2rem; font-weight: 700;
        color: #0B1F3A; border-bottom: 2px solid #0D9488;
        padding-bottom: 4px; margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── HEADER ───────────────────────────────────────────────────
st.markdown('<p class="main-title">🏥 Diabetes Risk Prediction System</p>',
            unsafe_allow_html=True)
st.markdown('<p class="sub-title">NAVTTC AI Course Project · Powered by Machine Learning</p>',
            unsafe_allow_html=True)

# ── SIDEBAR — PATIENT INPUT ──────────────────────────────────
with st.sidebar:
    st.markdown("## 👤 Patient Information")
    st.markdown("Enter the patient's health details below:")
    st.markdown("---")

    pregnancies = st.number_input("Pregnancies",
                    min_value=0, max_value=20, value=1,
                    help="Number of times pregnant")

    glucose     = st.slider("Glucose Level (mg/dL)",
                    min_value=50, max_value=250, value=120,
                    help="Plasma glucose concentration")

    blood_pressure = st.slider("Blood Pressure (mm Hg)",
                    min_value=30, max_value=140, value=72,
                    help="Diastolic blood pressure")

    skin_thickness = st.slider("Skin Thickness (mm)",
                    min_value=5, max_value=100, value=29,
                    help="Triceps skin fold thickness")

    insulin     = st.slider("Insulin Level (μU/ml)",
                    min_value=10, max_value=500, value=125,
                    help="2-Hour serum insulin")

    bmi         = st.number_input("BMI (kg/m²)",
                    min_value=10.0, max_value=70.0, value=28.0, step=0.1,
                    help="Body mass index")

    dpf         = st.number_input("Diabetes Pedigree Function",
                    min_value=0.05, max_value=3.0, value=0.47, step=0.01,
                    help="Genetic diabetes risk score")

    age         = st.number_input("Age (years)",
                    min_value=18, max_value=100, value=30,
                    help="Patient age")

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Diabetes Risk", use_container_width=True)

# ── MAIN CONTENT ─────────────────────────────────────────────
col1, col2 = st.columns([1.2, 1])

# LEFT — Prediction Result
with col1:
    st.markdown('<p class="section-header">📋 Prediction Result</p>',
                unsafe_allow_html=True)

    if predict_btn:
        # Prepare input
        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                 skin_thickness, insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0]
        risk_pct     = probability[1] * 100

        # Show result
        if prediction == 1:
            st.markdown(
                f'<div class="result-high">⚠️ HIGH RISK — Diabetes Likely<br>'
                f'<small>Risk Score: {risk_pct:.1f}%</small></div>',
                unsafe_allow_html=True)
            st.warning("Please consult a healthcare professional immediately.")
        else:
            st.markdown(
                f'<div class="result-low">✅ LOW RISK — Diabetes Unlikely<br>'
                f'<small>Risk Score: {risk_pct:.1f}%</small></div>',
                unsafe_allow_html=True)
            st.info("Maintain a healthy lifestyle to keep risk low.")

        st.markdown("#### 📊 Risk Probability")

        # Probability bar chart
        fig, ax = plt.subplots(figsize=(6, 2.5))
        bars = ax.barh(['Not Diabetic', 'Diabetic'],
                       [probability[0]*100, probability[1]*100],
                       color=['#0D9488', '#EF4444'], height=0.4)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Probability (%)')
        ax.axvline(50, color='gray', linestyle='--', lw=1, alpha=0.5)
        for bar, val in zip(bars, [probability[0]*100, probability[1]*100]):
            ax.text(val + 1, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Input summary table
        st.markdown("#### 🧾 Patient Data Summary")
        summary = pd.DataFrame({
            'Feature': ['Pregnancies', 'Glucose', 'Blood Pressure',
                        'Skin Thickness', 'Insulin', 'BMI',
                        'Diabetes Pedigree', 'Age'],
            'Value': [pregnancies, glucose, blood_pressure,
                      skin_thickness, insulin, bmi, dpf, age],
            'Unit': ['count', 'mg/dL', 'mm Hg',
                     'mm', 'μU/ml', 'kg/m²', 'score', 'years']
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

    else:
        st.info("👈 Enter patient details in the sidebar and click **Predict**.")
        st.markdown("""
        **How to use:**
        1. Fill in patient health values on the left
        2. Click the **Predict** button
        3. See the diabetes risk result instantly

        **About the model:**
        - Algorithm: Decision Tree Classifier
        - Training data: 768 patients (PIMA Indians Dataset)
        - Test accuracy: 76%
        - Best Recall: 72.2% (catches most diabetic cases)
        """)

# RIGHT — Dataset Insights
with col2:
    st.markdown('<p class="section-header">📈 Dataset Insights</p>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Feature Importance", "Data Overview"])

    with tab1:
        # Feature importance chart
        df_raw = pd.read_csv('data/diabetes_cleaned.csv')
        corr   = df_raw.corr()['Outcome'].drop('Outcome').abs().sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        colors  = ['#0D9488' if v < 0.3 else '#6366F1' if v < 0.4 else '#EF4444'
                   for v in corr.values]
        ax.barh(corr.index, corr.values, color=colors, height=0.55, edgecolor='white')
        ax.set_xlabel('Correlation with Outcome')
        ax.set_title('Feature Relevance to Diabetes', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.caption("🔴 High · 🟣 Medium · 🟢 Low correlation with diabetes")

    with tab2:
        df_raw  = pd.read_csv('data/diabetes_cleaned.csv')
        total   = len(df_raw)
        diab    = df_raw['Outcome'].sum()
        no_diab = total - diab

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Patients", total)
        c2.metric("Diabetic",       f"{diab} ({diab/total*100:.0f}%)")
        c3.metric("Not Diabetic",   f"{no_diab} ({no_diab/total*100:.0f}%)")

        st.markdown("**Feature Statistics:**")
        st.dataframe(
            df_raw.drop('Outcome', axis=1).describe().round(2),
            use_container_width=True
        )

# ── FOOTER ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>🎓 NAVTTC AI Course Project · "
    "Disease Prediction System · Built with Python & Streamlit</small></center>",
    unsafe_allow_html=True
)