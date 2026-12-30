import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ------------------------------------------------------------
# Page setup and visual styling
# ------------------------------------------------------------
st.set_page_config(
    page_title="CardioInsight | Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px;}
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px;
        background: linear-gradient(120deg, #142b3b 0%, #234b59 58%, #287b78 100%);
        color: #ffffff; margin-bottom: 1.25rem;
    }
    .hero h1 {color: #ffffff; font-size: 2.15rem; margin: 0 0 .35rem 0;}
    .hero p {color: #e2f1f0; margin: 0; font-size: 1rem;}
    .section-card {
        border: 1px solid rgba(128,145,158,.28); border-radius: 14px;
        padding: 1rem 1.15rem; margin: .35rem 0 1rem 0;
        background: rgba(128,145,158,.045);
    }
    .small-muted {color: #9aa8b3; font-size: .88rem;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,145,158,.25); padding: .85rem 1rem;
        border-radius: 12px; background: rgba(128,145,158,.05);
    }
    .result-label {font-size: .95rem; opacity: .8; margin-bottom: .25rem;}
    .result-value {font-size: 1.75rem; font-weight: 700; margin-bottom: .25rem;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "heart_disease_prediction_model.pkl"

@st.cache_resource(show_spinner="Loading the trained prediction pipeline...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "heart_disease_prediction_model.pkl was not found. "
            "Upload it to the same GitHub folder as app.py."
        )
    return joblib.load(MODEL_PATH)

# ------------------------------------------------------------
# Sidebar: project information
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## ❤️ CardioInsight")
    st.caption("Heart Disease Classification")
    st.divider()
    st.markdown("**Project workflow**")
    st.markdown("1. Enter the 11 model features\n2. Submit the form\n3. Review the model output")
    st.divider()
    st.markdown("**Model**")
    st.write("Tuned Random Forest pipeline")
    st.markdown("**Runtime**")
    st.write(f"Python {'.'.join(map(str, __import__('sys').version_info[:3]))}")
    st.divider()
    st.caption("Academic machine-learning demonstration. Not a medical device.")

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>Heart Disease Prediction</h1>
  <p>A machine-learning research prototype for exploring patterns in structured health data.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "For education and research only. This model is not clinically validated and must not "
    "be used to diagnose, screen, or make treatment decisions."
)

# ------------------------------------------------------------
# Input form: grouped by feature type / meaning
# ------------------------------------------------------------
st.markdown("### Patient and measurement inputs")
st.write("Enter values for all 11 features used when training the model. Fields are grouped to make the input process easier to follow.")

with st.form("prediction_form", clear_on_submit=False):
    st.markdown("#### 1. Personal information")
    p1, p2 = st.columns(2)
    with p1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=45, step=1)
    with p2:
        sex = st.selectbox("Sex", ["M", "F"], format_func=lambda x: "Male (M)" if x == "M" else "Female (F)")

    st.markdown("#### 2. Clinical measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        resting_bp = st.number_input("Resting blood pressure (mm Hg)", min_value=1, max_value=300, value=120, step=1)
    with c2:
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)", min_value=0, max_value=1000, value=200, step=1,
            help="In the training workflow, a value of 0 was treated as unavailable and passed to the pipeline as missing."
        )
    with c3:
        fasting_bs = st.selectbox("Fasting blood sugar > 120 mg/dL", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

    e1, e2 = st.columns(2)
    with e1:
        chest_pain = st.selectbox("Chest pain type", ["ASY", "ATA", "NAP", "TA"],
                                  format_func=lambda x: {"ASY":"Asymptomatic (ASY)", "ATA":"Atypical angina (ATA)", "NAP":"Non-anginal pain (NAP)", "TA":"Typical angina (TA)"}[x])
    with e2:
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])

    st.markdown("#### 3. Exercise-related measurements")
    x1, x2, x3 = st.columns(3)
    with x1:
        max_hr = st.number_input("Maximum heart rate", min_value=1, max_value=300, value=150, step=1)
    with x2:
        exercise_angina = st.selectbox("Exercise-induced angina", ["N", "Y"], format_func=lambda x: "No (N)" if x == "N" else "Yes (Y)")
    with x3:
        oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=15.0, value=0.0, step=0.1, format="%.1f",
                                  help="ST depression measurement as represented in the dataset.")

    st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])
    st.markdown("<div class='small-muted'>Please check the entered values before submitting.</div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

# ------------------------------------------------------------
# Prediction and results
# ------------------------------------------------------------
if submitted:
    # Match the training-time treatment of zero-coded cholesterol values.
    cholesterol_value = np.nan if cholesterol == 0 else cholesterol

    input_row = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol_value,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }])

    try:
        model = load_model()
        prediction = int(model.predict(input_row)[0])
        probabilities = None
        positive_probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_row)[0]
            model_classes = list(model.classes_)
            if 1 in model_classes:
                positive_probability = float(probabilities[model_classes.index(1)])

        st.divider()
        st.markdown("## Prediction results")
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("#### Model classification")
            if prediction == 1:
                st.error("Predicted class: 1")
                st.markdown("**Dataset label:** Heart disease class (1)")
            else:
                st.success("Predicted class: 0")
                st.markdown("**Dataset label:** No heart disease class (0)")
            st.caption("This is the model's learned class label, not a diagnosis.")
        with right:
            st.markdown("#### Estimated class-1 probability")
            if positive_probability is not None:
                st.metric("Probability for class 1", f"{positive_probability:.1%}")
                st.progress(max(0.0, min(1.0, positive_probability)))
                st.caption("Probability output from the fitted model; it is not an individual's clinical risk.")
            else:
                st.info("This saved estimator does not expose predict_proba().")

        with st.expander("Review submitted feature values"):
            display_row = input_row.copy()
            display_row["Cholesterol"] = display_row["Cholesterol"].fillna("Treated as missing (0 entered)")
            st.dataframe(display_row, use_container_width=True, hide_index=True)

        with st.expander("How to interpret this output"):
            st.write(
                "The classifier returns class 0 or class 1 based on patterns learned from its training data. "
                "The probability, when available, is the estimator's probability estimate for class 1. "
                "It is not necessarily calibrated and should not be interpreted as a medical risk score."
            )
    except Exception as exc:
        st.error("The prediction could not be completed.")
        st.exception(exc)
        st.info("Check that the model file is beside app.py and that the deployed package versions match the model's training environment.")
else:
    st.info("Complete the form and select **Run prediction** to see the model output here.")

# ------------------------------------------------------------
# Model information / transparency
# ------------------------------------------------------------
st.divider()
st.markdown("## About this machine-learning model")
a1, a2, a3 = st.columns(3)
a1.metric("Learning task", "Binary classification")
a2.metric("Estimator", "Random Forest")
a3.metric("Input features", "11")

with st.expander("What happens behind the prediction?"):
    st.markdown("""
    1. **Input collection:** the application collects the 11 feature values.
    2. **Preprocessing:** the saved pipeline applies the same transformations used during training, including numerical imputation/scaling and categorical encoding where configured.
    3. **Inference:** the trained Random Forest produces a class prediction and, if supported, a class-1 probability estimate.
    4. **Display:** the application presents the output and the submitted feature values.

    Keeping preprocessing inside the saved pipeline helps ensure that new inputs are transformed consistently with the training workflow.
    """)

with st.expander("Limitations and responsible use"):
    st.markdown("""
    - The model reflects patterns in its source dataset and may not generalize to other populations.
    - A good test score does not establish clinical validity.
    - Predictions may be affected by data quality, sampling bias, and differences between training and real-world data.
    - Independent external validation, calibration analysis, fairness assessment, and expert review would be needed before considering any clinical application.
    - **Do not use this application for diagnosis or treatment decisions.**
    """)

st.caption("Academic research prototype | Heart Disease Classification | Built with Streamlit and scikit-learn")
