import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "heart_disease_prediction_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Place heart_disease_prediction_model.pkl "
            "in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

st.title("Heart Disease Prediction")
st.caption("Educational machine-learning demonstration — not a medical diagnostic tool.")

st.info(
    "Enter the 11 input features used during model training. "
    "The application returns the model's predicted class and estimated probability."
)

with st.form("prediction_form"):
    st.subheader("Personal and clinical input features")

    age = st.number_input("Age (years)", min_value=1, max_value=120, value=45, step=1)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type", ["ASY", "ATA", "NAP", "TA"])

    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=1, max_value=300, value=120, step=1
    )
    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        min_value=0, max_value=1000, value=200, step=1,
        help="If the original dataset represents an unavailable measurement as 0, the trained pipeline will apply its learned imputation."
    )
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])

    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.number_input(
        "Maximum Heart Rate",
        min_value=1, max_value=300, value=150, step=1
    )
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
    oldpeak = st.number_input(
        "Oldpeak",
        min_value=-5.0, max_value=15.0, value=0.0, step=0.1,
        format="%.1f"
    )
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    # Match training-time cleaning: zero cholesterol was treated as missing.
    cholesterol_value = np.nan if cholesterol == 0 else cholesterol

    row = pd.DataFrame([{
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
        "ST_Slope": st_slope
    }])

    try:
        model = load_model()
        prediction = int(model.predict(row)[0])

        st.subheader("Model output")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            classes = list(model.classes_)
            positive_index = classes.index(1)
            probability = float(probabilities[positive_index])
            st.metric("Estimated probability for class 1", f"{probability:.1%}")

        if prediction == 1:
            st.warning("The model predicted: Heart disease class (1).")
        else:
            st.success("The model predicted: No heart disease class (0).")

        st.caption(
            "This is a statistical model output, not a diagnosis or an assessment "
            "of an individual's actual health. Do not use it to make medical decisions."
        )

        with st.expander("View submitted input"):
            st.dataframe(row, use_container_width=True)

    except Exception as exc:
        st.error(f"Could not run the model: {exc}")
        st.write(
            "Check that the model file is beside app.py and that the installed "
            "scikit-learn version matches the version used to create the model."
        )

st.divider()
st.caption("Academic project prototype | Heart Disease Classification")
