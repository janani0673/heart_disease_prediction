import streamlit as st
import pandas as pd
import joblib
import os

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="centered",
    page_icon="assets/logo.png"
)

# ===============================
# Custom CSS: Background & Clean Layout
# ===============================
page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
background-image: url("assets/background.jpg");
background-size: cover;
background-position: center;
background-repeat: no-repeat;
}

[data-testid="stHeader"] {visibility: hidden;}  /* hide menu header */
[data-testid="stToolbar"] {visibility: hidden;} /* hide top toolbar */
footer {visibility: hidden;}                     /* hide footer */
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)


# ===============================
# Logo 
# ===============================

st.title("❤️ Heart Disease Prediction System")

# ===============================
# Load Pipeline
# ===============================
PIPELINE_PATH = "models/heart_pipeline.pkl"
if not os.path.exists(PIPELINE_PATH):
    st.error("❌ Model not found. Run train_model.py first.")
    st.stop()

pipeline = joblib.load(PIPELINE_PATH)

# ===============================
# User Inputs
# ===============================
st.subheader("🧑 Patient Details")

age = st.number_input("Age", 20, 100, 45)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain = st.selectbox(
    "Chest Pain Type",
    ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
)
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
st_slope = st.selectbox("ST Segment Slope", ["Up", "Flat", "Down"])

# ===============================
# Prediction
# ===============================
if st.button("🔍 Predict"):

    # Convert Yes/No → 1/0 for numeric columns
    input_df = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "Chest_Pain_Type": chest_pain,
        "Resting_BP": resting_bp,
        "Cholesterol": cholesterol,
        "Fasting_Blood_Sugar": 1 if fasting_bs == "Yes" else 0,
        "Resting_ECG": resting_ecg,
        "Max_Heart_Rate": max_hr,
        "Exercise_Induced_Angina": 1 if exercise_angina == "Yes" else 0,
        "ST_Slope": st_slope
    }])

    # Predict probability
    probability = pipeline.predict_proba(input_df)[0][1] * 100

    st.markdown("---")

    # ===============================
    # High Risk
    # ===============================
    if probability >= 35:
        st.error(f"⚠️ Heart Disease Risk Detected ({probability:.2f}%)")

        # ===============================
        # Rule-Based Disease Name
        # ===============================
        disease = "Heart Disease (General Risk)"
        if chest_pain == "Asymptomatic" and st_slope == "Down":
            disease = "Coronary Artery Disease"
        elif chest_pain == "Typical Angina" and exercise_angina == "Yes":
            disease = "Stable Angina"
        elif resting_ecg == "ST-T Abnormality" and resting_bp > 140:
            disease = "Ischemic Heart Disease"
        elif max_hr < 100:
            disease = "Bradycardia"
        elif cholesterol > 300:
            disease = "Atherosclerosis"

        st.subheader("🩻 Probable Heart Condition")
        st.warning(f"🫀 {disease}")

        # ===============================
        # Lifestyle & Diet Recommendations
        # ===============================
        st.subheader("🩺 Recommendations")

        st.markdown("### 🏃 Exercise")
        st.markdown("""
        - Brisk walking (30 min/day)
        - Yoga & breathing exercises
        - Light cycling or swimming
        """)

        st.markdown("### 🥗 Healthy Foods")
        st.markdown("""
        - Green vegetables (spinach, broccoli)
        - Fruits (apple, berries, oranges)
        - Omega-3 rich fish
        - Whole grains & nuts
        """)

        st.markdown("### 🚫 Avoid")
        st.markdown("""
        - Junk & fried foods
        - Excess salt & sugar
        - Smoking & alcohol
        """)

        st.markdown("### ❤️ Lifestyle Tips")
        st.markdown("""
        - Sleep 7–8 hours daily
        - Maintain healthy weight
        - Reduce stress
        - Regular medical checkups
        """)

    else:
        st.success(f"✅ No Heart Disease Detected ({probability:.2f}%)")
        st.balloons()
