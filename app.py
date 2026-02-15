import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from io import BytesIO

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="🔧",
    layout="wide"
)

# ---------------- LIGHT BLUE BACKGROUND ----------------
st.markdown("""
    <style>
    .stApp {
        background-color: #E6F2FF;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
le_model = joblib.load("le_model.pkl")
le_operator = joblib.load("le_operator.pkl")
le_fault = joblib.load("le_fault.pkl")
feature_names = joblib.load("feature_names.pkl")

# ---------------- HEADER ----------------
st.markdown("""
    <h1 style='text-align: center; color: #1E88E5;'>
    🔧 AI-Based Predictive Maintenance Dashboard
    </h1>
    <hr>
""", unsafe_allow_html=True)

st.write("Enter real-time machine parameters to predict failure probability.")

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Machine Inputs")

Machine_Model = st.sidebar.selectbox("Machine Model", le_model.classes_)
Avg_Temperature = st.sidebar.number_input("Average Temperature (°C)", value=50.0)
Vibration_Level = st.sidebar.number_input("Vibration Level", value=2.0)
Rotating_Speed = st.sidebar.number_input("Rotating Speed (RPM)", value=1500.0)
Voltage_Fluctuation = st.sidebar.number_input("Voltage Fluctuation", value=5.0)
Torque_Nm = st.sidebar.number_input("Torque (Nm)", value=100.0)
Oil_Viscosity = st.sidebar.number_input("Oil Viscosity", value=10.0)
Ambient_Humidity = st.sidebar.number_input("Ambient Humidity (%)", value=40.0)
Operator_Experience = st.sidebar.selectbox("Operator Experience", le_operator.classes_)
Last_Service_Days = st.sidebar.number_input("Days Since Last Service", value=30.0)
Fault_Code = st.sidebar.selectbox("Fault Code", le_fault.classes_)
Working_Hours_Total = st.sidebar.number_input("Total Working Hours", value=1000.0)

predict_button = st.sidebar.button("🔍 Predict Machine Health")

st.sidebar.markdown("---")
st.sidebar.markdown("<center><b>@ Group 7</b></center>", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if predict_button:

    Stress_Index = Torque_Nm * Vibration_Level
    Rolling_Avg_Temp = Avg_Temperature

    input_df = pd.DataFrame([[
        le_model.transform([Machine_Model])[0],
        Avg_Temperature,
        Vibration_Level,
        Rotating_Speed,
        Voltage_Fluctuation,
        Torque_Nm,
        Oil_Viscosity,
        Ambient_Humidity,
        le_operator.transform([Operator_Experience])[0],
        Last_Service_Days,
        le_fault.transform([Fault_Code])[0],
        Working_Hours_Total,
        2024, 1, 1,
        Rolling_Avg_Temp,
        Stress_Index
    ]], columns=feature_names)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    health_score = (1 - probability) * 100

    # ---------------- RESULTS ----------------
    st.subheader("📊 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Failure Probability", f"{probability:.2%}")

    with col2:
        st.metric("Health Score", f"{health_score:.1f}%")

    st.progress(int(probability * 100))

    if prediction == 1:
        st.error("⚠ HIGH RISK: Immediate Maintenance Recommended!")
    else:
        st.success("✅ Machine Operating Normally")

    # ---------------- SHAP EXPLANATION ----------------
    st.subheader("📊 SHAP Feature Impact")

    # Load training background
    X_train_scaled = joblib.load("X_train_scaled.pkl")

    explainer = shap.LinearExplainer(model, X_train_scaled)
    shap_values = explainer.shap_values(input_scaled)

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values[0]
    }).sort_values(by="Impact", key=abs, ascending=True)

    fig, ax = plt.subplots(figsize=(8,6))
    colors = ["red" if val > 0 else "blue" for val in shap_df["Impact"]]
    ax.barh(shap_df["Feature"], shap_df["Impact"], color=colors)
    ax.set_xlabel("Impact on Failure Prediction")
    ax.set_title("SHAP Feature Contributions")
    st.pyplot(fig)


    # ---------------- PDF REPORT ----------------
    def generate_pdf():
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer)
        elements = []
        styles = getSampleStyleSheet()

        elements.append(Paragraph("Predictive Maintenance Report", styles["Title"]))
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph(f"Failure Probability: {probability:.2%}", styles["Normal"]))
        elements.append(Paragraph(f"Health Score: {health_score:.1f}%", styles["Normal"]))
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph("Top Risk Features:", styles["Heading2"]))
        elements.append(Spacer(1, 0.3 * inch))

        for index, row in shap_df.tail(5).iterrows():
            elements.append(
                Paragraph(f"{row['Feature']} : {row['Impact']:.4f}", styles["Normal"])
            )

        doc.build(elements)
        buffer.seek(0)
        return buffer

    pdf = generate_pdf()

    st.download_button(
        label="📄 Download PDF Report",
        data=pdf,
        file_name="Predictive_Maintenance_Report.pdf",
        mime="application/pdf"
    )
