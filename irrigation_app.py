# Save as irrigation_app.py
import streamlit as st
import joblib
import numpy as np

st.title("🌱 Smart Irrigation AI System")

# Load models
nmc_model = joblib.load('/home/prsimplantai/Downloads/soil-omc/omc-data/unified_nmc_model.pkl')
omc_model = joblib.load('/home/prsimplantai/Downloads/soil-omc/omc-data/unified_omc_model.pkl')
ts_model = joblib.load('/home/prsimplantai/Downloads/soil-omc/omc-data/unified_timeseries_model.pkl')
nmc_scaler = joblib.load('/home/prsimplantai/Downloads/soil-omc/omc-data/unified_nmc_scaler.pkl')

st.header("📊 Current Soil Conditions")
col1, col2, col3 = st.columns(3)
with col1:
    clay = st.slider("Clay (%)", 0, 100, 20)
with col2:
    silt = st.slider("Silt (%)", 0, 100, 30)
with col3:
    sand = st.slider("Sand (%)", 0, 100, 50)

if st.button("Predict Soil Behavior"):
    # Predict NMC
    features = np.array([[0, 5, sand, silt, clay]])  # Co, Gr, Sa, Si, Cl
    features_scaled = nmc_scaler.transform(features)
    nmc = nmc_model.predict(features_scaled)[0]
    
    st.success(f"🌊 Predicted Natural Moisture: **{nmc:.1f}%**")
    
    # Irrigation recommendation
    if nmc < 15:
        st.warning("💧 SOIL IS DRY - Irrigation recommended")
    elif nmc < 25:
        st.info("✅ Soil moisture is adequate")
    else:
        st.warning("⚠️ Soil is very wet - Reduce irrigation")

st.header("📈 Real-time Moisture")
current_moisture = st.slider("Current sensor reading", 0.0, 0.6, 0.4, 0.01)
if current_moisture < 0.344:
    st.error("🚨 IRRIGATION NEEDED IMMEDIATELY!")
elif current_moisture > 0.5:
    st.success("✅ Soil is well-watered")
else:
    st.info("👍 Soil moisture is acceptable")
