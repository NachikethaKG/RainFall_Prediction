import streamlit as st
import numpy as np
import joblib

# Load trained pipeline
model = joblib.load('rainfall_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("🌧️ Rainfall Prediction Classifier")
st.write("Enter atmospheric conditions to predict if it will rain tomorrow.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    min_temp = st.number_input("Minimum Temperature (°C)", value=15.0, step=0.1)
    max_temp = st.number_input("Maximum Temperature (°C)", value=28.0, step=0.1)
    rain_today = st.selectbox("Did it rain today?", options=["No", "Yes"])

with col2:
    humidity_9am = st.slider("Humidity at 9 AM (%)", 0, 100, 65)
    humidity_3pm = st.slider("Humidity at 3 PM (%)", 0, 100, 50)
    pressure_9am = st.number_input("Pressure at 9 AM (hPa)", value=1015.0, step=0.5)
    pressure_3pm = st.number_input("Pressure at 3 PM (hPa)", value=1012.0, step=0.5)

# Predict button
if st.button("Predict Rainfall"):
    rain_today_encoded = 1 if rain_today == "Yes" else 0
    input_data = np.array([[min_temp, max_temp, humidity_9am, humidity_3pm, pressure_9am, pressure_3pm, rain_today_encoded]])
    
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1] * 100

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **Rain Expected Tomorrow** (Confidence: {probability:.1f}%)")
    else:
        st.success(f"☀️ **No Rain Expected Tomorrow** (Confidence: {100 - probability:.1f}%)")