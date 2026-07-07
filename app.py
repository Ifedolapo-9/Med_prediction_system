import streamlit as st
import joblib
import pandas as pd

model        = joblib.load("disease_model.pkl")
le_gender    = joblib.load("le_gender.pkl")
le_fever     = joblib.load("le_fever.pkl")
le_cough     = joblib.load("le_cough.pkl")
le_headache  = joblib.load("le_headache.pkl")
le_body_pain = joblib.load("le_body_pain.pkl")
le_disease   = joblib.load("le_disease.pkl")

st.title("🏥 Queens Hospital Akure — AI Disease Predictor")
st.markdown("Enter the patient's symptoms below to get an AI-powered disease prediction.")

st.header("Patient Information")

age       = st.slider("Age", 1, 100, 30)
gender    = st.selectbox("Gender", ["Male", "Female"])
fever     = st.selectbox("Fever",     ["Yes", "No"])
cough     = st.selectbox("Cough",     ["Yes", "No"])
headache  = st.selectbox("Headache",  ["Yes", "No"])
body_pain = st.selectbox("Body Pain", ["Yes", "No"])

if st.button("Predict Disease"):
    gender_enc    = le_gender.transform([gender])[0]
    fever_enc     = le_fever.transform([fever])[0]
    cough_enc     = le_cough.transform([cough])[0]
    headache_enc  = le_headache.transform([headache])[0]
    body_pain_enc = le_body_pain.transform([body_pain])[0]

    input_data = pd.DataFrame(
        [[age, gender_enc, fever_enc, cough_enc, headache_enc, body_pain_enc]],
        columns=["Age", "Gender", "Fever", "Cough", "Headache", "Body_Pain"]
    )

    prediction = model.predict(input_data)
    disease    = le_disease.inverse_transform(prediction)[0]

    st.success(f"Predicted Disease: **{disease}**")

    st.markdown("---")
    st.subheader("Patient Summary")
    st.write(f"- **Age:** {age}")
    st.write(f"- **Gender:** {gender}")
    st.write(f"- **Fever:** {fever}")
    st.write(f"- **Cough:** {cough}")
    st.write(f"- **Headache:** {headache}")
    st.write(f"- **Body Pain:** {body_pain}")
    st.info("This prediction is AI-assisted. Always consult a qualified medical professional for diagnosis.")
