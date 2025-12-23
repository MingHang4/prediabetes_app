import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prediksi Diabetes", page_icon="assets/favicon.png", layout="centered")

col1, col2 = st.columns([1, 6])

with col1:
    st.image("assets/logo.png")

with col2:
    st.markdown(
        "<h1 style='margin-bottom: 0;'>Prediksi Risiko Diabetes</h1>",
        unsafe_allow_html=True
    )

st.markdown("""
<style>
div.stButton > button {
    background-color: #f86e51;
    color: white;
    padding: 10px 24px;
    font-size: 16px;
    border-radius: 8px;
    border: none;
}
div.stButton > button:hover {
    background-color: #d14d37;
}
</style>
""", unsafe_allow_html=True)

# Load model
preprocessor = joblib.load("model/preprocessor.joblib")
model = joblib.load("model/model.joblib")

st.subheader("Masukkan Data")

umur = st.number_input("Umur", 0, 120, 30)
bmi = st.number_input("BMI", 10.0, 80.0, 24.0)
gula = st.number_input("Gula darah", 50, 400, 100)
hba1c = st.number_input("HbA1c", 3.0, 20.0, 5.5)
gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
hipertensi = st.selectbox("Hipertensi", [0, 1])
jantung = st.selectbox("Penyakit jantung", [0, 1])
rokok = st.selectbox("Riwayat merokok", ["Tidak Pernah", "Iya Merokok", "Dulu (sudah berhenti)"])

if st.button("Prediksi"):
    df_input = pd.DataFrame([{
        "gender": gender,
        "age": umur,
        "hypertension": hipertensi,
        "heart_disease": jantung,
        "smoking_history": rokok,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": gula
    }])

    X = preprocessor.transform(df_input)
    prob = model.predict_proba(X)[0][1]

    if prob >= 0.5:
        st.error(f"Risiko tinggi diabetes ({prob:.2%})")
    else:
        st.success(f"Risiko rendah diabetes ({prob:.2%})")
