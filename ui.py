import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Pengaturan Tampilan UI/UX (Modern Minimalist & Earth Tones)
st.set_page_config(page_title="CardioGuard AI", layout="centered", page_icon="🌿")
st.markdown("""
<style>
    .main {background-color: #F9F8F6;} /* Krem pastel bersih */
    h1, h2, h3 {color: #4A5D4E; font-family: 'Helvetica Neue', sans-serif;} /* Hijau Sage */
    .stButton>button {background-color: #8FBC8F; color: white; border-radius: 6px; border: none; padding: 10px 20px;}
    .stButton>button:hover {background-color: #6B8E23;}
</style>
""", unsafe_allow_html=True)

st.title("🌿 CardioGuard: Sistem Deteksi Risiko Jantung")
st.write("Aplikasi skrining kesehatan berbasis AI menggunakan model **Decision Tree Classifier** (Akurasi: 62.36%).")

st.divider()

# 2. Memuat Engine Model AI (.pkl)
try:
    model = joblib.load("dt_heart_numeric_model.pkl")
except:
    st.error("⚠️ File 'dt_heart_numeric_model.pkl' tidak ditemukan di folder yang sama dengan app.py.")
    st.stop()

st.write("### 🩺 Input Parameter Klinis Pasien")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia Pasien (Tahun)", min_value=1, max_value=120, value=45)
    sex_pilihan = st.selectbox("Jenis Kelamin", ["Male", "Female"])
    sex_num = 1 if sex_pilihan == "Male" else 0

with col2:
    chol = st.number_input("Tingkat Kolesterol / chol (mg/dl)", min_value=100, max_value=600, value=210)
    dataset_pilihan = st.selectbox("Lokasi Asal Data Medis (Rumah Sakit)", ["Cleveland", "Hungary", "Switzerland", "Long Beach"])
    dataset_dict = {"Cleveland": 0, "Hungary": 1, "Switzerland": 2, "Long Beach": 3}
    dataset_num = dataset_dict[dataset_pilihan]

# 3. Tombol Eksekusi Prediksi
if st.button("Jalankan Prediksi"):
    # Menyusun array sesuai urutan fitur saat training: ['age', 'chol', 'sex_num', 'dataset_num']
    input_pasien = np.array([[age, chol, sex_num, dataset_num]])
    
    prediksi = model.predict(input_pasien)
    
    st.divider()
    if prediksi[0] == 1:
        st.error("🚨 **HASIL PREDIKSI: PASIEN BERISIKO TINGGI PENYAKIT JANTUNG**")
        st.info("💡 **Rekomendasi Medis:** Disarankan segera berkonsultasi dengan dokter spesialis jantung untuk pemeriksaan penunjang.")
    else:
        st.success("✅ **HASIL PREDIKSI: PASIEN DALAM KONDISI AMAN (RISIKO RENDAH)**")
        st.info("💡 **Rekomendasi Medis:** Pertahankan diet rendah lemak jenuh, olahraga teratur, dan kontrol rutin.")