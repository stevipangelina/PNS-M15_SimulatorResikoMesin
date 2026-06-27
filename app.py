import streamlit as st 
import numpy as np 
import pandas as pd 
import joblib

st.set_page_config(
    page_title="Simulator Risiko Mesin",
    page_icon="🌿",
    layout="wide"
)

def load_css(file_name):
    try:
        with open(file_name, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except:
        st.error(f"File {file_name} tidak ditemukan. Pastikan file CSS berada di folder yang sama.")

load_css("style.css")

# Memuat model dan scaler dari disk (bukan melatih ulang)
try:
    model = joblib.load('model_risiko_v1.joblib')
    scaler = joblib.load('scaler_risiko_v1.joblib')
except:
    st.error("File model atau scaler (.joblib) tidak ditemukan. Pastikan sudah diupload!")
    st.stop()

st.markdown("""
<div class="hero-box">
    <div class="hero-title">🌿 Simulator Risiko Kegagalan Mesin</div>
    <div class="hero-subtitle">
        Sistem pemantauan kesehatan mesin berbasis AI untuk operasional yang presisi 📈
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="slider-box"> <div class="slider-title">✍🏻 Atur Parameter Sensor</div></div>
""", unsafe_allow_html=True)

col_slider1, col_slider2 = st.columns(2)
with col_slider1:
    suhu = st.slider("🌡️ Suhu Mesin:", 0, 150, 80)
with col_slider2:
    getaran = st.slider("〰️ Getaran Mesin:", 0, 20, 6)

data_input = np.array([[suhu, getaran]])
data_scaled = scaler.transform(data_input)
hasil = model.predict(data_scaled)[0]

# Drift Check (Sesuai panduan Minggu 15)
is_drift = True if (suhu > 120 or suhu < 10) else False

st.subheader("📊 Hasil Simulasi Risiko")
col1, col2 = st.columns(2) 
col1.metric("Prediksi Skor Risiko", f"{hasil:.2f}", "Poin") 
col2.write(f"Skenario suhu {suhu} dan getaran {getaran} menghasilkan estimasi risiko sebesar {hasil:.2f}.") 

if is_drift:
    st.warning("⚠️ WARNING: Terdeteksi Drift (Input di luar jangkauan data latih). Hasil mungkin tidak akurat!")
else:
    st.success("✅ Sistem Stabil: Data input sesuai dengan profil model.")

st.subheader("🎯 Integritas Data")
st.caption("Data telah dianonymisasi sesuai standar privasi perusahaan.")