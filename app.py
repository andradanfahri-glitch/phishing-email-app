import streamlit as st
import joblib

# Load model dan vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Judul aplikasi
st.title("📧 Deteksi Phishing Email")

st.write("Masukkan isi email yang ingin diperiksa.")

# Input email
email = st.text_area(
    "Isi Email",
    height=200,
    placeholder="Contoh: Dear customer, click the link below to verify your account..."
)

# Tombol prediksi
if st.button("Prediksi"):

    if email.strip() == "":
        st.warning("Silakan masukkan isi email terlebih dahulu.")
    else:

        data = vectorizer.transform([email])

        hasil = model.predict(data)[0]
        probabilitas = model.predict_proba(data)[0]

        st.subheader("Hasil Prediksi")

        if hasil == "Phishing Email":
            st.error("⚠️ Email ini terindikasi PHISHING")
        else:
            st.success("✅ Email ini AMAN")

        st.subheader("Probabilitas")

        st.write(f"Safe Email : {probabilitas[0]*100:.2f}%")
        st.write(f"Phishing Email : {probabilitas[1]*100:.2f}%")

        st.progress(float(max(probabilitas)))