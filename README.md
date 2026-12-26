# Prediksi Keinginan Pindah Kerja — Streamlit App

Aplikasi frontend berbasis **Streamlit** untuk **Tahap 6 (Deployment)** UAS Bengkel Koding Data Science, Universitas Dian Nuswantoro.

- **Penyusun:** Ariq Arsalan (`A11.2023.15277`)
- **Model:** `Random Forest (Ensemble Bagging)` — `3. Hyperparameter Tuning + SMOTE`
- **Performa Data Uji:** Accuracy `0.8890` | Precision `0.7978` | Recall `0.7462` | F1-Score `0.7711`

## Struktur File

```text
├── app.py                        # Form prediksi Streamlit yang ringan
├── best_model_pipeline.joblib    # Pipeline preprocessing dan model terbaik
├── requirements.txt              # Dependensi inti untuk Streamlit Cloud
├── .streamlit/config.toml        # Tema minimalis
└── .gitignore                    # Mengabaikan cache & virtual environment
```

Aplikasi difokuskan pada input 22 fitur dan prediksi. Model baru dimuat saat
tombol prediksi ditekan; tab EDA dan prediksi batch dihilangkan agar halaman
lebih ringan. Artifact deployment menyimpan preprocessing dan Random Forest.
SMOTE hanya dipakai saat pelatihan, sehingga tidak diperlukan saat prediksi.

## Menjalankan Secara Lokal

```bash
streamlit run app.py
```

## Deployment ke Streamlit Cloud

1. Push seluruh file proyek (termasuk `app.py`, `best_model_pipeline.joblib`, `requirements.txt`, dan `.streamlit/config.toml`) ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih **New app**, lalu hubungkan ke repositori GitHub tersebut.
3. Pada **Main file path**, isi `app.py`.
4. Pada **Advanced settings**, pilih **Python 3.11** atau **3.12** sesuai versi training `scikit-learn==1.6.1`.
5. Klik **Deploy** dan pastikan aplikasi dapat diakses secara publik.
