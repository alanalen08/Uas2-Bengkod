# Prediksi Keinginan Pindah Kerja — Streamlit App

Aplikasi frontend berbasis **Streamlit** untuk **Tahap 6 (Deployment)** UAS Bengkel Koding Data Science, Universitas Dian Nuswantoro.

- **Penyusun:** Ariq Arsalan (`A11.2023.15277`)
- **Model:** `Random Forest (Ensemble Bagging)` — `3. Hyperparameter Tuning + SMOTE`
- **Performa Data Uji:** Accuracy `0.8890` | Precision `0.7978` | Recall `0.7462` | F1-Score `0.7711`

## Struktur File

```text
├── app.py                        # Form prediksi Streamlit yang ringan
├── inference.py                  # Preprocessing dan inferensi Python standar
├── model_metadata.json           # Metadata pipeline yang sudah dilatih
├── forest.bin.gz                 # Random Forest dalam format biner terkompresi
├── .streamlit/config.toml         # Tema Streamlit
└── requirements.txt              # Hanya Streamlit sebagai dependency langsung
```

Aplikasi difokuskan pada input 22 fitur dan prediksi. Preprocessing dan
Random Forest diekspor ke format ringan agar aplikasi tidak perlu memasang
scikit-learn, SciPy, imbalanced-learn, joblib, NumPy, atau pandas secara
langsung. SMOTE hanya digunakan saat pelatihan. Model dimuat saat prediksi
pertama dan digunakan kembali setelahnya.

## Menjalankan Secara Lokal

```bash
streamlit run app.py
```

## Deployment ke Streamlit Cloud

1. Push file aplikasi, `inference.py`, `model_metadata.json`, `forest.bin.gz`, dan `requirements.txt` ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih **New app**, lalu hubungkan ke repositori GitHub tersebut.
3. Pada **Main file path**, isi `app.py`.
4. Pilih versi Python yang didukung Streamlit Cloud.
5. Klik **Deploy** dan pastikan aplikasi dapat diakses secara publik.
