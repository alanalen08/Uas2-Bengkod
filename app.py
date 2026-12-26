"""Streamlit app for predicting training participants' job-change intent."""

from pathlib import Path
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "best_model_pipeline.joblib"

ACTIVE_FEATURES = [
    "kode_kota",
    "indeks_pembangunan_kota",
    "jenis_kelamin",
    "pengalaman_relevan",
    "status_kuliah",
    "pendidikan",
    "jurusan",
    "lama_pengalaman_thn",
    "ukuran_perusahaan",
    "tipe_perusahaan",
    "jeda_pindah_kerja_thn",
    "jam_pelatihan",
    "sumber_info",
    "skor_tes_awal",
    "jumlah_modul_selesai",
    "skor_kepuasan_kerja",
    "persentase_kenaikan_gaji",
    "jarak_rumah_ke_kantor_km",
    "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
    "estimasi_gaji_bulanan_juta",
    "sertifikasi_it",
]


class BengkodDataCleaner:
    def __init__(self):
        self.drop_cols = [
            "id_peserta",
            "tanggal_daftar",
            "sudah_ajukan_resign",
            "kode_departemen_asal",
        ]
        self.clip_cols = [
            "jam_pelatihan",
            "skor_tes_awal",
            "jumlah_modul_selesai",
            "skor_kepuasan_kerja",
            "persentase_kenaikan_gaji",
            "jarak_rumah_ke_kantor_km",
            "estimasi_gaji_bulanan_juta",
        ]
        self.bounds_ = {}

    def _clean_frame(self, X):
        df_c = X.copy()
        df_c = df_c.drop(
            columns=[column for column in self.drop_cols if column in df_c.columns],
            errors="ignore",
        )

        if "indeks_pembangunan_kota" in df_c.columns:
            df_c["indeks_pembangunan_kota"] = pd.to_numeric(
                df_c["indeks_pembangunan_kota"], errors="coerce"
            )
            mask_gt1 = df_c["indeks_pembangunan_kota"] > 1.0
            df_c.loc[mask_gt1, "indeks_pembangunan_kota"] /= 10.0
            df_c.loc[
                (df_c["indeks_pembangunan_kota"] < 0)
                | (df_c["indeks_pembangunan_kota"] > 1),
                "indeks_pembangunan_kota",
            ] = np.nan

        numeric_limits = {
            "jam_pelatihan": (None, 0),
            "skor_tes_awal": (0, 100),
            "estimasi_gaji_bulanan_juta": (None, 0),
        }
        for column, (lower, upper) in numeric_limits.items():
            if column not in df_c.columns:
                continue
            df_c[column] = pd.to_numeric(df_c[column], errors="coerce")
            if lower is None:
                df_c.loc[df_c[column] <= upper, column] = np.nan
            else:
                df_c.loc[
                    (df_c[column] < lower) | (df_c[column] > upper), column
                ] = np.nan

        placeholders = {"?", "-", "tidak diisi", "nan", "none", ""}
        for column in df_c.select_dtypes(include=["object", "string"]).columns:
            values = df_c[column].astype(str).str.strip()
            df_c[column] = values.where(
                ~values.str.lower().isin(placeholders), np.nan
            )

        if "jenis_kelamin" in df_c.columns:
            df_c["jenis_kelamin"] = df_c["jenis_kelamin"].str.title()
        if "pengalaman_relevan" in df_c.columns:
            df_c["pengalaman_relevan"] = df_c["pengalaman_relevan"].str.capitalize()
        if "status_kuliah" in df_c.columns:
            df_c["status_kuliah"] = df_c["status_kuliah"].str.lower().map(
                {
                    "tidak kuliah": "Tidak Kuliah",
                    "full time": "Full Time",
                    "part time": "Part Time",
                }
            )
        if "pendidikan" in df_c.columns:
            df_c["pendidikan"] = df_c["pendidikan"].str.lower().map(
                {"sd": "SD", "smp": "SMP", "sma": "SMA", "s1": "S1", "s2": "S2", "s3": "S3"}
            )
        if "jurusan" in df_c.columns:
            df_c["jurusan"] = df_c["jurusan"].str.lower().map(
                {
                    "stem": "STEM",
                    "bisnis": "Bisnis",
                    "humaniora": "Humaniora",
                    "seni": "Seni",
                    "jurusan lain": "Jurusan Lain",
                    "tidak ada jurusan": "Tidak Ada Jurusan",
                }
            )
        if "ukuran_perusahaan" in df_c.columns:
            df_c["ukuran_perusahaan"] = df_c["ukuran_perusahaan"].replace(
                {"Oct-49": "10-49"}
            )
        if "sumber_info" in df_c.columns:
            df_c["sumber_info"] = df_c["sumber_info"].str.lower().map(
                {
                    "teman": "Teman",
                    "linkedin": "LinkedIn",
                    "instagram": "Instagram",
                    "website": "Website",
                    "kampus": "Kampus",
                }
            )

        if "lama_pengalaman_thn" in df_c.columns:
            experience = (
                df_c["lama_pengalaman_thn"]
                .astype(str)
                .str.replace(" tahun", "", regex=False)
                .str.strip()
                .replace({"<1": "0", ">20": "21", "nan": np.nan})
            )
            df_c["lama_pengalaman_thn"] = pd.to_numeric(
                experience, errors="coerce"
            )
        if "jeda_pindah_kerja_thn" in df_c.columns:
            gap = df_c["jeda_pindah_kerja_thn"].replace(
                {"Belum pernah": "0", ">4": "5"}
            )
            df_c["jeda_pindah_kerja_thn"] = pd.to_numeric(gap, errors="coerce")

        if "kode_kota" in df_c.columns and hasattr(self, "top_cities_"):
            df_c["kode_kota"] = df_c["kode_kota"].where(
                df_c["kode_kota"].isin(self.top_cities_), "Kota_Lain"
            )

        return df_c

    def fit(self, X, y=None):
        cleaned = self._clean_frame(X)
        if "kode_kota" in cleaned.columns:
            self.top_cities_ = set(
                cleaned["kode_kota"].value_counts().nlargest(15).index
            )
        for column in self.clip_cols:
            if column in cleaned.columns:
                self.bounds_[column] = (
                    cleaned[column].quantile(0.01),
                    cleaned[column].quantile(0.99),
                )
        return self

    def transform(self, X):
        cleaned = self._clean_frame(X)
        for column, (lower, upper) in self.bounds_.items():
            if column in cleaned.columns:
                cleaned[column] = cleaned[column].clip(lower=lower, upper=upper)
        return cleaned


TOP_CITIES = [
    "K103", "K100", "K102", "K104", "K11", "K114", "K136", "K16",
    "K160", "K21", "K61", "K67", "K71", "K73", "K75", "Kota_Lain",
]

FORM_FIELDS = [
    ("select", "kode_kota", "Kode Kota", TOP_CITIES, "K103"),
    ("number", "indeks_pembangunan_kota", "Indeks Pembangunan Kota (0–1)", 0.0, 1.0, 0.91, 0.01),
    ("select", "jenis_kelamin", "Jenis Kelamin", ["Laki-laki", "Perempuan", "Lainnya"], "Laki-laki"),
    ("select", "pengalaman_relevan", "Pengalaman Relevan", ["Ada", "Tidak ada"], "Ada"),
    ("select", "status_kuliah", "Status Kuliah", ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"], "Tidak kuliah"),
    ("select", "pendidikan", "Pendidikan", ["SD", "SMP", "SMA", "S1", "S2", "S3"], "S1"),
    ("select", "jurusan", "Jurusan", ["STEM", "Bisnis", "Humaniora", "Seni", "Lainnya", "Tanpa jurusan"], "STEM"),
    ("select", "lama_pengalaman_thn", "Lama Pengalaman Kerja (tahun)", ["<1"] + [str(i) for i in range(1, 21)] + [">20"], "9"),
    ("select", "ukuran_perusahaan", "Ukuran Perusahaan", ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"], "50-99"),
    ("select", "tipe_perusahaan", "Tipe Perusahaan", ["Swasta (PT)", "Startup tahap awal", "Startup berpendanaan", "Sektor publik", "LSM", "Lainnya"], "Swasta (PT)"),
    ("select", "jeda_pindah_kerja_thn", "Jeda Pindah Kerja (tahun)", ["Belum pernah", "1", "2", "3", "4", ">4"], "1"),
    ("number", "jam_pelatihan", "Jam Pelatihan", 1.0, 500.0, 47.0, 1.0),
    ("select", "sumber_info", "Sumber Info Program", ["LinkedIn", "Instagram", "Teman", "Iklan", "Website kampus"], "LinkedIn"),
    ("number", "skor_tes_awal", "Skor Tes Awal (0–100)", 0.0, 100.0, 62.0, 0.5),
    ("integer", "jumlah_modul_selesai", "Jumlah Modul Selesai", 0, 50, 6, 1),
    ("number", "skor_kepuasan_kerja", "Skor Kepuasan Kerja", 30.0, 90.0, 69.0, 0.5),
    ("number", "persentase_kenaikan_gaji", "Kenaikan Gaji (%)", 0.0, 20.0, 11.4, 0.1),
    ("number", "jarak_rumah_ke_kantor_km", "Jarak Rumah ke Kantor (km)", 1.0, 100.0, 30.0, 1.0),
    ("select", "kegiatan_ekstrakurikuler", "Kegiatan Ekstrakurikuler", ["Relawan", "Olahraga", "Seni", "Tidak Ada"], "Relawan"),
    ("select", "akses_lamaran_linkedin", "Frekuensi Akses Lamaran LinkedIn", ["Tidak Pernah", "Kadang", "Sering"], "Tidak Pernah"),
    ("number", "estimasi_gaji_bulanan_juta", "Estimasi Gaji Bulanan (juta Rupiah)", 1.0, 100.0, 18.0, 0.5),
    ("select", "sertifikasi_it", "Sertifikasi IT", ["Tidak Ada", "Analytics Translator", "Applied Statistics Pr", "AutoML Practitioner", "BI Dashboard Master", "Big Data Architect Li", "Certified Data Wrangl", "Cloud ETL Associate", "Computer Vision Start", "Data Ethics Officer", "Data Governance Basic", "Data Science Bootcamp", "Deep Learning Practit", "Experiment Design Pro", "Feature Store Admin", "Graph Analytics Cert", "ML Ops Foundations", "NLP Engineer Basic", "Python Automation Cer", "SQL Performance Speci", "Streaming Data Engine", "Time Series Specialis"], "Tidak Ada"),
]


@st.cache_resource(show_spinner="Memuat model untuk prediksi...")
def load_artifact(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")

    import sklearn
    import sklearn.compose._column_transformer as column_transformer_module
    from sklearn.exceptions import InconsistentVersionWarning
    from sklearn.impute import SimpleImputer

    if not hasattr(column_transformer_module, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        column_transformer_module._RemainderColsList = _RemainderColsList

    main_module = sys.modules.get("__main__")
    if main_module is not None:
        main_module.BengkodDataCleaner = BengkodDataCleaner

    import joblib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Format artifact model tidak sesuai.")

    features = artifact["pipeline"].named_steps.get("features")
    if features is not None and hasattr(features, "transformers_"):
        for _, transformer, _ in features.transformers_:
            if hasattr(transformer, "named_steps"):
                for step in transformer.named_steps.values():
                    if isinstance(step, SimpleImputer) and not hasattr(step, "_fill_dtype"):
                        step._fill_dtype = getattr(
                            step, "_fit_dtype", np.dtype("object")
                        )
    return artifact


def classify_risk(probability: float) -> str:
    if probability >= 0.65:
        return "Tinggi"
    if probability >= 0.35:
        return "Sedang"
    return "Rendah"


def recommendations(data: dict, probability: float) -> list[str]:
    notes = []
    if data["akses_lamaran_linkedin"] == "Sering":
        notes.append("Pertimbangkan diskusi karier dan strategi retensi.")
    if data["skor_kepuasan_kerja"] < 55:
        notes.append("Evaluasi kepuasan kerja, beban kerja, dan dukungan mentor.")
    if data["persentase_kenaikan_gaji"] < 5:
        notes.append("Tinjau kompensasi atau jalur peningkatan pendapatan.")
    if data["estimasi_gaji_bulanan_juta"] < 12:
        notes.append("Pertimbangkan peluang peningkatan karier dan kompensasi.")
    if data["kode_kota"] == "K21" or data["indeks_pembangunan_kota"] < 0.65:
        notes.append("Periksa dukungan karier yang sesuai dengan kondisi lokasi peserta.")
    if data["jarak_rumah_ke_kantor_km"] > 40:
        notes.append("Pertimbangkan opsi kerja fleksibel untuk mengurangi beban perjalanan.")
    if not notes:
        if probability < 0.35:
            notes.append("Pertahankan program pengembangan dan dukungan yang berjalan.")
        else:
            notes.append("Lakukan pemantauan berkala dan bahas rencana karier peserta.")
    return notes


st.title("Prediksi Keinginan Pindah Kerja")
st.caption(
    "Prediksi risiko peserta pelatihan ingin pindah kerja berdasarkan 22 fitur "
    "yang digunakan oleh model Random Forest."
)

with st.form("form_prediksi"):
    columns = st.columns(2)
    input_data = {}
    for index, field in enumerate(FORM_FIELDS):
        kind, key, label, *settings = field
        column = columns[index % 2]
        with column:
            if kind == "select":
                options, default = settings
                input_data[key] = st.selectbox(
                    label, options, index=options.index(default), key=key
                )
            elif kind == "integer":
                minimum, maximum, default, step = settings
                input_data[key] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    key=key,
                )
            else:
                minimum, maximum, default, step = settings
                input_data[key] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    key=key,
                )
    submitted = st.form_submit_button(
        "Prediksi Keinginan Pindah Kerja", type="primary", use_container_width=True
    )

if submitted:
    try:
        artifact = load_artifact(str(MODEL_PATH))
        input_frame = pd.DataFrame([input_data], columns=ACTIVE_FEATURES)
        pipeline = artifact["pipeline"]
        predicted_class = int(pipeline.predict(input_frame)[0])
        probability_move = float(pipeline.predict_proba(input_frame)[0][1])
    except (
        AttributeError,
        EOFError,
        FileNotFoundError,
        ImportError,
        ModuleNotFoundError,
        OSError,
        pickle.UnpicklingError,
        TypeError,
        ValueError,
    ) as exc:
        st.error(f"Prediksi gagal dijalankan: {exc}")
    else:
        risk = classify_risk(probability_move)
        if predicted_class == 1:
            st.error("Hasil model: peserta diprediksi ingin pindah kerja.")
        else:
            st.success("Hasil model: peserta diprediksi tidak ingin pindah kerja.")

        left, right = st.columns(2)
        left.metric("Probabilitas ingin pindah", f"{probability_move:.1%}")
        right.metric("Kategori risiko", risk)
        st.progress(probability_move)

        with st.expander("Rekomendasi tindak lanjut", expanded=True):
            for note in recommendations(input_data, probability_move):
                st.write(f"- {note}")

with st.expander("Tentang model"):
    st.write(
        "Model Random Forest terbaik dari evaluasi tugas digunakan bersama pipeline "
        "preprocessing tersimpannya. SMOTE hanya digunakan pada tahap pelatihan."
    )
