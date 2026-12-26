"""Aplikasi Streamlit — Prediksi Keinginan Pindah Kerja Peserta Pelatihan.

Tahap 6 (Deployment) UAS Bengkel Koding Data Science - Universitas Dian Nuswantoro.
Penyusun: Ariq Arsalan (A11.2023.15277)

Seluruh kode aplikasi berada dalam satu file (app.py) agar mudah dijalankan:
    streamlit run app.py
"""

from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import sklearn.compose._column_transformer as _ct_mod
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Gaya Minimalis
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .result-card {
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            border: 1px solid #E2E8F0;
            background-color: #FFFFFF;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
        }
        .result-stay {
            border-left: 5px solid #16A34A;
            background-color: #F0FDF4;
        }
        .result-move {
            border-left: 5px solid #DC2626;
            background-color: #FEF2F2;
        }
        .result-mid {
            border-left: 5px solid #D97706;
            background-color: #FFFBEB;
        }
        .subtle-caption {
            color: #64748B;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. Definisi Transformer Kustom (Harus Sama dengan Notebook Pelatihan)
# ---------------------------------------------------------------------------
# Shim kompatibilitas unpickling khusus jika scikit-learn >= 1.7 membuka pickle 1.6.1
if not hasattr(_ct_mod, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct_mod._RemainderColsList = _RemainderColsList


class BengkodDataCleaner(BaseEstimator, TransformerMixin):
    """Transformer pembersih data dari notebook pelatihan UAS Bengkel Koding."""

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
            columns=[c for c in self.drop_cols if c in df_c.columns], errors="ignore"
        )

        # 1. Perbaikan indeks_pembangunan_kota skala 10x
        if "indeks_pembangunan_kota" in df_c.columns:
            df_c["indeks_pembangunan_kota"] = pd.to_numeric(
                df_c["indeks_pembangunan_kota"], errors="coerce"
            )
            mask_gt1 = df_c["indeks_pembangunan_kota"] > 1.0
            df_c.loc[mask_gt1, "indeks_pembangunan_kota"] = (
                df_c.loc[mask_gt1, "indeks_pembangunan_kota"] / 10.0
            )
            df_c.loc[
                (df_c["indeks_pembangunan_kota"] < 0)
                | (df_c["indeks_pembangunan_kota"] > 1),
                "indeks_pembangunan_kota",
            ] = np.nan

        # 2. Bersihkan nilai numerik di luar rentang logis
        if "jam_pelatihan" in df_c.columns:
            df_c["jam_pelatihan"] = pd.to_numeric(
                df_c["jam_pelatihan"], errors="coerce"
            )
            df_c.loc[df_c["jam_pelatihan"] <= 0, "jam_pelatihan"] = np.nan

        if "skor_tes_awal" in df_c.columns:
            df_c["skor_tes_awal"] = pd.to_numeric(
                df_c["skor_tes_awal"], errors="coerce"
            )
            df_c.loc[
                (df_c["skor_tes_awal"] < 0) | (df_c["skor_tes_awal"] > 100),
                "skor_tes_awal",
            ] = np.nan

        if "estimasi_gaji_bulanan_juta" in df_c.columns:
            df_c["estimasi_gaji_bulanan_juta"] = pd.to_numeric(
                df_c["estimasi_gaji_bulanan_juta"], errors="coerce"
            )
            df_c.loc[
                df_c["estimasi_gaji_bulanan_juta"] <= 0, "estimasi_gaji_bulanan_juta"
            ] = np.nan

        # 3. Normalisasi teks & placeholder
        placeholders = {"?", "-", "tidak diisi", "nan", "none", ""}
        for col in df_c.select_dtypes(include=["object", "string"]).columns:
            s = df_c[col].astype(str).str.strip()
            s = s.where(~s.str.lower().isin(placeholders), np.nan)
            df_c[col] = s

        if "jenis_kelamin" in df_c.columns:
            df_c["jenis_kelamin"] = df_c["jenis_kelamin"].str.title()

        if "pengalaman_relevan" in df_c.columns:
            df_c["pengalaman_relevan"] = df_c["pengalaman_relevan"].str.capitalize()

        if "status_kuliah" in df_c.columns:
            map_kuliah = {
                "tidak kuliah": "Tidak Kuliah",
                "full time": "Full Time",
                "part time": "Part Time",
            }
            df_c["status_kuliah"] = df_c["status_kuliah"].str.lower().map(map_kuliah)

        if "pendidikan" in df_c.columns:
            map_pend = {
                "sd": "SD",
                "smp": "SMP",
                "sma": "SMA",
                "s1": "S1",
                "s2": "S2",
                "s3": "S3",
            }
            df_c["pendidikan"] = df_c["pendidikan"].str.lower().map(map_pend)

        if "jurusan" in df_c.columns:
            map_jur = {
                "stem": "STEM",
                "bisnis": "Bisnis",
                "humaniora": "Humaniora",
                "seni": "Seni",
                "jurusan lain": "Jurusan Lain",
                "tidak ada jurusan": "Tidak Ada Jurusan",
            }
            df_c["jurusan"] = df_c["jurusan"].str.lower().map(map_jur)

        if "ukuran_perusahaan" in df_c.columns:
            df_c["ukuran_perusahaan"] = df_c["ukuran_perusahaan"].replace(
                {"Oct-49": "10-49"}
            )

        if "sumber_info" in df_c.columns:
            map_info = {
                "teman": "Teman",
                "linkedin": "LinkedIn",
                "instagram": "Instagram",
                "website": "Website",
                "kampus": "Kampus",
            }
            df_c["sumber_info"] = df_c["sumber_info"].str.lower().map(map_info)

        # 4. Konversi numerik dari kolom teks ordinal
        if "lama_pengalaman_thn" in df_c.columns:
            exp_s = (
                df_c["lama_pengalaman_thn"]
                .astype(str)
                .str.replace(" tahun", "", regex=False)
                .str.strip()
            )
            exp_s = exp_s.replace({"<1": "0", ">20": "21", "nan": np.nan})
            df_c["lama_pengalaman_thn"] = pd.to_numeric(exp_s, errors="coerce")

        if "jeda_pindah_kerja_thn" in df_c.columns:
            gap_s = df_c["jeda_pindah_kerja_thn"].replace(
                {"Belum pernah": "0", ">4": "5"}
            )
            df_c["jeda_pindah_kerja_thn"] = pd.to_numeric(gap_s, errors="coerce")

        # 5. Grouping kode_kota berdasarkan top 15 kota dari data latih
        if "kode_kota" in df_c.columns and hasattr(self, "top_cities_"):
            df_c["kode_kota"] = df_c["kode_kota"].where(
                df_c["kode_kota"].isin(self.top_cities_), "Kota_Lain"
            )

        return df_c

    def fit(self, X, y=None):
        df_tmp = self._clean_frame(X)
        if "kode_kota" in df_tmp.columns:
            self.top_cities_ = set(df_tmp["kode_kota"].value_counts().nlargest(15).index)
        for col in self.clip_cols:
            if col in df_tmp.columns:
                low = df_tmp[col].quantile(0.01)
                high = df_tmp[col].quantile(0.99)
                self.bounds_[col] = (low, high)
        return self

    def transform(self, X):
        df_out = self._clean_frame(X)
        for col, (low, high) in self.bounds_.items():
            if col in df_out.columns:
                df_out[col] = df_out[col].clip(lower=low, upper=high)
        return df_out


# ---------------------------------------------------------------------------
# 3. Konstanta & Data Acuan dari Notebook + Artifact
# ---------------------------------------------------------------------------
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

DROPPED_COLS = [
    ("id_peserta", "ID unik setiap peserta (tidak memiliki pola prediktif)."),
    ("tanggal_daftar", "Tanggal administratif pendaftaran pelatihan."),
    ("kode_departemen_asal", "Kardinalitas sangat tinggi (14.944 nilai unik)."),
    (
        "sudah_ajukan_resign",
        "Berisiko data leakage berat (71,02% berstatus 'Sudah' ingin pindah vs 4,74% pada 'Belum').",
    ),
]

TOP_CITIES = [
    "K103", "K100", "K102", "K104", "K11", "K114", "K136", "K16",
    "K160", "K21", "K61", "K67", "K71", "K73", "K75", "Kota_Lain",
]

JENIS_KELAMIN_OPTS = ["Laki-laki", "Perempuan", "Lainnya"]
PENGALAMAN_RELEVAN_OPTS = ["Ada", "Tidak ada"]
STATUS_KULIAH_OPTS = ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"]
PENDIDIKAN_OPTS = ["SD", "SMP", "SMA", "S1", "S2", "S3"]
JURUSAN_OPTS = ["STEM", "Bisnis", "Humaniora", "Seni", "Lainnya", "Tanpa jurusan"]
LAMA_PENGALAMAN_OPTS = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
UKURAN_PERUSAHAAN_OPTS = [
    "<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+",
]
TIPE_PERUSAHAAN_OPTS = [
    "Swasta (PT)", "Startup tahap awal", "Startup berpendanaan",
    "Sektor publik", "LSM", "Lainnya",
]
JEDA_PINDAH_OPTS = ["Belum pernah", "1", "2", "3", "4", ">4"]
SUMBER_INFO_OPTS = ["LinkedIn", "Instagram", "Teman", "Iklan", "Website kampus"]
EKSTRAKURIKULER_OPTS = ["Relawan", "Olahraga", "Seni", "Tidak Ada"]
LINKEDIN_OPTS = ["Tidak Pernah", "Kadang", "Sering"]
SERTIFIKASI_OPTS = [
    "Tidak Ada", "Analytics Translator", "Applied Statistics Pr",
    "AutoML Practitioner", "BI Dashboard Master", "Big Data Architect Li",
    "Certified Data Wrangl", "Cloud ETL Associate", "Computer Vision Start",
    "Data Ethics Officer", "Data Governance Basic", "Data Science Bootcamp",
    "Deep Learning Practit", "Experiment Design Pro", "Feature Store Admin",
    "Graph Analytics Cert", "ML Ops Foundations", "NLP Engineer Basic",
    "Python Automation Cer", "SQL Performance Speci", "Streaming Data Engine",
    "Time Series Specialis",
]

PRESET_PROFILES = {
    "Default (Nilai Tengah)": {
        "kode_kota": "K103",
        "indeks_pembangunan_kota": 0.91,
        "jenis_kelamin": "Laki-laki",
        "pengalaman_relevan": "Ada",
        "status_kuliah": "Tidak kuliah",
        "pendidikan": "S1",
        "jurusan": "STEM",
        "lama_pengalaman_thn": "9",
        "ukuran_perusahaan": "50-99",
        "tipe_perusahaan": "Swasta (PT)",
        "jeda_pindah_kerja_thn": "1",
        "jam_pelatihan": 47.0,
        "sumber_info": "LinkedIn",
        "skor_tes_awal": 62.0,
        "jumlah_modul_selesai": 6,
        "skor_kepuasan_kerja": 69.0,
        "persentase_kenaikan_gaji": 11.4,
        "jarak_rumah_ke_kantor_km": 30.0,
        "kegiatan_ekstrakurikuler": "Relawan",
        "akses_lamaran_linkedin": "Tidak Pernah",
        "estimasi_gaji_bulanan_juta": 18.0,
        "sertifikasi_it": "Tidak Ada",
    },
    "Contoh Risiko Rendah (Bertahan)": {
        "kode_kota": "K103",
        "indeks_pembangunan_kota": 0.92,
        "jenis_kelamin": "Laki-laki",
        "pengalaman_relevan": "Ada",
        "status_kuliah": "Tidak kuliah",
        "pendidikan": "S1",
        "jurusan": "STEM",
        "lama_pengalaman_thn": "10",
        "ukuran_perusahaan": "1000-4999",
        "tipe_perusahaan": "Swasta (PT)",
        "jeda_pindah_kerja_thn": "2",
        "jam_pelatihan": 80.0,
        "sumber_info": "LinkedIn",
        "skor_tes_awal": 75.0,
        "jumlah_modul_selesai": 12,
        "skor_kepuasan_kerja": 85.0,
        "persentase_kenaikan_gaji": 15.0,
        "jarak_rumah_ke_kantor_km": 10.0,
        "kegiatan_ekstrakurikuler": "Olahraga",
        "akses_lamaran_linkedin": "Tidak Pernah",
        "estimasi_gaji_bulanan_juta": 28.0,
        "sertifikasi_it": "Data Science Bootcamp",
    },
    "Contoh Risiko Tinggi (Ingin Pindah)": {
        "kode_kota": "K21",
        "indeks_pembangunan_kota": 0.55,
        "jenis_kelamin": "Laki-laki",
        "pengalaman_relevan": "Tidak ada",
        "status_kuliah": "Tidak kuliah",
        "pendidikan": "S1",
        "jurusan": "STEM",
        "lama_pengalaman_thn": "2",
        "ukuran_perusahaan": "<10",
        "tipe_perusahaan": "Startup tahap awal",
        "jeda_pindah_kerja_thn": "Belum pernah",
        "jam_pelatihan": 20.0,
        "sumber_info": "LinkedIn",
        "skor_tes_awal": 55.0,
        "jumlah_modul_selesai": 3,
        "skor_kepuasan_kerja": 35.0,
        "persentase_kenaikan_gaji": 1.0,
        "jarak_rumah_ke_kantor_km": 45.0,
        "kegiatan_ekstrakurikuler": "Tidak Ada",
        "akses_lamaran_linkedin": "Sering",
        "estimasi_gaji_bulanan_juta": 7.0,
        "sertifikasi_it": "Tidak Ada",
    },
}

MODEL_COMPARISON_DF = pd.DataFrame(
    [
        ("1. Direct Modeling", "Logistic Regression (Konvensional)", 0.8580, 0.7564, 0.6393, 0.6929),
        ("1. Direct Modeling", "Random Forest (Ensemble Bagging)", 0.9412, 0.9013, 0.8595, 0.8799),
        ("1. Direct Modeling", "Voting Classifier (Ensemble Voting)", 0.8906, 0.8624, 0.6704, 0.7544),
        ("2. Preprocessing + SMOTE", "Logistic Regression (Konvensional)", 0.7876, 0.5551, 0.7678, 0.6443),
        ("2. Preprocessing + SMOTE", "Random Forest (Ensemble Bagging)", 0.8986, 0.8283, 0.7510, 0.7878),
        ("2. Preprocessing + SMOTE", "Voting Classifier (Ensemble Voting)", 0.8638, 0.6951, 0.8132, 0.7495),
        ("3. Hyperparameter Tuning + SMOTE", "Logistic Regression (Konvensional)", 0.7874, 0.5547, 0.7686, 0.6444),
        ("3. Hyperparameter Tuning + SMOTE", "Random Forest (Ensemble Bagging)", 0.8890, 0.7978, 0.7462, 0.7711),
        ("3. Hyperparameter Tuning + SMOTE", "Voting Classifier (Ensemble Voting)", 0.8476, 0.6742, 0.7582, 0.7137),
    ],
    columns=["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-Score"],
)

MISSING_VALUES_DF = pd.DataFrame(
    [
        ("tipe_perusahaan", 8061, 32.24),
        ("ukuran_perusahaan", 7719, 30.88),
        ("jenis_kelamin", 5944, 23.78),
        ("jurusan", 3743, 14.97),
        ("persentase_kenaikan_gaji", 1391, 5.56),
        ("skor_kepuasan_kerja", 1338, 5.35),
        ("jarak_rumah_ke_kantor_km", 1238, 4.95),
        ("skor_tes_awal", 749, 3.00),
        ("pendidikan", 683, 2.73),
        ("jeda_pindah_kerja_thn", 551, 2.20),
        ("indeks_pembangunan_kota", 521, 2.08),
        ("status_kuliah", 511, 2.04),
        ("jam_pelatihan", 468, 1.87),
        ("sumber_info", 98, 0.39),
        ("lama_pengalaman_thn", 84, 0.34),
        ("estimasi_gaji_bulanan_juta", 84, 0.34),
    ],
    columns=["Kolom", "Jumlah Kosong", "Persentase (%)"],
)

FEATURE_DOCS_DF = pd.DataFrame(
    [
        ("kode_kota", "Nominal", "Top 15 kota + Kota_Lain, OHE", "Kota domisili peserta."),
        ("indeks_pembangunan_kota", "Numerik", "Perbaikan skala 10x, median, scaling", "Indeks pembangunan kota (0–1)."),
        ("jenis_kelamin", "Nominal", "Normalisasi huruf, modus, OHE", "Jenis kelamin peserta."),
        ("pengalaman_relevan", "Nominal", "Normalisasi huruf, modus, OHE", "Memiliki pengalaman relevan (Ada/Tidak ada)."),
        ("status_kuliah", "Nominal", "Mapping kategori, modus, OHE", "Status perkuliahan peserta."),
        ("pendidikan", "Ordinal", "SD–S3 → 0–5, modus, scaling", "Jenjang pendidikan terakhir."),
        ("jurusan", "Nominal", "Normalisasi, modus, OHE", "Bidang jurusan pendidikan."),
        ("lama_pengalaman_thn", "Numerik", "Ekstrak angka (<1→0, >20→21), median, scaling", "Total lama pengalaman kerja (tahun)."),
        ("ukuran_perusahaan", "Ordinal", "Fix 'Oct-49'→'10-49', scaling", "Jumlah karyawan perusahaan saat ini."),
        ("tipe_perusahaan", "Nominal", "Modus, OHE", "Jenis perusahaan tempat bekerja."),
        ("jeda_pindah_kerja_thn", "Numerik", "Belum pernah→0, >4→5, median, scaling", "Selisih tahun antar pekerjaan."),
        ("jam_pelatihan", "Numerik", "Clip 3–316, median, scaling", "Jumlah jam pelatihan yang diselesaikan."),
        ("sumber_info", "Nominal", "Normalisasi, modus, OHE", "Sumber peserta mengetahui program."),
        ("skor_tes_awal", "Numerik", "Rentang 0–100, clip 28,75–94,5, scaling", "Skor tes awal peserta."),
        ("jumlah_modul_selesai", "Numerik", "Clip 0–38, median, scaling", "Jumlah modul pelatihan yang diselesaikan."),
        ("skor_kepuasan_kerja", "Numerik", "Clip 30,6–89,6, median, scaling", "Skor kepuasan kerja peserta."),
        ("persentase_kenaikan_gaji", "Numerik", "Clip 0,1–19,84, median, scaling", "Persentase kenaikan gaji terakhir."),
        ("jarak_rumah_ke_kantor_km", "Numerik", "Clip 1–60, median, scaling", "Jarak rumah ke tempat kerja (km)."),
        ("kegiatan_ekstrakurikuler", "Nominal", "Modus, OHE", "Kegiatan ekstrakurikuler peserta."),
        ("akses_lamaran_linkedin", "Ordinal", "Encoder ordinal, scaling", "Frekuensi mengakses lamaran di LinkedIn."),
        ("estimasi_gaji_bulanan_juta", "Numerik", "Clip 3,80–39,72, median, scaling", "Estimasi gaji bulanan (juta Rupiah)."),
        ("sertifikasi_it", "Nominal", "Modus, OHE (22 kategori)", "Sertifikasi IT yang dimiliki peserta."),
    ],
    columns=["Nama Fitur", "Tipe", "Tahap Preprocessing", "Keterangan"],
)

# ---------------------------------------------------------------------------
# 4. Pemuatan Model & Fungsi Prediksi
# ---------------------------------------------------------------------------
def _patch_imputer_compat(pipeline):
    """Kompatibilitas ringan jika pipeline sklearn 1.6.1 dimuat di sklearn >= 1.7."""
    ct = pipeline.named_steps.get("features") if hasattr(pipeline, "named_steps") else None
    if ct is not None and hasattr(ct, "transformers_"):
        for _, trans, _ in ct.transformers_:
            if hasattr(trans, "named_steps"):
                for step in trans.named_steps.values():
                    if isinstance(step, SimpleImputer) and not hasattr(step, "_fill_dtype"):
                        step._fill_dtype = getattr(step, "_fit_dtype", np.dtype("object"))


@st.cache_resource(show_spinner="Memuat model...")
def load_artifact(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan di: {path}")

    # Daftarkan BengkodDataCleaner pada __main__ agar joblib.load dapat menemukannya
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "BengkodDataCleaner"):
        setattr(main_mod, "BengkodDataCleaner", BengkodDataCleaner)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = joblib.load(path)

    required_keys = {"pipeline", "model_name", "metrics", "top_features"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact.keys()):
        raise ValueError("Format artifact .joblib tidak sesuai struktur yang diharapkan.")

    _patch_imputer_compat(artifact["pipeline"])
    return artifact


def classify_risk(proba_move: float) -> str:
    if proba_move >= 0.65:
        return "Tinggi"
    if proba_move >= 0.35:
        return "Sedang"
    return "Rendah"


def generate_recommendations(data: dict, proba_move: float) -> list[str]:
    notes = []
    if data["akses_lamaran_linkedin"] == "Sering":
        notes.append("Peserta aktif mencari lowongan di LinkedIn; prioritaskan sesi diskusi karier dan retensi.")
    if data["skor_kepuasan_kerja"] < 55:
        notes.append("Skor kepuasan kerja tergolong rendah; evaluasi beban kerja, lingkungan, atau mentor peserta.")
    if data["persentase_kenaikan_gaji"] < 5:
        notes.append("Kenaikan gaji relatif kecil; tinjau ulang penawaran kompensasi pascapelatihan.")
    if data["estimasi_gaji_bulanan_juta"] < 12:
        notes.append("Estimasi gaji saat ini di bawah nilai tengah dataset (Rp18 juta/bulan).")
    if data["kode_kota"] == "K21" or data["indeks_pembangunan_kota"] < 0.65:
        notes.append("Peserta berada di kota dengan indeks pembangunan rendah atau K21 yang berkorelasi tinggi dengan keinginan pindah.")
    if data["jarak_rumah_ke_kantor_km"] > 40:
        notes.append("Jarak tempuh rumah ke kantor cukup jauh; pertimbangkan skema kerja fleksibel/hybrid.")
    if not notes:
        if proba_move < 0.35:
            notes.append("Profil peserta menunjukkan kecenderungan bertahan yang baik. Pertahankan program pengembangan saat ini.")
        else:
            notes.append("Lakukan pemantauan berkala dan tawarkan jalur peningkatan karier yang jelas setelah pelatihan.")
    return notes


# ---------------------------------------------------------------------------
# 5. Sidebar Minimalis
# ---------------------------------------------------------------------------
model_error = None
artifact = None
try:
    artifact = load_artifact(str(MODEL_PATH))
except Exception as exc:
    model_error = str(exc)

with st.sidebar:
    st.markdown("### Informasi Proyek")
    st.markdown(
        "**UAS Bengkel Koding Data Science**\n\n"
        "Universitas Dian Nuswantoro\n\n"
        "- Penyusun: **Ariq Arsalan**\n"
        "- NIM: **A11.2023.15277**"
    )
    st.divider()

    if artifact is not None:
        metrics = artifact["metrics"]
        st.success("Model berhasil dimuat")
        st.caption(f"**Model:** {artifact['model_name']}")
        st.caption(f"**Skenario:** {metrics['Skenario']}")
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("F1-Score", f"{metrics['F1-Score']:.4f}")
        col_s2.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
    else:
        st.error("Gagal memuat model")
        st.caption(model_error)

    st.divider()
    st.caption(f"scikit-learn lokal: `{sklearn.__version__}`")
    st.caption("Versi pelatihan model: `1.6.1`")

# ---------------------------------------------------------------------------
# 6. Header Utama & Navigasi Tab
# ---------------------------------------------------------------------------
st.title("Prediksi Keinginan Pindah Kerja")
st.markdown(
    '<p class="subtle-caption">Aplikasi deployment model machine learning untuk memprediksi apakah peserta pelatihan berpotensi ingin pindah kerja (<b>1 = Ya</b>, <b>0 = Tidak</b>).</p>',
    unsafe_allow_html=True,
)

if artifact is None:
    st.error(f"Aplikasi tidak dapat menjalankan prediksi karena model gagal dimuat: {model_error}")
    st.stop()

pipeline = artifact["pipeline"]
metrics = artifact["metrics"]
top_features_df = pd.DataFrame(artifact["top_features"])

tab_pred, tab_model, tab_eda, tab_about = st.tabs(
    ["Prediksi", "Analisis Model", "Fitur & EDA", "Tentang Pipeline"]
)

# ---------------------------------------------------------------------------
# TAB 1: PREDIKSI (INPUT MANUAL + PRESET + BATCH CSV)
# ---------------------------------------------------------------------------
with tab_pred:
    st.subheader("Form Input Data Peserta")
    preset_name = st.selectbox(
        "Isi cepat menggunakan contoh profil:",
        options=list(PRESET_PROFILES.keys()),
        index=0,
    )
    preset = PRESET_PROFILES[preset_name]

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Demografi & Lokasi**")
            kode_kota = st.selectbox(
                "Kode Kota", TOP_CITIES, index=TOP_CITIES.index(preset["kode_kota"])
            )
            indeks_pembangunan_kota = st.number_input(
                "Indeks Pembangunan Kota (0–1)",
                min_value=0.0,
                max_value=1.0,
                value=float(preset["indeks_pembangunan_kota"]),
                step=0.01,
                format="%.3f",
            )
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                JENIS_KELAMIN_OPTS,
                index=JENIS_KELAMIN_OPTS.index(preset["jenis_kelamin"]),
            )
            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (km)",
                min_value=1.0,
                max_value=100.0,
                value=float(preset["jarak_rumah_ke_kantor_km"]),
                step=1.0,
            )

            st.markdown("**Pendidikan & Pengalaman**")
            pendidikan = st.selectbox(
                "Pendidikan",
                PENDIDIKAN_OPTS,
                index=PENDIDIKAN_OPTS.index(preset["pendidikan"]),
            )
            jurusan = st.selectbox(
                "Jurusan",
                JURUSAN_OPTS,
                index=JURUSAN_OPTS.index(preset["jurusan"]),
            )
            status_kuliah = st.selectbox(
                "Status Kuliah",
                STATUS_KULIAH_OPTS,
                index=STATUS_KULIAH_OPTS.index(preset["status_kuliah"]),
            )
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                PENGALAMAN_RELEVAN_OPTS,
                index=PENGALAMAN_RELEVAN_OPTS.index(preset["pengalaman_relevan"]),
            )
            lama_pengalaman_thn = st.selectbox(
                "Lama Pengalaman Kerja (tahun)",
                LAMA_PENGALAMAN_OPTS,
                index=LAMA_PENGALAMAN_OPTS.index(preset["lama_pengalaman_thn"]),
            )
            jeda_pindah_kerja_thn = st.selectbox(
                "Jeda Pindah Kerja (tahun)",
                JEDA_PINDAH_OPTS,
                index=JEDA_PINDAH_OPTS.index(preset["jeda_pindah_kerja_thn"]),
            )
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                SERTIFIKASI_OPTS,
                index=SERTIFIKASI_OPTS.index(preset["sertifikasi_it"]),
            )

        with c2:
            st.markdown("**Kondisi Pekerjaan & Kompensasi**")
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                TIPE_PERUSAHAAN_OPTS,
                index=TIPE_PERUSAHAAN_OPTS.index(preset["tipe_perusahaan"]),
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (karyawan)",
                UKURAN_PERUSAHAAN_OPTS,
                index=UKURAN_PERUSAHAAN_OPTS.index(preset["ukuran_perusahaan"]),
            )
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja",
                min_value=30.0,
                max_value=90.0,
                value=float(preset["skor_kepuasan_kerja"]),
                step=0.5,
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=20.0,
                value=float(preset["persentase_kenaikan_gaji"]),
                step=0.1,
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (juta Rupiah)",
                min_value=1.0,
                max_value=100.0,
                value=float(preset["estimasi_gaji_bulanan_juta"]),
                step=0.5,
            )

            st.markdown("**Pelatihan & Aktivitas Pencarian Kerja**")
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn",
                LINKEDIN_OPTS,
                index=LINKEDIN_OPTS.index(preset["akses_lamaran_linkedin"]),
            )
            jam_pelatihan = st.number_input(
                "Jam Pelatihan",
                min_value=1.0,
                max_value=500.0,
                value=float(preset["jam_pelatihan"]),
                step=1.0,
            )
            skor_tes_awal = st.number_input(
                "Skor Tes Awal (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(preset["skor_tes_awal"]),
                step=0.5,
            )
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0,
                max_value=50,
                value=int(preset["jumlah_modul_selesai"]),
                step=1,
            )
            sumber_info = st.selectbox(
                "Sumber Info Program",
                SUMBER_INFO_OPTS,
                index=SUMBER_INFO_OPTS.index(preset["sumber_info"]),
            )
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                EKSTRAKURIKULER_OPTS,
                index=EKSTRAKURIKULER_OPTS.index(preset["kegiatan_ekstrakurikuler"]),
            )

        submitted = st.form_submit_button("Prediksi Keinginan Pindah Kerja", type="primary")

    if submitted:
        input_data = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": indeks_pembangunan_kota,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": lama_pengalaman_thn,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "jam_pelatihan": jam_pelatihan,
            "sumber_info": sumber_info,
            "skor_tes_awal": skor_tes_awal,
            "jumlah_modul_selesai": jumlah_modul_selesai,
            "skor_kepuasan_kerja": skor_kepuasan_kerja,
            "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
            "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
            "sertifikasi_it": sertifikasi_it,
        }
        input_df = pd.DataFrame([input_data], columns=ACTIVE_FEATURES)
        pred_class = int(pipeline.predict(input_df)[0])
        proba = pipeline.predict_proba(input_df)[0]
        proba_stay = float(proba[0])
        proba_move = float(proba[1])
        risk_label = classify_risk(proba_move)

        if pred_class == 1:
            card_cls = "result-move"
            headline = "Diprediksi: Ingin Pindah Kerja (1)"
        elif risk_label == "Sedang":
            card_cls = "result-mid"
            headline = "Diprediksi: Tidak Ingin Pindah Kerja (0) — Perlu Pemantauan"
        else:
            card_cls = "result-stay"
            headline = "Diprediksi: Tidak Ingin Pindah Kerja (0)"

        st.markdown(
            f"""
            <div class="result-card {card_cls}">
                <h3 style="margin:0 0 0.35rem 0;">{headline}</h3>
                <p style="margin:0; color:#334155;">
                    Probabilitas ingin pindah kerja: <b>{proba_move * 100:.2f}%</b> &nbsp;|&nbsp;
                    Kategori risiko: <b>{risk_label}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Tidak Pindah (0)", f"{proba_stay * 100:.2f}%")
        m2.metric("Ingin Pindah (1)", f"{proba_move * 100:.2f}%")
        m3.metric("Kategori Risiko", risk_label)

        st.caption("Visualisasi Probabilitas Ingin Pindah Kerja")
        st.progress(min(max(proba_move, 0.0), 1.0))

        st.markdown("**Catatan & Rekomendasi**")
        for item in generate_recommendations(input_data, proba_move):
            st.write(f"- {item}")

        with st.expander("Lihat Data Input yang Dikirim ke Pipeline"):
            st.dataframe(input_df.T.rename(columns={0: "Nilai Input"}), use_container_width=True)

    st.divider()
    with st.expander("Prediksi Batch (Unggah File CSV)"):
        st.caption(
            "Unggah file CSV yang memuat 22 kolom fitur aktif (kolom tambahan seperti "
            "`id_peserta`, `tanggal_daftar`, `sudah_ajukan_resign`, atau `kode_departemen_asal` "
            "akan otomatis diabaikan)."
        )
        template_df = pd.DataFrame([PRESET_PROFILES["Default (Nilai Tengah)"]])
        st.download_button(
            label="Unduh Template CSV",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_prediksi_pindah_kerja.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing_cols = [c for c in ACTIVE_FEATURES if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Kolom wajib berikut tidak ditemukan di CSV: {', '.join(missing_cols)}")
                else:
                    preds = pipeline.predict(batch_df[ACTIVE_FEATURES])
                    probas = pipeline.predict_proba(batch_df[ACTIVE_FEATURES])[:, 1]
                    result_df = batch_df.copy()
                    result_df["prediksi_ingin_pindah"] = preds
                    result_df["label_prediksi"] = np.where(preds == 1, "Ingin Pindah", "Tidak Pindah")
                    result_df["probabilitas_pindah_%"] = np.round(probas * 100, 2)
                    result_df["kategori_risiko"] = [classify_risk(float(p)) for p in probas]

                    b1, b2, b3 = st.columns(3)
                    b1.metric("Total Data", f"{len(result_df):,}")
                    b2.metric("Diprediksi Ingin Pindah", f"{int((preds == 1).sum()):,}")
                    b3.metric("Rata-rata Probabilitas", f"{float(probas.mean()) * 100:.2f}%")

                    st.dataframe(result_df, use_container_width=True)
                    st.download_button(
                        label="Unduh Hasil Prediksi CSV",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_pindah_kerja.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses file CSV: {exc}")

# ---------------------------------------------------------------------------
# TAB 2: ANALISIS MODEL (EVALUASI, PERBANDINGAN 9 MODEL, FEATURE IMPORTANCE)
# ---------------------------------------------------------------------------
with tab_model:
    st.subheader("Performa Model Terbaik (Artifact Deployment)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
    k2.metric("Precision", f"{metrics['Precision']:.4f}")
    k3.metric("Recall", f"{metrics['Recall']:.4f}")
    k4.metric("F1-Score", f"{metrics['F1-Score']:.4f}")

    st.divider()
    st.subheader("Top 15 Faktor Paling Berpengaruh (Feature Importance)")
    fi_sorted = top_features_df.sort_values("Importance", ascending=False)
    st.bar_chart(
        fi_sorted,
        x="Fitur",
        y="Importance",
        color="#1E3A8A",
        height=450,
    )
    st.caption("Tingkat Kepentingan Fitur (Gini Importance)")

    st.divider()
    st.subheader("Perbandingan Performa 9 Model (Notebook)")
    selected_metric = st.selectbox(
        "Pilih metrik untuk grafik perbandingan:",
        options=["F1-Score", "Accuracy", "Precision", "Recall"],
        index=0,
    )
    st.bar_chart(
        MODEL_COMPARISON_DF,
        x="Model",
        y=selected_metric,
        color="Skenario",
        stack=False,
        height=450,
    )

    st.dataframe(MODEL_COMPARISON_DF, use_container_width=True, hide_index=True)
    st.info(
        "Skenario `1. Direct Modeling` menghasilkan skor lebih tinggi karena masih menyertakan "
        "kolom `sudah_ajukan_resign` (data leakage). Model yang di-deploy adalah "
        "**Random Forest (Ensemble Bagging)** dari skenario **3. Hyperparameter Tuning + SMOTE** "
        "sesuai ketentuan Tahap 6 pada soal UAS."
    )

# ---------------------------------------------------------------------------
# TAB 3: PENJELASAN FITUR & RINGKASAN EDA
# ---------------------------------------------------------------------------
with tab_eda:
    st.subheader("Ringkasan Dataset & Kualitas Data")
    e1, e2, e3 = st.columns(3)
    e1.metric("Jumlah Baris", "25.000")
    e2.metric("Jumlah Kolom Awal", "27")
    e3.metric("Fitur Aktif Model", "22")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**Distribusi Kelas Target (`ingin_pindah_kerja`)**")
        target_distribution = pd.DataFrame(
            {
                "Kelas": ["0 (Tidak Pindah)", "1 (Ingin Pindah)"],
                "Jumlah Peserta": [18737, 6263],
            }
        )
        st.bar_chart(
            target_distribution,
            x="Kelas",
            y="Jumlah Peserta",
            color="Kelas",
            height=300,
        )
        st.caption("Kelas 0: 18.737 (74,95%) | Kelas 1: 6.263 (25,05%)")

    with col_g2:
        st.markdown("**Persentase Missing Value (16 Kolom)**")
        mv_sorted = MISSING_VALUES_DF.sort_values("Persentase (%)", ascending=True)
        st.bar_chart(
            mv_sorted,
            x="Kolom",
            y="Persentase (%)",
            color="#475569",
            height=400,
        )
        st.caption("Persentase data kosong (%)")

    st.markdown("**Temuan Utama Audit Kualitas Data**")
    audit_df = pd.DataFrame(
        [
            ("Duplikasi baris (tanpa id_peserta)", "5.842 baris"),
            ("Bug Excel 'Oct-49' pada ukuran_perusahaan", "1.935 baris (diubah ke '10-49')"),
            ("indeks_pembangunan_kota > 1", "83 baris (dinormalisasi dibagi 10)"),
            ("jam_pelatihan < 0 / > 500", "38 / 76 baris"),
            ("skor_tes_awal > 100", "66 baris"),
            ("estimasi_gaji_bulanan_juta <= 0", "1 baris"),
            ("Risiko data leakage sudah_ajukan_resign", "Sudah: 71,02% pindah | Belum: 4,74% pindah"),
        ],
        columns=["Temuan", "Rincian"],
    )
    st.dataframe(audit_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Penjelasan 22 Fitur Aktif")
    st.dataframe(FEATURE_DOCS_DF, use_container_width=True, hide_index=True)

    st.markdown("**4 Kolom yang Dihapus Sebelum Pemodelan**")
    drop_df = pd.DataFrame(DROPPED_COLS, columns=["Kolom", "Alasan"])
    st.dataframe(drop_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: TENTANG PIPELINE & CATATAN TEKNIS
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("Arsitektur Pipeline Model")
    st.markdown(
        """
        Model tersimpan di dalam file `best_model_pipeline.joblib` menggunakan
        `imblearn.pipeline.Pipeline` sehingga seluruh tahap pembersihan dan transformasi
        dijalankan otomatis saat prediksi:

        1. **`cleaner` (`BengkodDataCleaner`)** — menghapus 4 kolom tidak relevan/leakage,
           memperbaiki nilai anomali, membersihkan placeholder teks, mengonversi fitur teks
           ordinal ke numerik, mengelompokkan Top 15 kota, dan melakukan *clipping* outlier
           persentil 1%–99%.
        2. **`features` (`ColumnTransformer`)** — menghasilkan **74 fitur numerik ter-encode**:
           - 10 fitur numerik → `SimpleImputer(median)` + `StandardScaler`
           - 3 fitur ordinal → `SimpleImputer(most_frequent)` + `OrdinalEncoder` + `StandardScaler`
           - 9 fitur nominal → `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')`
        3. **`smote` (`SMOTE`)** — menyeimbangkan kelas minoritas hanya saat pelatihan (`fit`),
           otomatis dilewati saat prediksi (`predict`).
        4. **`model` (`RandomForestClassifier`)** — hyperparameter optimal hasil `RandomizedSearchCV`:
           `n_estimators=250`, `max_depth=25`, `max_features=0.5`, `min_samples_split=5`,
           `min_samples_leaf=1`, `class_weight='balanced'`.
        """
    )

    st.divider()
    st.subheader("Catatan Teknis Penting")
    st.markdown(
        """
        - **Reproduksibilitas versi:** Artifact `best_model_pipeline.joblib` dilatih menggunakan
          `scikit-learn==1.6.1`. File `requirements.txt` mengunci versi tersebut untuk deployment
          di **Streamlit Cloud** (Python 3.11/3.12). Pada mesin lokal dengan `scikit-learn >= 1.7`,
          `app.py` menyertakan shim kompatibilitas ringan agar model tetap dapat berjalan.
        - **Kesesuaian kategori model tersimpan:** Pada pipeline asli di `best_model_pipeline.joblib`,
          beberapa kategori pada `BengkodDataCleaner` tidak persis sama dengan nilai mentah dataset
          (misalnya `akses_lamaran_linkedin` memakai `['Tidak Pernah', 'Jarang', 'Sedang', 'Sering']`
          sehingga `'Kadang'` dipetakan ke `-1`; `status_kuliah` hanya menyimpan `'Tidak Kuliah'`;
          `jurusan` hanya menyimpan 4 kategori; dan `sumber_info` hanya menyimpan 3 kategori).
          Aplikasi ini mempertahankan model asli apa adanya agar hasil prediksi konsisten 100%
          dengan hasil evaluasi di notebook.
        """
    )
