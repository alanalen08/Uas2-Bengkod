"""Streamlit app for predicting training participants' job-change intent."""

import streamlit as st

from inference import load_model, predict_proba


st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="centered",
)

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


@st.cache_resource(show_spinner="Menyiapkan model prediksi...")
def get_model():
    return load_model()


def generate_recommendations(data, risk):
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
        if risk == "Rendah":
            notes.append("Pertahankan program pengembangan dan dukungan yang berjalan.")
        else:
            notes.append("Lakukan pemantauan berkala dan bahas rencana karier peserta.")
    return notes


st.title("Prediksi Keinginan Pindah Kerja")
st.caption(
    "Perkirakan risiko peserta pelatihan ingin pindah kerja berdasarkan 22 fitur "
    "yang digunakan model Random Forest."
)

with st.form("form_prediksi"):
    columns = st.columns(2)
    input_data = {}
    for index, field in enumerate(FORM_FIELDS):
        kind, key, label, *settings = field
        with columns[index % 2]:
            if kind == "select":
                options, default = settings
                input_data[key] = st.selectbox(
                    label, options, index=options.index(default), key=key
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
        "Prediksi Keinginan Pindah Kerja",
        type="primary",
        use_container_width=True,
    )

if submitted:
    try:
        model = get_model()
        probabilities = predict_proba(input_data, model)
        predicted_class = int(probabilities[1] > probabilities[0])
    except (EOFError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        st.error(f"Prediksi gagal dijalankan: {exc}")
    else:
        move_probability = probabilities[1]
        if move_probability >= 0.65:
            risk = "Tinggi"
        elif move_probability >= 0.35:
            risk = "Sedang"
        else:
            risk = "Rendah"

        if predicted_class == 1:
            st.error("Hasil model: peserta diprediksi ingin pindah kerja.")
        else:
            st.success("Hasil model: peserta diprediksi tidak ingin pindah kerja.")

        result, category = st.columns(2)
        result.metric("Probabilitas ingin pindah", f"{move_probability:.1%}")
        category.metric("Kategori risiko", risk)
        st.progress(move_probability)

        with st.expander("Rekomendasi tindak lanjut", expanded=True):
            for note in generate_recommendations(input_data, risk):
                st.write(f"- {note}")

with st.expander("Tentang model"):
    st.write(
        "Model Random Forest terbaik beserta preprocessing hasil pelatihan "
        "digunakan untuk prediksi. Penyeimbangan SMOTE hanya dilakukan saat "
        "pelatihan, bukan saat aplikasi berjalan."
    )
