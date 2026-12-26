"""Dependency-light inference for the exported training pipeline."""

from array import array
import gzip
import json
from pathlib import Path
import sys


MODEL_METADATA_PATH = Path(__file__).resolve().parent / "model_metadata.json"
FOREST_PATH = Path(__file__).resolve().parent / "forest.bin.gz"


def load_model():
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    compressed = FOREST_PATH.read_bytes()
    raw = gzip.decompress(compressed)
    view = memoryview(raw)
    offset = 0
    arrays = {}

    for key, typecode in (
        ("left", "i"),
        ("right", "i"),
        ("feature", "h"),
        ("threshold", "d"),
        ("probability", "d"),
    ):
        values = array(typecode)
        byte_count = metadata["node_count"] * values.itemsize
        values.frombytes(view[offset : offset + byte_count])
        if sys.byteorder != "little":
            values.byteswap()
        arrays[key] = values
        offset += byte_count

    if offset != len(raw):
        raise ValueError("Ukuran file model tidak sesuai metadata.")
    return metadata, arrays


def _clean_input(values, metadata):
    cleaned = {}
    placeholders = {"?", "-", "tidak diisi", "nan", "none", ""}

    for key, value in values.items():
        if value is None:
            cleaned[key] = None
            continue
        text = str(value).strip()
        cleaned[key] = None if text.lower() in placeholders else text

    index = _to_number(cleaned.get("indeks_pembangunan_kota"))
    if index is not None:
        if index > 1:
            index /= 10
        if index < 0 or index > 1:
            index = None
    cleaned["indeks_pembangunan_kota"] = index

    for key, valid_range in (
        ("jam_pelatihan", (None, 0)),
        ("skor_tes_awal", (0, 100)),
        ("estimasi_gaji_bulanan_juta", (None, 0)),
    ):
        number = _to_number(cleaned.get(key))
        if number is not None:
            lower, upper = valid_range
            if (lower is None and number <= upper) or (
                lower is not None and (number < lower or number > upper)
            ):
                number = None
        cleaned[key] = number

    if cleaned.get("jenis_kelamin") is not None:
        cleaned["jenis_kelamin"] = cleaned["jenis_kelamin"].title()
    if cleaned.get("pengalaman_relevan") is not None:
        cleaned["pengalaman_relevan"] = cleaned["pengalaman_relevan"].capitalize()

    mappings = {
        "status_kuliah": {
            "tidak kuliah": "Tidak Kuliah",
            "full time": "Full Time",
            "part time": "Part Time",
        },
        "pendidikan": {
            "sd": "SD",
            "smp": "SMP",
            "sma": "SMA",
            "s1": "S1",
            "s2": "S2",
            "s3": "S3",
        },
        "jurusan": {
            "stem": "STEM",
            "bisnis": "Bisnis",
            "humaniora": "Humaniora",
            "seni": "Seni",
            "jurusan lain": "Jurusan Lain",
            "tidak ada jurusan": "Tidak Ada Jurusan",
        },
        "sumber_info": {
            "teman": "Teman",
            "linkedin": "LinkedIn",
            "instagram": "Instagram",
            "website": "Website",
            "kampus": "Kampus",
        },
    }
    for key, mapping in mappings.items():
        value = cleaned.get(key)
        cleaned[key] = mapping.get(value.lower()) if value is not None else None

    if cleaned.get("ukuran_perusahaan") == "Oct-49":
        cleaned["ukuran_perusahaan"] = "10-49"

    experience = cleaned.get("lama_pengalaman_thn")
    if experience is not None:
        experience = experience.replace(" tahun", "").strip()
        if experience == "<1":
            experience = "0"
        elif experience == ">20":
            experience = "21"
        cleaned["lama_pengalaman_thn"] = _to_number(experience)
    else:
        cleaned["lama_pengalaman_thn"] = None

    gap = cleaned.get("jeda_pindah_kerja_thn")
    if gap is not None:
        if gap == "Belum pernah":
            gap = "0"
        elif gap == ">4":
            gap = "5"
        cleaned["jeda_pindah_kerja_thn"] = _to_number(gap)
    else:
        cleaned["jeda_pindah_kerja_thn"] = None

    top_cities = metadata["cleaner"]["top_cities"]
    city = cleaned.get("kode_kota")
    if city not in top_cities:
        cleaned["kode_kota"] = "Kota_Lain"

    for key, (lower, upper) in metadata["cleaner"]["bounds"].items():
        number = _to_number(cleaned.get(key))
        if number is not None:
            number = min(max(number, lower), upper)
        cleaned[key] = number

    return cleaned


def _to_number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _make_features(values, metadata):
    cleaned = _clean_input(values, metadata)
    features = []

    numeric = metadata["numeric"]
    for index, key in enumerate(numeric["columns"]):
        value = cleaned.get(key)
        if value is None:
            value = numeric["impute"][index]
        features.append((value - numeric["mean"][index]) / numeric["scale"][index])

    ordinal = metadata["ordinal"]
    for index, key in enumerate(ordinal["columns"]):
        value = cleaned.get(key)
        if value is None:
            value = ordinal["impute"][index]
        categories = ordinal["categories"][index]
        try:
            encoded = categories.index(value)
        except ValueError:
            encoded = ordinal["unknown_value"]
        features.append(
            (encoded - ordinal["mean"][index]) / ordinal["scale"][index]
        )

    nominal = metadata["nominal"]
    feature_offset = len(features)
    features.extend([0.0] * nominal["feature_count"])
    for column_index, key in enumerate(nominal["columns"]):
        value = cleaned.get(key)
        if value is None:
            value = nominal["impute"][column_index]
        categories = nominal["categories"][column_index]
        try:
            category_index = categories.index(value)
        except ValueError:
            continue
        features[feature_offset + nominal["offsets"][column_index] + category_index] = 1.0

    return features


def predict_proba(values, model):
    metadata, arrays = model
    features = array("f", _make_features(values, metadata))
    left = arrays["left"]
    right = arrays["right"]
    split_feature = arrays["feature"]
    threshold = arrays["threshold"]
    probability = arrays["probability"]

    total = 0.0
    root = 0
    for node_count in metadata["node_counts"]:
        node = root
        while left[node] != -1:
            if features[split_feature[node]] <= threshold[node]:
                node = root + left[node]
            else:
                node = root + right[node]
        total += probability[node]
        root += node_count

    move_probability = total / len(metadata["node_counts"])
    return 1.0 - move_probability, move_probability


def predict(values, model):
    stay_probability, move_probability = predict_proba(values, model)
    return int(move_probability > stay_probability)
