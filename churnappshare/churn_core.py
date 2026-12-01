"""Logika inti aplikasi: muat model, bersihkan data, tentukan segmen."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
SEG_DIR = ROOT / "outputs" / "segmentation"
EDA_DIR = ROOT / "outputs" / "eda"

# Nama segmen ditulis manual dari profil pada outputs/segmentation.
# Jika model dilatih ulang dan nomor segmen berubah, perbarui bagian ini.
SEGMENTS = {
    0: {
        "nama": "Hemat tanpa internet",
        "ringkas": "Tagihan rendah, tanpa layanan internet, kontrak panjang.",
        "saran": "Risiko rendah. Fokus pada upsell layanan internet atau paket bundel.",
    },
    1: {
        "nama": "Baru dan berisiko",
        "ringkas": "Tenure pendek, fiber optic, kontrak bulanan, tanpa layanan tambahan.",
        "saran": (
            "Risiko tertinggi. Tawarkan insentif pindah ke kontrak 1-2 tahun, "
            "paket keamanan/dukungan teknis, dan pendekatan khusus di 3 bulan pertama."
        ),
    },
    2: {
        "nama": "Premium setia",
        "ringkas": "Tenure panjang, tagihan tinggi, semua layanan tambahan, kontrak 2 tahun.",
        "saran": "Pelanggan bernilai tinggi. Jaga lewat program loyalitas dan pantau keluhan layanan.",
    },
}


def segment_info(segment_id: int) -> dict:
    default = {"nama": f"Segmen {segment_id}", "ringkas": "", "saran": ""}
    return SEGMENTS.get(int(segment_id), default)


def load_models():
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    kmeans = joblib.load(MODEL_DIR / "kmeans.joblib")
    return preprocessor, kmeans


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Sama seperti notebook: TotalCharges kosong (spasi) menjadi NaN."""
    df = df.copy()
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype("string").str.strip(), errors="coerce"
        )
    return df


def required_columns(preprocessor) -> list:
    return list(preprocessor.feature_names_in_)


def predict_segments(df: pd.DataFrame, preprocessor, kmeans):
    """Kembalikan (label segmen, jarak ke tiap pusat segmen)."""
    X = clean(df)[required_columns(preprocessor)]
    X_processed = preprocessor.transform(X)
    return kmeans.predict(X_processed), kmeans.transform(X_processed)


def load_data() -> pd.DataFrame:
    return clean(pd.read_csv(DATA_PATH))


def category_options(df: pd.DataFrame) -> dict:
    return {
        col: sorted(df[col].dropna().unique().tolist())
        for col in df.select_dtypes(exclude="number").columns
        if col not in {"customerID"}
    }


def closeness(distances: np.ndarray) -> np.ndarray:
    """Ubah jarak ke pusat segmen menjadi skor kedekatan 0-1 (jumlah = 1)."""
    inv = 1.0 / np.maximum(distances, 1e-9)
    return inv / inv.sum(axis=1, keepdims=True)
