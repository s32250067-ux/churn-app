"""Logika inti aplikasi: muat model, bersihkan data, tentukan segmen, prediksi churn."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
SEG_DIR = ROOT / "outputs" / "segmentation"
EDA_DIR = ROOT / "outputs" / "eda"
CLS_DIR = ROOT / "outputs" / "classification"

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


# ------------------------------------------------------------ prediksi churn
def load_classifier():
    """Muat model klasifikasi dari notebook/04. Kembalikan None jika belum dibuat."""
    path = MODEL_DIR / "classifier.joblib"
    return joblib.load(path) if path.exists() else None


def predict_churn(df: pd.DataFrame, preprocessor, kmeans, classifier) -> np.ndarray:
    """Skor risiko churn (0-1) untuk tiap baris data pelanggan mentah."""
    X = clean(df)[required_columns(preprocessor)]
    X_processed = preprocessor.transform(X)
    features = X_processed
    if classifier["uses_segment"]:
        segments = kmeans.predict(X_processed)
        features = np.hstack([X_processed, np.eye(classifier["n_segments"])[segments]])
    return classifier["model"].predict_proba(features)[:, 1]


def risk_level(score: float) -> tuple:
    """Tingkat risiko dari skor. Batas dipilih dari tabel kalibrasi: skor di atas 0,7
    sebagian besar pelanggannya benar-benar churn, skor di bawah 0,4 jarang churn."""
    if score >= 0.7:
        return "Tinggi", "🔴"
    if score >= 0.4:
        return "Sedang", "🟠"
    return "Rendah", "🟢"


def similar_churn_rate(score: float, classifier: dict):
    """Churn aktual pada pelanggan data latih dengan skor serupa: (persen, jumlah)."""
    table = classifier.get("calibration")
    if table is None:
        return None
    row = table.iloc[min(int(score * 10), len(table) - 1)]
    if row["jumlah"] < 30 or pd.isna(row["churn_aktual"]):
        return None
    return float(row["churn_aktual"]), int(row["jumlah"])


def retention_tips(row: pd.Series, score: float) -> list:
    """Saran tindakan berbasis aturan, sesuai pola yang terlihat pada EDA."""
    tips = []
    if row["Contract"] == "Month-to-month":
        tips.append("Tawarkan diskon untuk pindah ke kontrak 1 atau 2 tahun (churn kontrak bulanan jauh lebih tinggi).")
    if row["InternetService"] != "No" and (
        row["OnlineSecurity"] == "No" or row["TechSupport"] == "No"
    ):
        tips.append("Tawarkan percobaan gratis OnlineSecurity atau TechSupport (pelanggan tanpa layanan ini lebih sering churn).")
    if row["InternetService"] == "Fiber optic" and row["MonthlyCharges"] > 80:
        tips.append("Tagihan fiber optic tinggi: pertimbangkan penyesuaian paket atau diskon loyalitas.")
    if row["PaymentMethod"] == "Electronic check":
        tips.append("Dorong pembayaran otomatis (transfer bank atau kartu kredit) dengan insentif kecil.")
    if row["tenure"] <= 12:
        tips.append("Pelanggan baru (tenure 12 bulan atau kurang): beri program onboarding dan follow-up awal.")
    if score < 0.4 or not tips:
        tips = tips[:1] or ["Pertahankan layanan saat ini dan pantau secara berkala."]
    return tips
