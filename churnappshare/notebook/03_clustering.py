"""Memilih jumlah segmen dan membuat profil pelanggan dengan K-Means."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SPLIT_PATH = ROOT_DIR / "outputs" / "preprocessing" / "data_split.joblib"
OUTPUT_DIR = ROOT_DIR / "outputs" / "segmentation"
MODEL_DIR = ROOT_DIR / "models"
RANDOM_STATE = 42
K_VALUES = range(2, 11)


def main():
    prepared = joblib.load(SPLIT_PATH)
    X_train_processed = prepared["X_train"]

    # Bangun ulang split yang sama untuk mengaitkan hasil cluster dengan fitur asli.
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = data["TotalCharges"].astype("string").str.strip()
    data["TotalCharges"] = data["TotalCharges"].replace("", pd.NA)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    y = data["Churn"].map({"No": 0, "Yes": 1})
    X = data.drop(columns=["Churn", "customerID"])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    if len(X_train) != X_train_processed.shape[0]:
        raise ValueError("Jumlah baris train tidak cocok dengan hasil preprocessing.")

    # Hitung tiga metrik untuk setiap K. Silhouette memakai sampel agar lebih cepat.
    results = []
    for k in K_VALUES:
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = candidate.fit_predict(X_train_processed)
        results.append(
            {
                "k": k,
                "inertia": candidate.inertia_,
                "silhouette": silhouette_score(
                    X_train_processed,
                    labels,
                    sample_size=min(2000, len(labels)),
                    random_state=RANDOM_STATE,
                ),
                "davies_bouldin": davies_bouldin_score(X_train_processed, labels),
            }
        )

    metrics = pd.DataFrame(results)
    # Gunakan silhouette tertinggi sebagai pilihan otomatis, lalu tinjau grafik
    # elbow dan Davies-Bouldin sebelum menginterpretasikan hasilnya.
    chosen_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / "metrik_pemilihan_k.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.lineplot(data=metrics, x="k", y="inertia", marker="o", ax=axes[0])
    axes[0].set_title("Elbow (Inertia)")
    sns.lineplot(data=metrics, x="k", y="silhouette", marker="o", ax=axes[1])
    axes[1].set_title("Silhouette (lebih tinggi lebih baik)")
    sns.lineplot(data=metrics, x="k", y="davies_bouldin", marker="o", ax=axes[2])
    axes[2].set_title("Davies-Bouldin (lebih rendah lebih baik)")
    for ax in axes:
        ax.set_xlabel("Jumlah segmen (K)")
        ax.axvline(chosen_k, color="gray", linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pemilihan_k.png", dpi=150)
    plt.close(fig)

    # Fit model akhir pada train; test hanya diberi label dengan model yang sama.
    kmeans = KMeans(n_clusters=chosen_k, random_state=RANDOM_STATE, n_init=10)
    train_segments = kmeans.fit_predict(X_train_processed)
    test_segments = kmeans.predict(prepared["X_test"])
    joblib.dump(kmeans, MODEL_DIR / "kmeans.joblib")
    joblib.dump(
        {"train": train_segments, "test": test_segments, "chosen_k": chosen_k},
        OUTPUT_DIR / "segment_assignments.joblib",
    )

    # PCA hanya untuk menggambar dua dimensi; hasil K-Means tetap memakai fitur asli.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coordinates = pca.fit_transform(X_train_processed)
    pca_data = pd.DataFrame(
        {
            "PCA 1": coordinates[:, 0],
            "PCA 2": coordinates[:, 1],
            "Segmen": train_segments.astype(str),
        }
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=pca_data,
        x="PCA 1",
        y="PCA 2",
        hue="Segmen",
        palette="tab10",
        s=18,
        alpha=0.65,
        ax=ax,
    )
    ax.set_title(f"Visualisasi Segmen dengan PCA (K={chosen_k})")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "visualisasi_pca.png", dpi=150)
    plt.close(fig)

    # Ringkas rata-rata fitur numerik, churn rate, dan kategori yang paling umum.
    profile_data = X_train.reset_index(drop=True).copy()
    profile_data["Segmen"] = train_segments
    profile_data["Churn"] = y_train.reset_index(drop=True).to_numpy()
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_profile = (
        profile_data.groupby("Segmen")[numeric_features]
        .mean()
        .add_prefix("rata2_")
    )
    summary = profile_data.groupby("Segmen").agg(
        jumlah_pelanggan=("Churn", "size"),
        churn_rate=("Churn", "mean"),
    )
    summary["churn_rate_persen"] = (summary.pop("churn_rate") * 100).round(2)
    profile = summary.join(numeric_profile).reset_index()
    profile.to_csv(OUTPUT_DIR / "profil_numerik_dan_churn.csv", index=False)

    category_modes = profile_data.groupby("Segmen")[categorical_features].agg(
        lambda values: values.mode(dropna=True).iloc[0]
    )
    category_modes.to_csv(OUTPUT_DIR / "kategori_umum_per_segmen.csv")

    print(f"Pilihan otomatis K: {chosen_k} (silhouette tertinggi pada rentang 2-10)")
    print("\nMetrik pemilihan K:")
    print(metrics.round(4).to_string(index=False))
    print("\nProfil numerik dan churn per segmen:")
    print(profile.round(2).to_string(index=False))
    print("\nKategori paling umum per segmen:")
    print(category_modes.to_string())

    top_segment = summary["churn_rate_persen"].idxmax()
    top_profile = profile.set_index("Segmen").loc[top_segment]
    print(
        "\nInterpretasi bisnis awal: "
        f"Segmen {top_segment} memiliki churn rate tertinggi "
        f"({top_profile['churn_rate_persen']:.2f}%) dan rata-rata tenure "
        f"{top_profile['rata2_tenure']:.1f} bulan. "
        "Gunakan kategori umumnya sebagai petunjuk untuk strategi retensi, "
        "bukan sebagai bukti sebab-akibat."
    )
    print(f"\nHasil dan grafik disimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
