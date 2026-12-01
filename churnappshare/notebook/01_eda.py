"""EDA awal untuk dataset Telco Customer Churn."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT_DIR / "outputs" / "eda"


def main():
    # Baca data dan periksa kondisi awal sebelum melakukan pembersihan.
    data = pd.read_csv(DATA_PATH)
    print(f"Ukuran dataset: {data.shape[0]} baris, {data.shape[1]} kolom")
    print("\nTipe data awal:")
    print(data.dtypes.to_string())
    print("\nMissing value yang terdeteksi saat dibaca:")
    print(data.isna().sum().to_string())

    # Sel kosong pada TotalCharges berupa spasi, sehingga perlu diubah menjadi NaN.
    data["TotalCharges"] = data["TotalCharges"].astype("string").str.strip()
    data["TotalCharges"] = data["TotalCharges"].replace("", pd.NA)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    print("\nMissing value setelah membersihkan TotalCharges:")
    missing = data.isna().sum()
    print(missing.to_string())
    print(f"\nTotal baris yang memiliki minimal satu missing value: "
          f"{data.isna().any(axis=1).sum()}")

    # Ringkasan target menunjukkan perbandingan pelanggan churn dan tidak churn.
    churn_counts = data["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    churn_percent = data["Churn"].value_counts(normalize=True).reindex(
        ["No", "Yes"], fill_value=0
    ) * 100
    churn_summary = pd.DataFrame(
        {"jumlah": churn_counts, "persentase": churn_percent.round(2)}
    )
    print("\nDistribusi Churn:")
    print(churn_summary.to_string())
    if "Yes" in churn_percent.index:
        print(
            "\nInterpretasi: "
            f"{churn_percent['Yes']:.2f}% pelanggan pada data berlabel churn."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Grafik distribusi churn.
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = sns.countplot(data=data, x="Churn", order=["No", "Yes"], ax=ax)
    ax.set(title="Distribusi Pelanggan Churn", xlabel="Churn", ylabel="Jumlah pelanggan")
    total = len(data)
    for bar in bars.patches:
        count = int(bar.get_height())
        ax.annotate(
            f"{count:,}\n({count / total:.1%})",
            (bar.get_x() + bar.get_width() / 2, count),
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "distribusi_churn.png", dpi=150)
    plt.close(fig)

    # Bandingkan distribusi fitur numerik untuk pelanggan churn dan tidak churn.
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, len(numeric_features), figsize=(15, 5))
    for ax, feature in zip(axes, numeric_features):
        sns.boxplot(data=data, x="Churn", y=feature, order=["No", "Yes"], ax=ax)
        ax.set_title(f"{feature} berdasarkan Churn")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fitur_numerik_per_churn.png", dpi=150)
    plt.close(fig)

    # Fitur kategori dibandingkan berdasarkan tingkat churn (proporsi label Yes).
    categorical_features = [
        column
        for column in data.columns
        if column not in {"customerID", "Churn"}
        and (data[column].dtype == "object" or column == "SeniorCitizen")
    ]
    columns = 4
    rows = (len(categorical_features) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(20, rows * 4.5))
    axes = axes.flatten()

    for ax, feature in zip(axes, categorical_features):
        rates = (
            data.groupby(feature, dropna=False)["Churn"]
            .apply(lambda values: (values == "Yes").mean() * 100)
            .rename("churn_rate")
            .reset_index()
        )
        category_column = rates.columns[0]
        sns.barplot(
            data=rates,
            x=category_column,
            y="churn_rate",
            color="steelblue",
            ax=ax,
        )
        ax.set_title(f"Tingkat Churn: {feature}")
        ax.set_xlabel("")
        ax.set_ylabel("Churn (%)")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)

    for ax in axes[len(categorical_features):]:
        ax.remove()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fitur_kategori_per_churn.png", dpi=150)
    plt.close(fig)

    print(f"\nGrafik disimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
