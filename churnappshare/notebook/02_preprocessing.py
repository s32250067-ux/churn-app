"""Membersihkan, membagi, dan mentransformasi data Telco Churn."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT_DIR / "outputs" / "preprocessing"
MODEL_DIR = ROOT_DIR / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    data = pd.read_csv(DATA_PATH)

    # Ubah TotalCharges menjadi angka; spasi kosong menjadi NaN untuk diimputasi.
    data["TotalCharges"] = data["TotalCharges"].astype("string").str.strip()
    data["TotalCharges"] = data["TotalCharges"].replace("", pd.NA)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Pisahkan target dari fitur dan ubah label agar bisa dipakai model.
    y = data.pop("Churn").map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Kolom Churn memiliki label selain 'No' atau 'Yes'.")
    X = data.drop(columns=["customerID"])

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    # Bagi data sebelum fit imputer, encoder, dan scaler untuk mencegah leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    # Fit hanya pada train; test hanya ditransformasikan dengan parameter train.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "X_train": X_train_processed,
            "X_test": X_test_processed,
            "y_train": y_train.to_numpy(),
            "y_test": y_test.to_numpy(),
            "feature_names": feature_names,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
        OUTPUT_DIR / "data_split.joblib",
    )
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")

    print(f"Jumlah fitur numerik: {len(numeric_features)}")
    print(f"Jumlah fitur kategori: {len(categorical_features)}")
    print(f"Jumlah fitur setelah encoding: {len(feature_names)}")
    print(f"Bentuk train: {X_train_processed.shape}")
    print(f"Bentuk test: {X_test_processed.shape}")
    print("\nProporsi churn (train):")
    print(y_train.value_counts(normalize=True).sort_index().rename(index={0: "No", 1: "Yes"}))
    print("\nProporsi churn (test):")
    print(y_test.value_counts(normalize=True).sort_index().rename(index={0: "No", 1: "Yes"}))
    print(
        "\nBerkas tersimpan:\n"
        f"- {OUTPUT_DIR / 'data_split.joblib'}\n"
        f"- {MODEL_DIR / 'preprocessor.joblib'}"
    )


if __name__ == "__main__":
    main()
