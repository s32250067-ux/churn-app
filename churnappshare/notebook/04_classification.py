"""Melatih dan membandingkan model klasifikasi churn (supervised learning).

Tiga algoritma (Logistic Regression, Random Forest, XGBoost) masing-masing dilatih
dua kali: tanpa dan dengan fitur segmen hasil K-Means. Model terbaik dipilih
berdasarkan ROC-AUC cross-validation pada data train (bukan data test), lalu
disimpan untuk dipakai oleh aplikasi Streamlit.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

try:
    from xgboost import XGBClassifier
except ImportError:  # XGBoost opsional: script tetap jalan tanpanya.
    XGBClassifier = None


ROOT_DIR = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT_DIR / "outputs" / "preprocessing" / "data_split.joblib"
SEGMENT_PATH = ROOT_DIR / "outputs" / "segmentation" / "segment_assignments.joblib"
OUTPUT_DIR = ROOT_DIR / "outputs" / "classification"
MODEL_DIR = ROOT_DIR / "models"
RANDOM_STATE = 42


def build_models(scale_pos_weight):
    """Tiga model dengan penanganan data tidak seimbang (churn hanya ~26%)."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    else:
        print("PERINGATAN: xgboost belum terpasang, XGBoost dilewati.")
    return models


def add_segment_features(X, segments, n_segments):
    """Tambahkan label segmen sebagai kolom one-hot (segmen bukan angka berurutan)."""
    return np.hstack([X, np.eye(n_segments)[segments]])


def clean_names(names):
    return [n.replace("numeric__", "").replace("categorical__", "") for n in names]


def main():
    prepared = joblib.load(SPLIT_PATH)
    assignments = joblib.load(SEGMENT_PATH)
    n_segments = int(assignments["chosen_k"])

    y_train, y_test = prepared["y_train"], prepared["y_test"]
    feature_names = clean_names(prepared["feature_names"])
    segment_names = [f"Segmen_{i}" for i in range(n_segments)]

    feature_sets = {
        "tanpa segmen": (prepared["X_train"], prepared["X_test"], feature_names),
        "dengan segmen": (
            add_segment_features(prepared["X_train"], assignments["train"], n_segments),
            add_segment_features(prepared["X_test"], assignments["test"], n_segments),
            feature_names + segment_names,
        ),
    }

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows, fitted, curves = [], {}, {}
    for set_name, (X_tr, X_te, names) in feature_sets.items():
        for model_name, model in build_models(neg / pos).items():
            cv_auc = cross_val_score(model, X_tr, y_train, cv=cv, scoring="roc_auc")
            model.fit(X_tr, y_train)
            pred = model.predict(X_te)
            proba = model.predict_proba(X_te)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
            key = (model_name, set_name)
            fitted[key] = (model, names)
            curves[key] = roc_curve(y_test, proba)[:2]
            rows.append(
                {
                    "model": model_name,
                    "fitur": set_name,
                    "accuracy": accuracy_score(y_test, pred),
                    "precision": precision_score(y_test, pred),
                    "recall": recall_score(y_test, pred),
                    "f1": f1_score(y_test, pred),
                    "roc_auc": roc_auc_score(y_test, proba),
                    "cv_roc_auc_mean": cv_auc.mean(),
                    "cv_roc_auc_std": cv_auc.std(),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )
            print(f"Selesai: {model_name} ({set_name})")

    metrics = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / "metrik_klasifikasi.csv", index=False)

    # Pilih model terbaik dari CV pada data train, bukan dari data test.
    # Model untuk aplikasi dibatasi ke scikit-learn (tanpa XGBoost) supaya
    # Streamlit Cloud tidak butuh library tambahan. XGBoost tetap ikut dibandingkan.
    overall_best = metrics.loc[metrics["cv_roc_auc_mean"].idxmax()]
    deployable = metrics[metrics["model"] != "XGBoost"]
    best_row = deployable.loc[deployable["cv_roc_auc_mean"].idxmax()]
    best_key = (best_row["model"], best_row["fitur"])
    best_model, best_names = fitted[best_key]

    # Tabel kalibrasi: skor model vs churn yang benar-benar terjadi. Pakai prediksi
    # cross-validation pada data train, jadi tidak menyentuh data test. Perlu karena
    # class_weight="balanced" membuat skor lebih tinggi dari peluang churn sebenarnya.
    X_tr_best = feature_sets[best_row["fitur"]][0]
    oof = cross_val_predict(
        clone(best_model), X_tr_best, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    edges = np.linspace(0, 1, 11)
    bin_id = np.clip(np.digitize(oof, edges[1:-1]), 0, 9)
    calibration = pd.DataFrame(
        {
            "batas_bawah": edges[:-1],
            "batas_atas": edges[1:],
            "jumlah": np.bincount(bin_id, minlength=10),
            "churn_aktual": [
                y_train[bin_id == i].mean() if (bin_id == i).any() else np.nan
                for i in range(10)
            ],
        }
    )
    calibration.to_csv(OUTPUT_DIR / "kalibrasi_skor.csv", index=False)

    joblib.dump(
        {
            "model": best_model,
            "name": best_row["model"],
            "fitur": best_row["fitur"],
            "uses_segment": best_row["fitur"] == "dengan segmen",
            "n_segments": n_segments,
            "feature_names": best_names,
            "calibration": calibration,
        },
        MODEL_DIR / "classifier.joblib",
    )

    sns.set_theme(style="whitegrid")

    # Kurva ROC semua kombinasi model dan set fitur.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, set_name in zip(axes, feature_sets):
        for (model_name, s), (fpr, tpr) in curves.items():
            if s == set_name:
                auc = metrics[(metrics["model"] == model_name) & (metrics["fitur"] == s)][
                    "roc_auc"
                ].iloc[0]
                ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set(title=f"Kurva ROC ({set_name})", xlabel="False Positive Rate")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("True Positive Rate")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "kurva_roc.png", dpi=150)
    plt.close(fig)

    # Confusion matrix model terbaik pada data test.
    X_te_best = feature_sets[best_row["fitur"]][1]
    cm = confusion_matrix(y_test, best_model.predict(X_te_best))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Tidak churn", "Churn"],
        yticklabels=["Tidak churn", "Churn"],
        ax=ax,
    )
    ax.set(
        title=f"Confusion Matrix: {best_row['model']} ({best_row['fitur']})",
        xlabel="Prediksi",
        ylabel="Aktual",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix_terbaik.png", dpi=150)
    plt.close(fig)

    # Feature importance dari Random Forest (dengan segmen) untuk interpretasi.
    rf, rf_names = fitted[("Random Forest", "dengan segmen")]
    importance = (
        pd.Series(rf.feature_importances_, index=rf_names).sort_values(ascending=False)
    )
    importance.to_csv(OUTPUT_DIR / "feature_importance_rf.csv", header=["importance"])
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.index, top.values, color="steelblue")
    ax.set(title="12 Fitur Terpenting (Random Forest)", xlabel="Importance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance_rf.png", dpi=150)
    plt.close(fig)

    show = metrics.drop(columns=["tn", "fp", "fn", "tp"]).round(4)
    print("\nPerbandingan model (data test; kolom cv_* dari data train):")
    print(show.to_string(index=False))
    print(
        f"\nModel terbaik untuk aplikasi (ROC-AUC CV tertinggi, tanpa XGBoost): "
        f"{best_row['model']} ({best_row['fitur']})"
    )
    if overall_best["model"] == "XGBoost":
        print(
            "Catatan: XGBoost sedikit lebih tinggi di CV, tetapi tidak dipakai di "
            "aplikasi agar deployment tidak butuh library tambahan."
        )
    print("\nKalibrasi skor (cross-validation, data train):")
    print(calibration.round(3).to_string(index=False))
    print("\nPengaruh fitur segmen (selisih dengan - tanpa), per model:")
    for model_name in metrics["model"].unique():
        sub = metrics[metrics["model"] == model_name].set_index("fitur")
        diff = sub.loc["dengan segmen", ["recall", "f1", "roc_auc"]] - sub.loc[
            "tanpa segmen", ["recall", "f1", "roc_auc"]
        ]
        print(f"- {model_name}: " + ", ".join(f"{k} {v:+.4f}" for k, v in diff.items()))
    print(
        "\nCatatan: selisih sekecil ini bisa hanya noise. Jika fitur segmen tidak "
        "menaikkan skor, laporkan apa adanya: segmen berguna untuk interpretasi "
        "bisnis, bukan untuk akurasi."
    )
    print(f"\nHasil dan grafik disimpan di: {OUTPUT_DIR}")
    print(f"Model tersimpan di: {MODEL_DIR / 'classifier.joblib'}")


if __name__ == "__main__":
    main()
