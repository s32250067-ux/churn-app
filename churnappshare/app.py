"""Aplikasi Streamlit: analisis churn dan segmentasi pelanggan Telco.

Jalankan dari folder churn-app:  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import churn_core as core

st.set_page_config(page_title="Segmentasi Pelanggan Telco", page_icon="📶", layout="wide")


@st.cache_resource
def get_models():
    return core.load_models()


@st.cache_resource
def get_classifier():
    return core.load_classifier()


@st.cache_data
def get_data():
    return core.load_data()


try:
    preprocessor, kmeans = get_models()
    classifier = get_classifier()
except Exception as exc:  # versi scikit-learn berbeda adalah penyebab paling umum
    st.error(
        "Model gagal dimuat. Model disimpan dengan scikit-learn 1.7.2, jadi pasang "
        "versi yang sama: `pip install -r requirements.txt`."
    )
    st.exception(exc)
    st.stop()

data = get_data()
options = core.category_options(data)
profile = pd.read_csv(core.SEG_DIR / "profil_numerik_dan_churn.csv")
modes = pd.read_csv(core.SEG_DIR / "kategori_umum_per_segmen.csv")
metrics = pd.read_csv(core.SEG_DIR / "metrik_pemilihan_k.csv")

NO_CLASSIFIER_MSG = (
    "Model prediksi churn belum tersedia. Jalankan `python notebook/04_classification.py` "
    "lalu muat ulang halaman ini."
)

st.title("Segmentasi Pelanggan Telco")
st.caption(
    "Dataset Telco Customer Churn · segmentasi K-Means (unsupervised) "
    "dan prediksi churn (supervised)"
)

tab_data, tab_seg, tab_one, tab_batch, tab_eval = st.tabs(
    ["Ringkasan data", "Segmen pelanggan", "Cek satu pelanggan",
     "Cek banyak pelanggan", "Evaluasi model"]
)

# ---------------------------------------------------------------- Ringkasan data
with tab_data:
    churn_rate = (data["Churn"] == "Yes").mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(data):,}")
    c2.metric("Pelanggan churn", f"{(data['Churn'] == 'Yes').sum():,}")
    c3.metric("Tingkat churn", f"{churn_rate:.1f}%")
    c4.metric("Rata-rata tenure", f"{data['tenure'].mean():.0f} bulan")

    st.subheader("Tingkat churn per kategori")
    feature = st.selectbox(
        "Pilih fitur",
        [c for c in options if c != "Churn"] + ["SeniorCitizen"],
        index=[c for c in options if c != "Churn"].index("Contract"),
    )
    rates = (
        data.groupby(feature)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
        .rename("churn").reset_index()
    )
    rates[feature] = rates[feature].astype(str)
    st.altair_chart(
        alt.Chart(rates).mark_bar().encode(
            x=alt.X(f"{feature}:N", title=None, sort="-y"),
            y=alt.Y("churn:Q", title="Churn (%)"),
            tooltip=[feature, alt.Tooltip("churn:Q", format=".1f")],
        ).properties(height=320),
        width="stretch",
    )

    st.subheader("Sebaran fitur numerik")
    num = st.selectbox("Pilih fitur numerik", ["tenure", "MonthlyCharges", "TotalCharges"])
    st.altair_chart(
        alt.Chart(data.dropna(subset=[num])).mark_bar(opacity=0.7).encode(
            x=alt.X(f"{num}:Q", bin=alt.Bin(maxbins=30), title=num),
            y=alt.Y("count()", stack=None, title="Jumlah pelanggan"),
            color=alt.Color("Churn:N"),
        ).properties(height=300),
        width="stretch",
    )

# ---------------------------------------------------------------- Segmen
with tab_seg:
    st.write(
        "Profil dihitung pada data latih (5.634 pelanggan). Nama segmen adalah "
        "ringkasan dari profil, bukan keluaran model."
    )
    cols = st.columns(len(profile))
    for col, (_, row) in zip(cols, profile.iterrows()):
        info = core.segment_info(row["Segmen"])
        with col.container(border=True):
            st.markdown(f"**Segmen {int(row['Segmen'])}: {info['nama']}**")
            st.caption(info["ringkas"])
            st.metric("Tingkat churn", f"{row['churn_rate_persen']:.1f}%")
            st.write(
                f"{int(row['jumlah_pelanggan']):,} pelanggan  \n"
                f"Tenure rata-rata {row['rata2_tenure']:.0f} bulan  \n"
                f"Tagihan bulanan rata-rata {row['rata2_MonthlyCharges']:.0f}"
            )

    st.subheader("Kategori paling umum per segmen")
    st.dataframe(modes.set_index("Segmen").T, width="stretch")

    left, right = st.columns(2)
    left.subheader("Visualisasi PCA")
    left.image(str(core.SEG_DIR / "visualisasi_pca.png"), width="stretch")
    right.subheader("Pemilihan jumlah segmen")
    long = metrics.melt("k", ["silhouette", "davies_bouldin"], "metrik", "nilai")
    right.altair_chart(
        alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("k:O", title="Jumlah segmen (K)"), y=alt.Y("nilai:Q", title=None),
            color="metrik:N", column=alt.Column("metrik:N", title=None),
        ).resolve_scale(y="independent").properties(width=170, height=240),
    )
    right.caption(
        "Silhouette tertinggi ada di K=3, tetapi selisihnya dari K=2 dan K=4 kecil "
        "(sekitar 0,23). Segmen ini tidak terpisah tegas, jadi pakai sebagai petunjuk."
    )
    st.caption(
        "Profil segmen menunjukkan keterkaitan, bukan sebab-akibat. "
        "Saran retensi adalah titik awal untuk diuji."
    )

# ---------------------------------------------------------------- Satu pelanggan
with tab_one:
    st.write("Isi profil pelanggan untuk melihat segmen dan risiko churn-nya.")
    a, b, c = st.columns(3)
    with a:
        gender = st.selectbox("Gender", options["gender"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
        partner = st.selectbox("Partner", options["Partner"])
        dependents = st.selectbox("Dependents", options["Dependents"])
        tenure = st.slider("Tenure (bulan)", 0, 72, 12)
    with b:
        phone = st.selectbox("Layanan telepon", options["PhoneService"])
        lines = (
            st.selectbox("Multiple lines", ["No", "Yes"])
            if phone == "Yes" else "No phone service"
        )
        internet = st.selectbox("Layanan internet", options["InternetService"])
        has_net = internet != "No"
        addons = {}
        for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"]:
            addons[name] = (
                st.selectbox(name, ["No", "Yes"]) if has_net else "No internet service"
            )
    with c:
        contract = st.selectbox("Kontrak", options["Contract"])
        paperless = st.selectbox("Paperless billing", options["PaperlessBilling"])
        payment = st.selectbox("Metode pembayaran", options["PaymentMethod"])
        monthly = st.number_input("Tagihan bulanan", 0.0, 200.0, 70.0, step=0.5)
        auto_total = st.checkbox("Hitung total tagihan otomatis (tenure × bulanan)", True)
        total = tenure * monthly if auto_total else st.number_input(
            "Total tagihan", 0.0, 10000.0, float(tenure * monthly), step=1.0
        )

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, **addons,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }])
    labels, dist = core.predict_segments(row, preprocessor, kmeans)
    seg = int(labels[0])
    info = core.segment_info(seg)
    seg_churn = profile.loc[profile["Segmen"] == seg, "churn_rate_persen"].iloc[0]

    st.divider()
    r1, r2 = st.columns([1, 1])
    with r1:
        st.subheader(f"Segmen {seg}: {info['nama']}")
        st.write(info["ringkas"])
        st.metric("Tingkat churn historis segmen ini", f"{seg_churn:.1f}%")
        st.info(info["saran"])
        st.caption(
            "Angka churn segmen adalah rata-rata kelompok, bukan prediksi untuk "
            "pelanggan ini. Prediksi per pelanggan ada di bagian bawah."
        )
    with r2:
        share = core.closeness(dist)[0]
        near = pd.DataFrame({
            "Segmen": [f"{i}: {core.segment_info(i)['nama']}" for i in range(len(share))],
            "Kedekatan (%)": share * 100,
        })
        st.write("Kedekatan ke tiap segmen")
        st.altair_chart(
            alt.Chart(near).mark_bar().encode(
                y=alt.Y("Segmen:N", title=None, sort="-x"),
                x=alt.X("Kedekatan (%):Q", scale=alt.Scale(domain=[0, 100])),
            ).properties(height=140),
            width="stretch",
        )

    # ---- Prediksi churn (model supervised)
    st.divider()
    st.subheader("Prediksi churn untuk pelanggan ini")
    if classifier is None:
        st.info(NO_CLASSIFIER_MSG)
    else:
        score = float(core.predict_churn(row, preprocessor, kmeans, classifier)[0])
        level, icon = core.risk_level(score)
        similar = core.similar_churn_rate(score, classifier)

        m1, m2, m3 = st.columns(3)
        m1.metric("Skor risiko churn", f"{score * 100:.0f}%")
        m2.metric("Tingkat risiko", f"{icon} {level}")
        if similar is not None:
            m3.metric(
                "Churn aktual pada skor serupa",
                f"{similar[0] * 100:.0f}%",
                help=f"Dari {similar[1]:,} pelanggan data latih dengan skor di rentang yang sama.",
            )
        st.progress(min(max(score, 0.0), 1.0))

        st.markdown("**Saran tindakan**")
        for tip in core.retention_tips(row.iloc[0], score):
            st.write(f"- {tip}")
        st.caption(
            "Model memakai class weight seimbang agar churn tidak terlewat, sehingga skornya "
            "lebih tinggi dari peluang churn sebenarnya. Baca skor sebagai peringkat risiko, "
            "dan lihat 'churn aktual pada skor serupa' untuk gambaran yang lebih nyata."
        )

# ---------------------------------------------------------------- Banyak pelanggan
with tab_batch:
    st.write(
        "Unggah CSV pelanggan untuk menentukan segmen dan risiko churn sekaligus. "
        "Kolom yang dibutuhkan: "
        + ", ".join(f"`{c}`" for c in core.required_columns(preprocessor))
        + ". Kolom `customerID` bersifat opsional."
    )
    st.download_button(
        "Unduh contoh CSV (20 baris)",
        data.drop(columns=["Churn"]).head(20).to_csv(index=False),
        "contoh_pelanggan.csv", "text/csv",
    )
    upload = st.file_uploader("Berkas CSV", type="csv")
    if upload is not None:
        df = pd.read_csv(upload)
        missing = [c for c in core.required_columns(preprocessor) if c not in df.columns]
        if missing:
            st.error("Kolom berikut tidak ada di berkas: " + ", ".join(missing))
        else:
            labels, _ = core.predict_segments(df, preprocessor, kmeans)
            out = df.copy()
            out["Segmen"] = labels
            out["Nama segmen"] = [core.segment_info(s)["nama"] for s in labels]
            if classifier is not None:
                scores = core.predict_churn(df, preprocessor, kmeans, classifier)
                out["Skor risiko churn"] = scores.round(4)
                out["Tingkat risiko"] = [core.risk_level(s)[0] for s in scores]
            else:
                st.info(NO_CLASSIFIER_MSG)
            st.write(f"{len(out):,} pelanggan diproses.")
            counts = out["Nama segmen"].value_counts().rename("Jumlah").reset_index()
            st.dataframe(counts, hide_index=True)
            if "Tingkat risiko" in out:
                risk_counts = out["Tingkat risiko"].value_counts().rename("Jumlah").reset_index()
                st.dataframe(risk_counts, hide_index=True)
            st.dataframe(out, width="stretch")
            st.download_button(
                "Unduh hasil", out.to_csv(index=False), "hasil_segmen.csv", "text/csv"
            )

# ---------------------------------------------------------------- Evaluasi model
with tab_eval:
    st.subheader("Model 1: K-Means (unsupervised)")
    k_used = len(profile)
    chosen = metrics[metrics["k"] == k_used].iloc[0]
    e1, e2, e3 = st.columns(3)
    e1.metric("Jumlah segmen (K)", k_used)
    e2.metric("Silhouette", f"{chosen['silhouette']:.3f}", help="Lebih tinggi lebih baik")
    e3.metric("Davies-Bouldin", f"{chosen['davies_bouldin']:.3f}", help="Lebih rendah lebih baik")
    st.caption(
        "Silhouette sekitar 0,24 tergolong sedang: segmen terpisah cukup jelas tetapi tidak "
        "tegas. Grafik pemilihan K ada di tab Segmen pelanggan."
    )

    st.subheader("Model 2: prediksi churn (supervised)")
    cls_metrics_path = core.CLS_DIR / "metrik_klasifikasi.csv"
    if classifier is None or not cls_metrics_path.exists():
        st.info(NO_CLASSIFIER_MSG)
    else:
        cls = pd.read_csv(cls_metrics_path)
        used = cls[(cls["model"] == classifier["name"]) & (cls["fitur"] == classifier["fitur"])].iloc[0]
        st.success(
            f"Model yang dipakai aplikasi: {classifier['name']} ({classifier['fitur']}), "
            "dipilih dari ROC-AUC cross-validation pada data latih. "
            "Angka di bawah dihitung pada data uji (20% data, tidak dipakai saat training)."
        )
        f1c, f2c, f3c, f4c, f5c = st.columns(5)
        f1c.metric("Accuracy", f"{used['accuracy']:.3f}")
        f2c.metric("Precision", f"{used['precision']:.3f}")
        f3c.metric("Recall", f"{used['recall']:.3f}", help="Dari semua pelanggan yang benar-benar churn, berapa yang terdeteksi")
        f4c.metric("F1-score", f"{used['f1']:.3f}")
        f5c.metric("ROC-AUC", f"{used['roc_auc']:.3f}")

        st.write("Perbandingan semua model (dengan dan tanpa fitur segmen)")
        show = cls.drop(columns=["tn", "fp", "fn", "tp"]).round(4)
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(
            "Data tidak seimbang (churn sekitar 26%), jadi Recall dan F1 kelas churn lebih "
            "penting daripada Accuracy. Selisih skor dengan vs tanpa fitur segmen sangat kecil: "
            "segmen berguna untuk interpretasi bisnis, bukan untuk menaikkan akurasi. "
            "XGBoost ikut dibandingkan tetapi tidak dipakai di aplikasi."
        )

        gl, gr = st.columns(2)
        gl.subheader("Kurva ROC")
        if (core.CLS_DIR / "kurva_roc.png").exists():
            gl.image(str(core.CLS_DIR / "kurva_roc.png"), width="stretch")
        gr.subheader("Confusion matrix (data uji)")
        if (core.CLS_DIR / "confusion_matrix_terbaik.png").exists():
            gr.image(str(core.CLS_DIR / "confusion_matrix_terbaik.png"), width="stretch")

        st.subheader("Fitur paling berpengaruh (Random Forest)")
        if (core.CLS_DIR / "feature_importance_rf.png").exists():
            st.image(str(core.CLS_DIR / "feature_importance_rf.png"), width=700)
        st.caption("Feature importance menunjukkan fitur yang dipakai model, bukan bukti sebab-akibat.")
