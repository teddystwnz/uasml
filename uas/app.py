"""Prediksi Churn Nasabah Bank - UAS Machine Learning
Dataset: Bank Customer Churn Prediction (10.000 nasabah, 3 negara). Alur: EDA -> Preprocessing -> Modeling -> Evaluasi -> Deployment."""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, classification_report,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import pickle

st.set_page_config(page_title="Prediksi Churn Nasabah Bank", page_icon="🏦", layout="wide")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Bank_Customer_Churn_Prediction.csv")
TARGET = "churn"
DROP = ["customer_id"]


@st.cache_data(show_spinner=False)
def load_data(file):
    return pd.read_csv(file)


def clean(raw):
    """Data siap model: buang ID/kolom bocor/duplikat, buat target biner Churn."""
    d = raw.drop(columns=[c for c in DROP if c in raw.columns]).drop_duplicates()
    return d.rename(columns={TARGET: "Churn"})


def get_df():
    up = st.sidebar.file_uploader("Unggah Bank_Customer_Churn_Prediction.csv (opsional)", type="csv")
    if up is not None:
        return load_data(up)
    if os.path.exists(DATA_PATH):
        return load_data(DATA_PATH)
    return None


def build_models(num, cat):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    algos = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "SVM (RBF)": SVC(probability=True, class_weight="balanced", random_state=42),
        "Naive Bayes": GaussianNB(),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    return {n: Pipeline([("pre", pre), ("clf", m)]) for n, m in algos.items()}


@st.cache_resource(show_spinner="Melatih model...")
def train_all(df):
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    num = X.select_dtypes("number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models, rows, probs = build_models(num, cat), [], {}
    for n, p in models.items():
        p.fit(Xtr, ytr)
        pr = p.predict_proba(Xte)[:, 1]
        pd_ = (pr >= 0.5).astype(int)
        probs[n] = pr
        rows.append({"Model": n, "Accuracy": (pd_ == yte).mean(), "Precision": precision_score(yte, pd_),
                     "Recall": recall_score(yte, pd_), "F1": f1_score(yte, pd_),
                     "ROC-AUC": roc_auc_score(yte, pr), "PR-AUC": average_precision_score(yte, pr)})
    res = pd.DataFrame(rows).set_index("Model").sort_values("PR-AUC", ascending=False)
    try:  # simpan model terbaik (pickle), seperti Bab 3-7 buku referensi
        with open("model_churn.pkl", "wb") as f:
            pickle.dump(models[res.index[0]], f)
    except OSError:
        pass
    return models, res, probs, Xte, yte, num, cat


st.sidebar.title("💳 Churn Nasabah")
page = st.sidebar.radio("Menu", ["Beranda", "EDA: 10 Masalah Kritis", "PCA (Reduksi Dimensi)", "Modeling & Evaluasi", "Prediksi (Deployment)", "Tentang"])
raw = get_df()
df = clean(raw) if raw is not None else None

if page == "Beranda":
    st.title("Prediksi Churn Nasabah Bank")
    st.markdown("""
Aplikasi ini mengikuti alur **CRISP-DM**: pemahaman bisnis dan data, EDA, persiapan data, modeling,
evaluasi, dan deployment. Tujuannya mengidentifikasi nasabah yang berpotensi berhenti menggunakan
bank (*churn*) agar bank dapat melakukan retensi lebih awal.

**Dataset:** Bank Customer Churn Prediction, 10.000 nasabah dari Prancis, Spanyol, dan Jerman.
Target `churn` (1 = nasabah pergi, ±20%). Fitur: skor kredit, negara, gender, usia, lama menjadi nasabah (tenure),
saldo, jumlah produk, kepemilikan kartu kredit, status aktif, dan estimasi gaji.

**Metrik utama:** Recall, F1, dan PR-AUC, karena kelas churn tidak seimbang dan kegagalan
mendeteksi nasabah churn lebih mahal daripada salah memberi tawaran retensi.
""")
    if df is None:
        st.warning("Dataset belum tersedia. Letakkan `Bank_Customer_Churn_Prediction.csv` di folder `data/` repositori atau unggah lewat sidebar.")
    else:
        st.success(f"Dataset dimuat: {df.shape[0]:,} baris, {df.shape[1]} kolom.")
        st.dataframe(df.head(10), width="stretch")
    st.stop()

if page == "Tentang":
    st.header("Tentang")
    st.markdown("""
**Mata kuliah:** Machine Learning, UAS 2026  
**Algoritma:** Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes, Gradient Boosting  
**Modul kelompok:** 10 masalah kritis EDA, reduksi dimensi (PCA), dan penerapan algoritma klasifikasi.  \n**Alur:** dataset, pembersihan data, membuat model, evaluasi, menyimpan model (pickle), aplikasi Streamlit.  
**Dataset:** Bank Customer Churn Prediction (Kaggle).  \n**Referensi:** Buku *Implementasi Machine Learning berbasis Web dengan Framework Streamlit* (Bab 3-7).
""")
    st.stop()

if df is None:
    st.warning("Dataset belum tersedia. Letakkan `Bank_Customer_Churn_Prediction.csv` di folder `data/` atau unggah lewat sidebar.")
    st.stop()

if page == "EDA: 10 Masalah Kritis":
    st.header("EDA: 10 Masalah Kritis pada Dataset")
    st.caption("Dianalisis pada data mentah, sebelum dibersihkan. Setiap masalah berisi temuan dan keputusan penanganan.")
    num_raw = raw.select_dtypes("number").columns.drop(DROP + [TARGET], errors="ignore")
    cat_raw = raw.select_dtypes(exclude="number").columns
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris", f"{len(raw):,}"); c2.metric("Kolom", raw.shape[1]); c3.metric("Proporsi churn", f"{raw[TARGET].mean():.1%}")

    with st.expander("1. Nilai hilang (missing values)", expanded=True):
        m = raw.isna().sum(); m = m[m > 0]
        st.write("Kolom dengan nilai hilang:", "tidak ada" if m.empty else m.to_dict())
        st.info("Penanganan: jika ada, imputasi median (numerik) / modus (kategorik) di dalam Pipeline.")
    with st.expander("2. Data duplikat"):
        dup = int(raw.drop(columns=[c for c in DROP if c in raw.columns]).duplicated().sum())
        st.write(f"Baris duplikat (tanpa ID): **{dup}**"); st.info("Penanganan: `drop_duplicates()` pada tahap pembersihan.")
    with st.expander("3. Tipe data tidak sesuai"):
        st.dataframe(raw.dtypes.astype(str).rename("dtype").to_frame().T, width="stretch")
        st.info("Penanganan: kolom ID dibuang; fitur kategorik di-one-hot; target diubah menjadi biner (1 = churn).")
    with st.expander("4. Outlier (aturan IQR)"):
        out = {c: int(((raw[c] < raw[c].quantile(.25) - 1.5 * (raw[c].quantile(.75) - raw[c].quantile(.25))) |
                       (raw[c] > raw[c].quantile(.75) + 1.5 * (raw[c].quantile(.75) - raw[c].quantile(.25)))).sum()) for c in num_raw}
        o = pd.Series(out).sort_values(ascending=False); st.bar_chart(o)
        st.info("Penanganan: outlier pada data keuangan/transaksi adalah perilaku nyata, jadi dipertahankan; model berbasis pohon tahan outlier, sedangkan scaling dipakai untuk model lain.")
    with st.expander("5. Kategori tidak konsisten / nilai tidak lazim"):
        for c in cat_raw: st.write(f"`{c}`:", raw[c].value_counts().to_dict())
        zeros = {c: round(float((raw[c] == 0).mean() * 100), 1) for c in ["balance"] if c in raw.columns}
        st.write("Persentase nilai 0 (saldo):", zeros)
        st.info("Penanganan: kategori konsisten sehingga cukup di-one-hot. Saldo 0 dalam jumlah besar adalah kondisi nyata (rekening tanpa saldo), dipertahankan.")
    with st.expander("6. Ketidakseimbangan kelas"):
        vc = raw[TARGET].map({0: "Bertahan", 1: "Churn"}).value_counts(); st.bar_chart(vc)
        st.info("Penanganan: `class_weight='balanced'`, stratified split, dan metrik Recall/F1/PR-AUC (bukan accuracy).")
    with st.expander("7. Distribusi miring (skewness)"):
        sk = raw[num_raw].skew().sort_values(); st.bar_chart(sk)
        st.info("Penanganan: fitur dengan |skew| > 1 dapat ditransformasi log; StandardScaler untuk model sensitif skala.")
    with st.expander("8. Multikolinearitas"):
        corr = raw[num_raw].corr(); fig, ax = plt.subplots(figsize=(9, 6)); sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax); st.pyplot(fig)
        pairs = corr.abs().where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(ascending=False)
        st.write("Pasangan fitur berkorelasi tertinggi:"); st.dataframe(pairs.head(5).rename("|r|"))
        st.info("Penanganan: fitur redundan dibuang atau diringkas dengan PCA (lihat menu PCA).")
    with st.expander("9. Kolom tidak relevan / berpotensi data leakage"):
        sus = [c for c in DROP if c in raw.columns]
        st.write("Kolom yang dibuang:", sus or "tidak ada")
        st.info("`customer_id` hanya pengenal unik tanpa makna prediktif sehingga dibuang agar model tidak menghafal ID.")
    with st.expander("10. Skala fitur yang sangat berbeda"):
        r = raw[num_raw].describe().T[["min", "max", "mean", "std"]]; st.dataframe(r, width="stretch")
        st.info("Penanganan: `StandardScaler` di dalam Pipeline (fit hanya pada data latih).")
    st.subheader("Hubungan fitur dengan churn")
    col = st.selectbox("Fitur", [c for c in df.columns if c != "Churn"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if pd.api.types.is_numeric_dtype(df[col]): sns.boxplot(x=df["Churn"].map({0: "Aktif", 1: "Churn"}), y=df[col], ax=ax)
    else: df.groupby(col)["Churn"].mean().sort_values().mul(100).plot.barh(ax=ax); ax.set_xlabel("% churn")
    st.pyplot(fig)

elif page == "PCA (Reduksi Dimensi)":
    st.header("Reduksi Dimensi dengan PCA")
    X = df.drop(columns=["Churn"]); y = df["Churn"]
    numc = X.select_dtypes("number").columns
    Z = StandardScaler().fit_transform(X[numc])
    pca = PCA().fit(Z)
    evr = pca.explained_variance_ratio_; cum = np.cumsum(evr)
    k95 = int(np.argmax(cum >= 0.95) + 1)
    st.markdown(f"PCA diterapkan pada **{len(numc)} fitur numerik** yang sudah distandardisasi. "
                f"Dibutuhkan **{k95} komponen** untuk menjelaskan ≥ 95% variansi.")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(range(1, len(evr) + 1), evr, label="Per komponen"); ax.plot(range(1, len(evr) + 1), cum, "r-o", label="Kumulatif")
    ax.axhline(0.95, ls="--", c="gray"); ax.set_xlabel("Komponen"); ax.set_ylabel("Variansi dijelaskan"); ax.legend(); st.pyplot(fig)
    P2 = PCA(n_components=2).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(P2[:, 0], P2[:, 1], c=y, cmap="coolwarm", s=8, alpha=.5); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Proyeksi 2D (merah = churn)")
    st.pyplot(fig)
    load = pd.DataFrame(pca.components_[:2].T, index=numc, columns=["PC1", "PC2"])
    st.write("Loading fitur pada PC1 dan PC2"); st.dataframe(load.round(3).sort_values("PC1", key=abs, ascending=False), width="stretch")
    k = st.slider("Jumlah komponen untuk dibandingkan", 2, len(numc), k95)
    if st.button("Bandingkan performa dengan vs tanpa PCA"):
        Xtr, Xte, ytr, yte = train_test_split(X[numc], y, test_size=0.2, stratify=y, random_state=42)
        rows = []
        for nm, steps in {"Tanpa PCA": [StandardScaler()], f"PCA ({k} komponen)": [StandardScaler(), PCA(n_components=k)]}.items():
            p = Pipeline([(f"s{i}", t) for i, t in enumerate(steps)] + [("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]).fit(Xtr, ytr)
            pr = p.predict_proba(Xte)[:, 1]; pd_ = (pr >= .5).astype(int)
            rows.append({"Skenario": nm, "Fitur": Xtr.shape[1] if nm == "Tanpa PCA" else k, "Recall": recall_score(yte, pd_), "F1": f1_score(yte, pd_), "PR-AUC": average_precision_score(yte, pr)})
        st.dataframe(pd.DataFrame(rows).set_index("Skenario").style.format({"Recall": "{:.3f}", "F1": "{:.3f}", "PR-AUC": "{:.3f}"}), width="stretch")
        st.caption("Model: Logistic Regression, hanya fitur numerik. PCA di dalam Pipeline sehingga tidak ada kebocoran data.")

elif page == "Modeling & Evaluasi":
    st.header("Modeling & Evaluasi")
    st.markdown("Data dibagi 80:20 (stratified). Seluruh preprocessing (scaling, one-hot) berada di dalam "
                "`Pipeline` dan hanya di-*fit* pada data latih untuk mencegah **data leakage**. "
                "Ketidakseimbangan kelas ditangani dengan `class_weight='balanced'`.")
    models, res, probs, Xte, yte, num, cat = train_all(df)
    st.subheader("Perbandingan model (data uji)")
    st.dataframe(res.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"), width="stretch")
    best = st.selectbox("Pilih model untuk dianalisis", res.index.tolist())
    pr = probs[best]
    thr = st.slider("Threshold klasifikasi", 0.1, 0.9, 0.5, 0.05)
    pred = (pr >= thr).astype(int)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["Aktif", "Churn"], ax=ax, cmap="Blues")
        st.pyplot(fig)
    with c2:
        p, r, _ = precision_recall_curve(yte, pr)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(r, p); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Kurva PR (AP={average_precision_score(yte, pr):.3f})"); st.pyplot(fig)
    st.text(classification_report(yte, pred, target_names=["Aktif", "Churn"]))
    clf = models[best].named_steps["clf"]
    names = models[best].named_steps["pre"].get_feature_names_out()
    imp = getattr(clf, "feature_importances_", None)
    if imp is None and hasattr(clf, "coef_"): imp = np.abs(clf.coef_[0])
    if imp is not None:
        s = pd.Series(imp, index=names).sort_values().tail(12)
        fig, ax = plt.subplots(figsize=(7, 4)); s.plot.barh(ax=ax); ax.set_title("Fitur terpenting")
        st.pyplot(fig)

else:
    st.header("Prediksi Churn Nasabah")
    models, res, probs, Xte, yte, num, cat = train_all(df)
    name = res.index[0]
    st.info(f"Model yang dipakai: **{name}** (PR-AUC tertinggi pada data uji).")
    X = df.drop(columns=["Churn"]); inp = {}
    cols = st.columns(3)
    for i, c in enumerate(X.columns):
        with cols[i % 3]:
            if c in cat: inp[c] = st.selectbox(c, sorted(X[c].unique()))
            elif pd.api.types.is_integer_dtype(X[c]):
                inp[c] = st.number_input(c, int(X[c].min()), int(X[c].max()), int(X[c].median()), step=1)
            else:
                lo, hi, md = float(X[c].min()), float(X[c].max()), float(X[c].median())
                inp[c] = st.number_input(c, lo, hi, md)
    if st.button("Prediksi", type="primary"):
        p = models[name].predict_proba(pd.DataFrame([inp]))[0, 1]
        st.metric("Probabilitas churn", f"{p:.1%}")
        if p >= 0.5: st.error("Risiko tinggi: disarankan program retensi (penawaran, penurunan biaya, kontak proaktif).")
        elif p >= 0.25: st.warning("Risiko sedang: pantau aktivitas transaksi.")
        else: st.success("Risiko rendah.")
