# Prediksi Churn Nasabah Bank (UAS Machine Learning)

Aplikasi Streamlit: EDA 10 masalah kritis, PCA, modeling (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting),
evaluasi (Recall, F1, PR-AUC), dan prediksi. Dataset: Bank Customer Churn Prediction (Kaggle).

## Menjalankan lokal
    pip install -r requirements.txt
    streamlit run app.py

Letakkan `Bank_Customer_Churn_Prediction.csv` di folder `data/` (atau unggah lewat sidebar).

## Deploy (Streamlit Community Cloud)
1. Unggah seluruh isi folder ini ke repositori GitHub publik (termasuk `data/Bank_Customer_Churn_Prediction.csv`).
2. Buka share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repositori, branch `main`, main file `app.py`, lalu **Deploy**.
