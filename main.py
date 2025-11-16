# main.py
# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

from src.xu_ly_du_lieu import find_csv_files, load_and_concat, preprocess
from src.mo_hinh_kmeans import chay_kmeans, analyze_kmeans_clusters
from src.mo_hinh_dbscan import chay_dbscan
from src.mo_hinh_iforest import chay_iforest
from src.visualize import ve_phan_cum_pca, plot_cluster_counts, pca_2d

st.set_page_config(page_title='IDS Unsupervised', layout='wide', initial_sidebar_state='expanded')

# --- Header ---
st.title("🔎 IDS Unsupervised — KMeans / DBSCAN / IForest")
st.markdown("Ứng dụng demo phát hiện bất thường trên dữ liệu CICIDS (`*.pcap_ISCX.csv`).\n\n**Chú ý**: nếu file rất lớn, hãy giảm `sample frac` hoặc bật swap trên máy.")

# --- Sidebar controls ---
st.sidebar.header("Dữ liệu & Tham số")
DATA_DIR = st.sidebar.text_input("Thư mục chứa CSV", value="data")
available_files = find_csv_files(DATA_DIR)
selected_files = st.sidebar.multiselect("Chọn file CSV", available_files, default=available_files)

sample_frac = st.sidebar.slider("Tỷ lệ lấy mẫu (sample_frac)", min_value=0.001, max_value=1.0, value=0.1, step=0.001,
                                help="Giảm xuống 0.01 nếu RAM yếu. Mặc định 0.1")
max_rows_per_file = st.sidebar.number_input("Giới hạn số dòng / file (0 = không giới hạn)", value=0, min_value=0, step=1000)
if max_rows_per_file == 0:
    max_rows_per_file = None

st.sidebar.markdown("---")
st.sidebar.subheader("KMeans")
K = st.sidebar.number_input("Số cụm (k)", min_value=2, max_value=20, value=3)
use_minibatch = st.sidebar.checkbox("Dùng MiniBatchKMeans (tiết kiệm RAM/CPU)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("DBSCAN")
EPS = st.sidebar.number_input("eps", min_value=0.01, max_value=10.0, value=0.5, step=0.01)
MIN_SAMPLES = st.sidebar.number_input("min_samples", min_value=1, max_value=500, value=10)

st.sidebar.markdown("---")
st.sidebar.subheader("IsolationForest (tùy chọn)")
use_iforest = st.sidebar.checkbox("Chạy IsolationForest", value=False)
if use_iforest:
    contamination = st.sidebar.slider("contamination (IForest)", 0.001, 0.5, 0.01, step=0.001)

run_btn = st.sidebar.button("Chạy phân cụm")

# --- Helpers: caching load/processing to avoid reload on interactions ---
@st.cache_data(show_spinner=False)
def cached_load(files_tuple, sample_frac_local, max_rows_local):
    files_list = list(files_tuple) if files_tuple else []
    return load_and_concat(files_list, sample_frac=sample_frac_local, max_rows_per_file=max_rows_local)

@st.cache_data(show_spinner=False)
def cached_preprocess(df_serialized, selected_features_tuple):
    # df_serialized is a DataFrame passed directly (caching will serialize)
    return preprocess(df_serialized, selected_features=list(selected_features_tuple) if selected_features_tuple else None,
                      drop_label=True, do_scale=True)

# --- Load data ---
if not selected_files:
    st.warning("Chưa chọn file CSV. Hãy chọn file trong sidebar (thư mục data/).")
    st.stop()

try:
    df = cached_load(tuple(selected_files), float(sample_frac), max_rows_per_file)
except Exception as e:
    st.error(f"Lỗi load file: {e}")
    st.stop()

if df is None or df.empty:
    st.info("Không có dữ liệu sau khi load. Kiểm tra file hoặc sample frac.")
    st.stop()

# --- Data info card layout ---
st.subheader("Thông tin dữ liệu")
c1, c2, c3 = st.columns([1,1,2])
with c1:
    st.metric("Bản ghi (tổng)", f"{df.shape[0]:,}")
    st.write("File nguồn (top):")
    st.write(df["_source_file"].value_counts().head(10))
with c2:
    st.metric("Số cột", f"{df.shape[1]}")
    numeric_cols_count = df.select_dtypes(include=[np.number]).shape[1]
    st.metric("Cột numeric", f"{numeric_cols_count}")
with c3:
    if st.checkbox("Hiển thị preview (200 hàng)"):
        st.dataframe(df.head(200))

# --- Feature selection ---
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("Không tìm thấy cột numeric trong dữ liệu. Kiểm tra CSV.")
    st.stop()

selected_features = st.multiselect("Chọn features numeric (mặc định: tất cả)", numeric_cols, default=numeric_cols)

# --- Run pipeline ---
if run_btn:
    # Preprocess (cached)
    with st.spinner("Tiền xử lý dữ liệu..."):
        try:
            X, df_numeric, labels = cached_preprocess(df, tuple(selected_features))
        except Exception as e:
            st.error(f"Lỗi tiền xử lý: {e}")
            st.stop()

    if X is None or X.size == 0:
        st.error("Không có dữ liệu numeric để xử lý.")
        st.stop()

    # Quick checks and warnings
    if X.shape[0] > 300000:
        st.warning("Dữ liệu >300k bản ghi: tiến hành phân cụm trên mẫu / giảm sample_frac để tránh OOM. Bạn có thể tiếp tục nhưng có thể rất chậm.")

    # PCA 2D (incremental)
    with st.spinner("Tính PCA cho trực quan..."):
        try:
            X2, _ = pca_2d(X, n_components=2)
        except Exception:
            X2 = None

    # Run KMeans
    st.subheader("KMeans")
    try:
        km_model, km_labels = chay_kmeans(X, n_clusters=int(K), use_minibatch=bool(use_minibatch))
        ax_k = plot_cluster_counts(km_labels, title="KMeans cluster counts")
        st.pyplot(ax_k.figure)
    except Exception as e:
        st.error(f"Lỗi KMeans: {e}")
        km_model, km_labels = None, np.array([], dtype=int)

    # Run DBSCAN (warning if large)
    st.subheader("DBSCAN")
    try:
        if X.shape[0] > 50000:
            st.warning("DBSCAN trên >50k bản ghi có thể rất chậm/tiêu tốn RAM. Hãy giảm sample_frac.")
        db_model, db_labels = chay_dbscan(X, eps=float(EPS), min_samples=int(MIN_SAMPLES))
        ax_db = plot_cluster_counts(db_labels, title="DBSCAN label counts (-1 = noise)")
        st.pyplot(ax_db.figure)
    except Exception as e:
        st.error(f"Lỗi DBSCAN: {e}")
        db_model, db_labels = None, np.array([], dtype=int)

    # Optional IsolationForest
    if use_iforest:
        st.subheader("IsolationForest")
        try:
            if_model, if_labels = chay_iforest(X, contamination=float(contamination))
            ax_if = plot_cluster_counts(if_labels, title="IsolationForest labels (-1 anomaly, 1 normal)")
            st.pyplot(ax_if.figure)
        except Exception as e:
            st.error(f"Lỗi IsolationForest: {e}")
            if_model, if_labels = None, np.array([], dtype=int)

    # PCA scatter visualizations
    st.subheader("PCA Visualization (2D)")
    try:
        fig, axs = plt.subplots(1, 2, figsize=(14, 6))
        _ = ve_phan_cum_pca(X, km_labels if km_labels.size else np.zeros(X.shape[0]), title="KMeans (PCA)", ax=axs[0])
        _ = ve_phan_cum_pca(X, db_labels if db_labels.size else np.zeros(X.shape[0]), title="DBSCAN (PCA)", ax=axs[1])
        st.pyplot(fig)
    except Exception as e:
        st.info(f"Không thể vẽ PCA scatter: {e}")

    # If original Label exists, evaluate
    if 'Label' in df.columns:
        st.subheader("Đánh giá so với Label gốc (nếu có)")
        y_true = df['Label'].apply(lambda x: 0 if str(x).strip().upper() == 'BENIGN' else 1).values
        try:
            from sklearn.metrics import classification_report
            y_pred_db = (db_labels == -1).astype(int) if db_labels is not None else np.zeros_like(y_true)
            report_db = classification_report(y_true, y_pred_db, output_dict=True)
            st.dataframe(pd.DataFrame(report_db).transpose())
        except Exception as e:
            st.error(f"Lỗi đánh giá: {e}")

        try:
            km_stats = analyze_kmeans_clusters(km_labels, pd.Series(y_true))
            if 'anomaly_rate' in km_stats:
                st.write("Tỷ lệ bất thường trong mỗi cụm (kmeans):")
                st.dataframe(km_stats['anomaly_rate'].to_frame('anomaly_rate'))
        except Exception as e:
            st.error(f"Lỗi phân tích KMeans: {e}")

    # Show anomalies from DBSCAN
    st.subheader("Danh sách bản ghi DBSCAN = -1 (anomaly)")
    try:
        idx_anom = np.where(db_labels == -1)[0] if db_labels is not None else []
        if len(idx_anom) == 0:
            st.write("Không tìm thấy anomaly theo DBSCAN với tham số hiện tại.")
        else:
            df_anom = df.reset_index(drop=True).loc[idx_anom]
            st.dataframe(df_anom.head(1000))
            csv = df_anom.to_csv(index=False)
            st.download_button("Tải anomalies (CSV)", data=csv, file_name="anomalies_dbscan.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Lỗi xuất anomalies: {e}")

    st.success("Hoàn tất pipeline.")
else:
    st.info("Nhấn 'Chạy phân cụm' trên sidebar để bắt đầu.")
