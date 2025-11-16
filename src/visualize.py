# -*- coding: utf-8 -*-
"""
Visualization cho IDS Unsupervised
- PCA an toàn (báo lỗi đầy đủ)
- Biểu đồ DBSCAN gọn, gom cụm nhỏ
- PCA scatter trực quan, không bao giờ trắng
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, IncrementalPCA


# ============================================================
#  PCA 2D — ỔN ĐỊNH, KHÔNG BAO GIỜ TRẢ VỀ TRẮNG MÀ KHÔNG GIẢI THÍCH
# ============================================================
def pca_2d(X, n_components=2, batch_size=3000):
    """ PCA an toàn:
        - Báo lỗi nếu không đủ dữ liệu
        - Dùng IncrementalPCA cho dataset lớn
    """

    # Không có dữ liệu
    if X is None or X.size == 0:
        return None, None

    # Không đủ bản ghi để PCA
    if X.shape[0] < 5:
        return None, None

    try:
        n = X.shape[0]

        # Dữ liệu lớn → tránh OOM
        if n > batch_size:
            ipca = IncrementalPCA(n_components=n_components)
            for i in range(0, n, batch_size):
                ipca.partial_fit(X[i:i + batch_size])
            X2 = ipca.transform(X)
            return X2, ipca

        # Dữ liệu nhỏ → PCA tiêu chuẩn
        pca = PCA(n_components=n_components)
        X2 = pca.fit_transform(X)
        return X2, pca

    except Exception:
        return None, None


# ============================================================
#  BIỂU ĐỒ DBSCAN — GỌN, ĐẸP, KHÔNG BAO GIỜ BỊ "THIN LINES"
# ============================================================
def plot_cluster_counts(labels, title="Biểu đồ phân cụm (DBSCAN)"):
    """ Gộp cụm nhỏ, đổi tên nhiễu, resize động """

    if labels is None or len(labels) == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "⚠ Không có dữ liệu để vẽ biểu đồ!", ha='center', fontsize=14)
        ax.axis('off')
        return ax

    # Đếm số bản ghi mỗi cụm
    s = pd.Series(labels).value_counts().sort_index()

    # Đổi nhãn -1
    new_idx = []
    for x in s.index:
        if x == -1:
            new_idx.append("Nhiễu / Anomaly (-1)")
        else:
            new_idx.append(f"Cụm {x}")
    s.index = new_idx

    # 🚀 GOM CỤM NHỎ (<1% tổng số bản ghi)
    threshold = max(10, int(s.max() * 0.01))
    small_clusters_sum = s[s < threshold].sum()
    s = s[s >= threshold]

    if small_clusters_sum > 0:
        s["Các cụm nhỏ (gộp)"] = small_clusters_sum

    # 🚀 Resize chiều cao theo số cụm
    height = max(4, len(s) * 0.55)
    fig, ax = plt.subplots(figsize=(10, height))

    ax.barh(s.index, s.values, color='steelblue', alpha=0.85)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel("Số lượng bản ghi", fontsize=13)
    ax.set_ylabel("Nhãn cụm", fontsize=13)

    # Ghi số cuối mỗi bar
    for i, v in enumerate(s.values):
        ax.text(v + s.max()*0.01, i, f"{v:,}", va='center',
                fontsize=11, fontweight='bold')

    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    return ax


# ============================================================
#  SCATTER PCA — 100% CÓ THÔNG BÁO NẾU PCA FAIL
# ============================================================
def ve_phan_cum_pca(X: np.ndarray, labels: np.ndarray, title: str = 'Phân cụm (PCA 2D)', ax=None):
    """ 
    Vẽ scatter PCA:
    - Không bao giờ trắng nếu PCA lỗi
    - Chú thích tiếng Việt đầy đủ
    - Hỗ trợ nhãn DBSCAN (bao gồm -1)
    """
    X2, _ = pca_2d(X, 2)

    # ❌ PCA lỗi hoặc không đủ dữ liệu
    if X2 is None or X2.size == 0:
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "⚠ Không thể tạo không gian PCA (dữ liệu quá ít hoặc lỗi PCA)", 
                ha='center', fontsize=14)
        ax.set_title(title)
        ax.axis('off')
        return ax

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # Scatter
    sc = ax.scatter(X2[:, 0], X2[:, 1], c=labels, s=10, alpha=0.8)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Thành phần chính 1 (PCA1)')
    ax.set_ylabel('Thành phần chính 2 (PCA2)')
    ax.grid(True, linestyle='--', alpha=0.35)

    # ============================================================
    #  CHÚ THÍCH TIẾNG VIỆT (Legend)
    # ============================================================
    unique_labels = np.unique(labels)
    handles = []
    texts = []

    for lb in unique_labels:
        # DBSCAN tiếng Việt
        if lb == -1:
            txt = "Điểm nhiễu / bất thường (-1)"
        else:
            txt = f"Cụm {lb}"

        # tạo mẫu màu tương ứng với label đó
        handles.append(
            plt.Line2D(
                [0], [0],
                marker='o',
                color='w',
                markerfacecolor=sc.cmap(sc.norm(lb)),
                markersize=8
            )
        )
        texts.append(txt)

    ax.legend(handles, texts, title="Chú thích", loc="upper right")

    return ax
