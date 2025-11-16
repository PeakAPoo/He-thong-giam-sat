# src/mo_hinh_kmeans.py
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans, KMeans

def chay_kmeans(X, n_clusters=3, use_minibatch: bool = True, batch_size: int = 1024, random_state: int = 42):
    """
    Return (model, labels)
    Use MiniBatchKMeans for large datasets.
    """
    if X is None or getattr(X, "shape", (0,))[0] == 0:
        return None, np.array([], dtype=int)

    if use_minibatch:
        model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size, random_state=random_state)
    else:
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    labels = model.fit_predict(X)
    return model, labels

def analyze_kmeans_clusters(km_labels: np.ndarray, labels_true=None):
    """
    km_labels: array-like cluster ids
    labels_true: optional series/array (0=BENIGN,1=ATTACK or strings)
    Returns dict: {'counts': Series, 'anomaly_rate': Series (if labels_true provided)}
    """
    s = pd.Series(km_labels, name='cluster')
    counts = s.value_counts().sort_index()
    res = {'counts': counts}
    if labels_true is not None:
        lab = pd.Series(labels_true).reset_index(drop=True)
        try:
            # if numeric, keep
            lab_num = lab.astype(float)
        except Exception:
            lab_num = lab.astype(str).str.strip().str.upper().apply(lambda x: 0 if x == 'BENIGN' else 1)
        df_tmp = pd.DataFrame({'cluster': km_labels, 'y': lab_num})
        anomaly_rate = df_tmp.groupby('cluster')['y'].mean().sort_index()
        res['anomaly_rate'] = anomaly_rate
    return res
