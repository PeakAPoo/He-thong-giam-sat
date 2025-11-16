# src/mo_hinh_dbscan.py
# -*- coding: utf-8 -*-
import numpy as np
from sklearn.cluster import DBSCAN

def chay_dbscan(X, eps: float = 0.5, min_samples: int = 10, metric: str = 'euclidean'):
    """
    Run DBSCAN. Warning: DBSCAN is O(n^2) in memory for large n.
    Use on sampled data (n < ~50k) to avoid OOM.
    """
    if X is None or getattr(X, "shape", (0,))[0] == 0:
        return None, np.array([], dtype=int)
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1)
    labels = model.fit_predict(X)
    return model, labels
