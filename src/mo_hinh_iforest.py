# src/mo_hinh_iforest.py
# -*- coding: utf-8 -*-
import numpy as np
from sklearn.ensemble import IsolationForest

def chay_iforest(X, n_estimators=100, contamination=0.01, random_state: int = 42):
    if X is None or getattr(X, "shape", (0,))[0] == 0:
        return None, np.array([], dtype=int)
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=random_state, n_jobs=-1)
    model.fit(X)
    # predict: 1 = normal, -1 = anomaly
    labels = model.predict(X)
    return model, labels
