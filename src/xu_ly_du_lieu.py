# src/xu_ly_du_lieu.py
# -*- coding: utf-8 -*-
from typing import List, Optional, Tuple
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def find_csv_files(data_dir: str = "data") -> List[str]:
    if not os.path.exists(data_dir):
        return []
    files = []
    for fn in sorted(os.listdir(data_dir)):
        if fn.lower().endswith('.csv') and ('pcap' in fn.lower() or 'iscx' in fn.lower()):
            files.append(os.path.join(data_dir, fn))
    if not files:
        for fn in sorted(os.listdir(data_dir)):
            if fn.lower().endswith('.csv'):
                files.append(os.path.join(data_dir, fn))
    return files

def read_csv_by_chunk(filepath: str, sample_frac: Optional[float] = None,
                      max_rows: Optional[int] = None, chunksize: int = 100000) -> pd.DataFrame:
    """
    Read large CSV by chunk. If sample_frac <1, sample per chunk.
    max_rows: stop after reading this many rows per file.
    """
    parts = []
    total = 0
    try:
        for chunk in pd.read_csv(filepath, chunksize=chunksize, low_memory=False):
            # normalize column names
            chunk.columns = [c.strip() for c in chunk.columns]
            if sample_frac is not None and 0 < sample_frac < 1:
                if len(chunk) > 0:
                    chunk = chunk.sample(frac=sample_frac, random_state=42)
            parts.append(chunk)
            total += len(chunk)
            if max_rows is not None and total >= max_rows:
                break
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception:
        # fallback: try reading a limited number of rows
        df = pd.read_csv(filepath, nrows=max_rows if max_rows is not None else None, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        if sample_frac is not None and 0 < sample_frac < 1:
            df = df.sample(frac=sample_frac, random_state=42)
        return df

    if not parts:
        return pd.DataFrame()
    df_all = pd.concat(parts, ignore_index=True)
    return df_all

def load_and_concat(files: List[str], sample_frac: Optional[float] = None,
                    max_rows_per_file: Optional[int] = None) -> pd.DataFrame:
    frames = []
    for f in files:
        df = read_csv_by_chunk(f, sample_frac=sample_frac, max_rows=max_rows_per_file)
        if df is None or df.empty:
            continue
        df['_source_file'] = os.path.basename(f)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames, ignore_index=True)
    return df_all

def preprocess(df: pd.DataFrame, selected_features: Optional[List[str]] = None,
               drop_label: bool = True, do_scale: bool = True) -> Tuple[np.ndarray, pd.DataFrame, Optional[pd.Series]]:
    """
    - Extract numeric features (or use selected_features)
    - Replace inf, fill NA by median
    - Convert to float32 to lower memory
    - Scale via StandardScaler (if do_scale)
    Returns: X (np.ndarray scaled), df_numeric (pandas), labels (Series or None)
    """
    if df is None or df.empty:
        return np.empty((0, 0)), pd.DataFrame(), None

    df_proc = df.copy()
    labels = None
    if 'Label' in df_proc.columns:
        labels = df_proc['Label'].astype(str).reset_index(drop=True)
        if drop_label:
            df_proc = df_proc.drop(columns=['Label'], errors='ignore')

    if selected_features:
        cols = [c for c in selected_features if c in df_proc.columns]
        df_num = df_proc[cols].copy()
    else:
        df_num = df_proc.select_dtypes(include=[np.number]).copy()

    if df_num.shape[1] == 0:
        # try convert some columns to numeric (if numeric columns stored as object)
        for c in df_proc.columns:
            if c.lower() in ['flow duration', 'total fwd packets'] or df_proc[c].dtype == object:
                try:
                    df_proc[c] = pd.to_numeric(df_proc[c], errors='coerce')
                except Exception:
                    pass
        df_num = df_proc.select_dtypes(include=[np.number]).copy()

    if df_num.shape[1] == 0:
        raise ValueError("Không tìm thấy cột numeric để xử lý. Kiểm tra định dạng CSV.")

    df_num = df_num.replace([np.inf, -np.inf], np.nan)
    med = df_num.median()
    df_num = df_num.fillna(med)
    df_num = df_num.dropna(axis=1, how='all')

    # convert to float32 to save memory
    for c in df_num.columns:
        try:
            df_num[c] = pd.to_numeric(df_num[c], errors='coerce').astype('float32')
        except Exception:
            pass
    df_num = df_num.fillna(0)

    X = df_num.values
    if do_scale and X.size:
        scaler = StandardScaler()
        X = scaler.fit_transform(X.astype('float32'))
    return X, df_num, labels
