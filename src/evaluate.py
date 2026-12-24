import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def zscore_baseline(values, window=288):
    """Distance from the recent (past-only) average, in standard deviations."""
    past = pd.Series(values).shift(1).rolling(window, min_periods=window)
    z = (values - past.mean()) / (past.std() + 1e-8)
    return z.abs().fillna(0).to_numpy()


def metrics(labels, scores, threshold):
    pred = (scores > threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1),
            "average_precision": float(average_precision_score(labels, scores))}
