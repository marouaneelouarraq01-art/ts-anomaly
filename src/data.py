"""Download and prepare series from the Numenta Anomaly Benchmark (NAB)."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/numenta/NAB/master/"
SERIES = {
    "machine_temperature": "realKnownCause/machine_temperature_system_failure.csv",
    "ambient_temperature": "realKnownCause/ambient_temperature_system_failure.csv",
}
DATA_DIR = Path("data")
WINDOW = 48
TRAIN_FRACTION = 0.15


def _download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)


def load_series(name):
    """Return values and 0/1 labels for one series."""
    file = SERIES[name]
    csv_path = DATA_DIR / f"{name}.csv"
    label_path = DATA_DIR / "labels.json"
    _download(BASE + "data/" + file, csv_path)
    _download(BASE + "labels/combined_windows.json", label_path)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    labels = np.zeros(len(df), dtype=int)
    for start, end in json.loads(label_path.read_text())[file]:
        inside = df.timestamp.between(pd.Timestamp(start), pd.Timestamp(end))
        labels[inside.to_numpy()] = 1
    return df.value.to_numpy(dtype=np.float32), labels


def make_windows(values, size=WINDOW):
    """Cut a 1D series into overlapping windows, shape (n, size, 1)."""
    windows = np.lib.stride_tricks.sliding_window_view(values, size)
    return windows[..., None].astype(np.float32).copy()
