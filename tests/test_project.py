import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api import app
from src.data import make_windows
from src.evaluate import metrics, zscore_baseline
from src.model import LSTMAutoencoder

client = TestClient(app)


def test_windows_shape():
    assert make_windows(np.arange(100.0)).shape == (53, 48, 1)


def test_model_keeps_shape():
    x = torch.zeros(4, 48, 1)
    assert LSTMAutoencoder()(x).shape == x.shape


def test_baseline_finds_spike():
    values = np.sin(np.arange(600) / 10)
    values[500] = 20
    assert zscore_baseline(values)[500] > 3


def test_perfect_metrics():
    labels = np.array([0, 0, 1, 1])
    assert metrics(labels, labels.astype(float), 0.5)["f1"] == 1.0


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_wrong_length_rejected():
    assert client.post("/predict", json={"values": [1.0, 2.0]}).status_code == 422
