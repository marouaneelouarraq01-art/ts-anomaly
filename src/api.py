"""Serve the trained model. Run with: uvicorn src.api:app"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import LSTMAutoencoder, reconstruction_error

app = FastAPI(title="Time-Series Anomaly Detection")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/machine_temperature"))


class Window(BaseModel):
    values: list[float] = Field(..., min_length=48, max_length=48)


@lru_cache
def load_model():
    if not (MODEL_DIR / "model.pt").exists():
        raise HTTPException(503, "No model found. Run: python -m src.train")
    config = json.loads((MODEL_DIR / "config.json").read_text())
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(MODEL_DIR / "model.pt", weights_only=True))
    return model, config


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(window: Window):
    model, config = load_model()
    x = (np.array(window.values, dtype=np.float32) - config["mean"]) / config["std"]
    score = float(reconstruction_error(model, x.reshape(1, -1, 1))[0])
    return {"score": score, "threshold": config["threshold"],
            "is_anomaly": score > config["threshold"]}
