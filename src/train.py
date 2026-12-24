"""Train and evaluate. Run with: python -m src.train"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import SERIES, TRAIN_FRACTION, WINDOW, load_series, make_windows
from src.evaluate import metrics, zscore_baseline
from src.model import LSTMAutoencoder, reconstruction_error


def run(name, epochs, lr):
    torch.manual_seed(42)
    values, labels = load_series(name)
    cut = int(len(values) * TRAIN_FRACTION)
    mean, std = float(values[:cut].mean()), float(values[:cut].std())
    scaled = (values - mean) / std

    train = make_windows(scaled[:cut])
    model = LSTMAutoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(torch.from_numpy(train), batch_size=64, shuffle=True)

    with mlflow.start_run(run_name=name):
        mlflow.log_params({"series": name, "epochs": epochs, "lr": lr, "window": WINDOW})
        for epoch in range(epochs):
            model.train()
            total = 0.0
            for x in loader:
                loss = ((model(x) - x) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)
            mlflow.log_metric("train_loss", total / len(train), step=epoch)

        # Thresholds come from the training part only; labels are never used.
        threshold = float(np.quantile(reconstruction_error(model, train), 0.995))
        errors = reconstruction_error(model, make_windows(scaled))
        # Each score belongs to the LAST point of its window.
        scores = np.concatenate([np.zeros(WINDOW - 1), errors])

        results = {
            "lstm": metrics(labels[cut:], scores[cut:], threshold),
            "zscore": metrics(labels[cut:], zscore_baseline(values)[cut:], 3.0),
        }
        for method, result in results.items():
            mlflow.log_metrics({f"{method}_{k}": v for k, v in result.items()})

        out = Path("models") / name
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        config = {"mean": mean, "std": std, "threshold": threshold, "window": WINDOW}
        (out / "config.json").write_text(json.dumps(config, indent=2))
        mlflow.log_artifacts(str(out))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.005)
    args = parser.parse_args()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("anomaly-detection")
    all_results = {n: run(n, args.epochs, args.lr) for n in SERIES}
    Path("results.json").write_text(json.dumps(all_results, indent=2))
    print(json.dumps(all_results, indent=2))
