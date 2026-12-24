# Time-Series Anomaly Detection

LSTM autoencoder compared with a rolling z-score baseline on two series from the
[Numenta Anomaly Benchmark](https://github.com/numenta/NAB).

## How it works
The model learns to rebuild 48-point windows from the first 15% of each series.
Windows it rebuilds badly are flagged. The threshold is the 99.5th percentile
of training error, so labels are used only for evaluation.

## Results (point-wise, after the training part)
| Series | Method | Precision | Recall | F1 |
|---|---|---|---|---|
| Machine temperature | LSTM autoencoder | 0.71 | 0.25 | 0.37 |
| Machine temperature | Z-score | 0.10 | 0.05 | 0.07 |
| Ambient temperature | LSTM autoencoder | 0.33 | 0.40 | 0.36 |
| Ambient temperature | Z-score | 0.36 | 0.04 | 0.07 |

These are not NAB's official scores. NAB labels wide windows, which lowers point-wise recall.

## Run
    pip install -r requirements.txt
    python -m src.train
    python -m pytest
    uvicorn src.api:app            # open http://127.0.0.1:8000/docs
    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Docker (train first)
    docker build -t ts-anomaly .
    docker run -p 8000:8000 ts-anomaly

## Troubleshooting documents
The pages in `docs/` are synthetic, AI-written examples for testing retrieval.
They are not real maintenance guidance.
