import numpy as np
import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    """Compress a window to a small vector, then rebuild it."""

    def __init__(self, hidden=32, latent=8):
        super().__init__()
        self.encoder = nn.LSTM(1, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        repeated = z.unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def reconstruction_error(model, windows, batch_size=512):
    """Mean squared error per window. High error means unusual."""
    model.eval()
    errors = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            x = torch.from_numpy(windows[i:i + batch_size])
            errors.append(((model(x) - x) ** 2).mean(dim=(1, 2)).numpy())
    return np.concatenate(errors)
