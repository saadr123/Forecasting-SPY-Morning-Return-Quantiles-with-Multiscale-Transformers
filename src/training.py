"""Training loop for the two Transformers.

Both models get an identical budget: same optimizer, learning rate,
weight decay, batch size, epoch cap and early-stopping rule, over the
same examples in the same order. Any difference in their scores has to
come from the architecture, which is the point of the experiment.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 40
PATIENCE = 6


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pinball_torch(
    pred: torch.Tensor, y: torch.Tensor, q_t: torch.Tensor
) -> torch.Tensor:
    """Quantile loss on normalized targets, averaged over the batch."""
    err = y.unsqueeze(-1) - pred
    return torch.maximum(q_t * err, (q_t - 1) * err).mean()


class Trainer:
    """Holds the tensors the loop needs so the loop itself stays short."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        quantiles: np.ndarray,
        device: torch.device,
        batch_size: int = BATCH_SIZE,
    ):
        self.device = device
        self.q_t = torch.tensor(
            quantiles, dtype=torch.float32, device=device
        )
        self.train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        self.X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        self.y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    def train(
        self,
        model_class,
        seed: int = 0,
        max_epochs: int = MAX_EPOCHS,
        patience: int = PATIENCE,
        lr: float = LEARNING_RATE,
        wd: float = WEIGHT_DECAY,
        verbose: bool = True,
    ):
        """Train one model and return it restored to its best epoch.

        Early stopping watches validation pinball loss. The weights kept
        are the ones from the best epoch, not the last.
        """
        torch.manual_seed(seed)
        model = model_class().to(self.device)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        best = float("inf")
        best_state = None
        wait = 0

        for epoch in range(max_epochs):
            model.train()
            for bx, by in self.train_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                opt.zero_grad()
                loss = pinball_torch(model(bx), by, self.q_t)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                val_loss = pinball_torch(
                    model(self.X_val_t), self.y_val_t, self.q_t
                ).item()

            if verbose:
                print(f"  epoch {epoch + 1:2d}  val pinball {val_loss:.4f}")

            if val_loss < best:
                best = val_loss
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_state)
        return model


def predict_pct(
    model, X: np.ndarray, device: torch.device, from_normalized
) -> np.ndarray:
    """Run a trained model and convert its output back to percent returns."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    with torch.no_grad():
        raw = model(X_t).cpu().numpy()
    return from_normalized(raw)


def load_checkpoint(model_class, path, device: torch.device):
    """Rebuild a saved model.

    Scoring from checkpoints rather than retraining is what makes a run
    reproducible: GPU training is not deterministic, and repeating it
    moves the reported numbers in the fourth decimal.
    """
    model = model_class().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
