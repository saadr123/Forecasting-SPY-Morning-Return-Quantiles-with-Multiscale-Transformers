"""Scoring rules and the significance test.

Pinball loss is the headline number. Coverage, interval width and median
absolute error sit beside it because one average cannot say whether a
forecast failed at its centre or at its edges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The comparisons we report. The fifth is the one the research question
# turns on; the rest place each model against the baseline or against its
# nearest rival.
PAIRS = [
    ("standard transformer", "time of day quantiles"),
    ("multiscale transformer", "time of day quantiles"),
    ("linear quantile regression", "time of day quantiles"),
    ("LightGBM", "time of day quantiles"),
    ("multiscale transformer", "standard transformer"),
    ("standard transformer", "LightGBM"),
    ("multiscale transformer", "LightGBM"),
    ("standard transformer", "linear quantile regression"),
]


def pinball_loss(
    pred: np.ndarray, y: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    """Per-cell quantile loss, shape (days, horizons, quantiles).

    The asymmetry is what makes the rule proper: a prediction is only
    optimal when it sits at the quantile it was asked for.
    """
    err = y[:, :, None] - pred
    return np.maximum(quantiles * err, (quantiles - 1) * err)


def score(
    pred: np.ndarray,
    y: np.ndarray,
    name: str,
    quantiles: np.ndarray,
    horizons: list[int],
) -> dict:
    """One row of the results table for a single model."""
    loss = pinball_loss(pred, y, quantiles)
    inside = (y >= pred[:, :, 0]) & (y <= pred[:, :, 2])

    out = {"model": name, "pinball": loss.mean()}
    for i, h in enumerate(horizons):
        out[f"pinball_{h}m"] = loss[:, i].mean()
    out["median_mae"] = np.abs(y - pred[:, :, 1]).mean()
    out["coverage_80"] = inside.mean()
    out["width"] = (pred[:, :, 2] - pred[:, :, 0]).mean()
    return out


def daily_loss(
    pred: np.ndarray,
    y: np.ndarray,
    quantiles: np.ndarray,
    order: np.ndarray,
) -> np.ndarray:
    """One loss number per day, in calendar order."""
    return pinball_loss(pred, y, quantiles).mean(axis=(1, 2))[order]


def block_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    block: int = 5,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the mean daily difference in loss, keeping days together.

    Volatility clusters, so daily losses are not independent. Resampling
    single days would treat correlated observations as independent and
    give intervals that are too narrow. Blocks of five span a trading
    week, which is the scale the dependence operates on.

    Returns the mean difference and the 2.5th and 97.5th percentiles of
    the bootstrap distribution. Negative favours ``a``.
    """
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)

    boot_means = []
    for _ in range(n_boot):
        resampled: list[float] = []
        while len(resampled) < n:
            start = rng.integers(0, n - block + 1)
            resampled.extend(diff[start:start + block])
        boot_means.append(np.mean(resampled[:n]))

    low = np.percentile(boot_means, 2.5)
    high = np.percentile(boot_means, 97.5)
    return diff.mean(), low, high


def bootstrap_table(
    losses: dict[str, np.ndarray],
    pairs: list[tuple[str, str]] = None,
    **kwargs,
) -> pd.DataFrame:
    """Run every comparison and flag the ones whose interval excludes zero."""
    pairs = PAIRS if pairs is None else pairs

    rows = []
    for model_a, model_b in pairs:
        mean_diff, low, high = block_bootstrap_diff(
            losses[model_a], losses[model_b], **kwargs
        )
        rows.append({
            "A": model_a,
            "B": model_b,
            "mean_diff (A-B)": mean_diff,
            "ci_low": low,
            "ci_high": high,
            "clear_difference": bool((low > 0) or (high < 0)),
        })

    return pd.DataFrame(rows)
