"""The 13 window summaries the two simple baselines are given.

Each one collapses the 30 x 18 input to a single number, either by taking
the last bar's value or by averaging or summing down the window. This is
the whole of what linear quantile regression and LightGBM see, which is
what makes them a fair test of how much the minute sequence adds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SUMMARY_COLUMNS = [
    "window_return",
    "momentum_5m",
    "momentum_15m",
    "volatility_5m",
    "volatility_30m",
    "avg_candle_range",
    "avg_log_volume",
    "avg_relative_volume",
    "overnight_gap",
    "range_position",
    "vwap_deviation",
    "time_sin",
    "time_cos",
]


def summarize(X_raw: np.ndarray, feature_columns: list[str]) -> pd.DataFrame:
    """Reduce raw windows to the 13 summary features, in a fixed order."""
    col = {name: i for i, name in enumerate(feature_columns)}
    last = X_raw[:, -1, :]

    frame = pd.DataFrame({
        "window_return": X_raw[:, :, col["log_return_1m"]].sum(axis=1),
        "momentum_5m": last[:, col["momentum_5m"]],
        "momentum_15m": last[:, col["momentum_15m"]],
        "volatility_5m": last[:, col["volatility_5m"]],
        "volatility_30m": last[:, col["volatility_30m"]],
        "avg_candle_range": X_raw[:, :, col["candle_range"]].mean(axis=1),
        "avg_log_volume": X_raw[:, :, col["log_volume"]].mean(axis=1),
        "avg_relative_volume": (
            X_raw[:, :, col["relative_volume_20d"]].mean(axis=1)
        ),
        "overnight_gap": last[:, col["overnight_gap"]],
        "range_position": last[:, col["session_range_position"]],
        "vwap_deviation": last[:, col["vwap_deviation"]],
        "time_sin": last[:, col["time_sin"]],
        "time_cos": last[:, col["time_cos"]],
    })

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Summary features contain non-finite values.")

    return frame[SUMMARY_COLUMNS]
