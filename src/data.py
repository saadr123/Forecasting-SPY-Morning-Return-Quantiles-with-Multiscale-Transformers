"""Loading the saved dataset and converting predictions back to returns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PARTITIONS = ("train", "validation", "test")

REQUIRED_FILES = (
    "manifest.json",
    "normalization.npz",
    "train.npz",
    "train_metadata.parquet",
    "validation.npz",
    "validation_metadata.parquet",
    "test.npz",
    "test_metadata.parquet",
)


@dataclass
class Partition:
    """One split of the dataset, with normalized and raw views."""

    name: str
    X: np.ndarray            # normalized inputs, (n, 30, 18)
    y: np.ndarray            # normalized targets, (n, 3)
    X_raw: np.ndarray        # inputs in original feature units
    y_return_pct: np.ndarray  # targets as percentage returns
    metadata: pd.DataFrame

    def __len__(self) -> int:
        return len(self.X)


class Dataset:
    """The saved dataset, its manifest and its normalization statistics.

    The notebook keeps these as module-level globals. Holding them on one
    object lets the scripts pass them around explicitly instead.
    """

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir)

        missing = [
            name
            for name in REQUIRED_FILES
            if not (self.dataset_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing dataset files in "
                f"{self.dataset_dir}:\n  " + "\n  ".join(missing)
            )

        with (self.dataset_dir / "manifest.json").open(encoding="utf-8") as fh:
            self.settings = json.load(fh)

        with np.load(
            self.dataset_dir / "normalization.npz", allow_pickle=False
        ) as saved:
            self.normalization = {name: saved[name] for name in saved.files}

        self.feature_columns = self.normalization["feature_columns"].tolist()
        self.target_columns = self.normalization["target_columns"].tolist()

        if self.feature_columns != self.settings["feature_columns"]:
            raise ValueError("Feature order disagrees with the manifest.")
        if self.target_columns != self.settings["target_columns"]:
            raise ValueError("Target order disagrees with the manifest.")

        self.quantiles = np.array(self.settings["prediction_quantiles"])
        self.horizons = self.settings["horizons_minutes"]
        self.input_minutes = self.settings["input_minutes"]

    @property
    def version(self) -> str:
        return self.dataset_dir.name

    @property
    def n_features(self) -> int:
        return len(self.feature_columns)

    def load(self, partition: str) -> Partition:
        """Read one partition. Test is normally read once, at the very end."""
        if partition not in PARTITIONS:
            raise ValueError(f"Unknown partition: {partition}")

        with np.load(
            self.dataset_dir / f"{partition}.npz", allow_pickle=False
        ) as saved:
            arrays = {name: saved[name] for name in saved.files}

        metadata = pd.read_parquet(
            self.dataset_dir / f"{partition}_metadata.parquet"
        )

        return Partition(
            name=partition,
            X=arrays["X"],
            y=arrays["y"],
            X_raw=arrays["X_raw"],
            y_return_pct=arrays["y_return_pct"],
            metadata=metadata,
        )

    def from_normalized(self, pred_norm: np.ndarray) -> np.ndarray:
        """Turn normalized model output back into percentage returns."""
        scale = np.asarray(self.normalization["target_scale"]).reshape(1, 3, 1)
        mean = np.asarray(self.normalization["target_mean"]).reshape(1, 3, 1)
        return pred_norm * scale + mean


def minutes_into_session(metadata: pd.DataFrame) -> np.ndarray:
    """Minutes between the 9:30 open and the start of each input window."""
    start = pd.to_datetime(metadata["input_start"], utc=True)
    start = start.dt.tz_convert("America/New_York")
    return (start.dt.hour * 60 + start.dt.minute - 9 * 60 - 30).to_numpy()


def day_order(metadata: pd.DataFrame) -> np.ndarray:
    """Index that puts rows in calendar order.

    The block bootstrap resamples contiguous runs of days, so the daily
    losses have to be in date order before blocks are drawn.
    """
    return np.argsort(pd.to_datetime(metadata["trading_date"]).to_numpy())
