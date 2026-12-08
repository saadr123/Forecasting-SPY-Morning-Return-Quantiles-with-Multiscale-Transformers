#!/usr/bin/env python3
"""Score every model and write the tables and figures in results/.

The Transformers are read from saved checkpoints rather than retrained.
That is deliberate: GPU training is not deterministic, so retraining
moves the reported numbers in the fourth decimal and the repository stops
agreeing with the paper. Run scripts/train.py first if the checkpoints
are missing.

    python scripts/evaluate.py --dataset-dir path/to/spy_quantiles_... \
                               --checkpoints Demo/DemoPreloadedFiles \
                               --out results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import (                        # noqa: E402
    LightGBMQuantileBaseline,
    LinearQuantileBaseline,
    time_of_day_quantiles,
)
from src.data import Dataset, day_order, minutes_into_session  # noqa: E402
from src.features import summarize                 # noqa: E402
from src.metrics import (                          # noqa: E402
    bootstrap_table,
    daily_loss,
    pinball_loss,
    score,
)
from src.models import MODEL_CLASSES               # noqa: E402
from src.training import get_device, load_checkpoint, predict_pct  # noqa: E402

MODEL_ORDER = [
    "time of day quantiles",
    "linear quantile regression",
    "LightGBM",
    "standard transformer",
    "multiscale transformer",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--checkpoints", default="Demo/DemoPreloadedFiles")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="auto")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


def transformer_predictions(part, data, ckpt_dir, seeds, device):
    """Average each architecture's predictions over its seeds."""
    out = {}
    for name, model_class in MODEL_CLASSES.items():
        per_seed = []
        for seed in seeds:
            path = ckpt_dir / f"{model_class.__name__}_seed{seed}.pt"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} not found. Run scripts/train.py first."
                )
            model = load_checkpoint(model_class, path, device)
            per_seed.append(
                predict_pct(model, part.X, device, data.from_normalized)
            )
        out[name] = (np.mean(per_seed, axis=0), per_seed)
    return out


def results_frame(preds, y_pct, data):
    rows = [
        score(preds[name], y_pct, name, data.quantiles, data.horizons)
        for name in MODEL_ORDER
    ]
    return pd.DataFrame(rows).set_index("model")


def save_figures(preds, y_pct, boot, F_test, metadata, data, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"{stem}.{ext}", dpi=150,
                        bbox_inches="tight")
        plt.close(fig)

    # 1. bootstrap intervals
    labels = boot["A"] + " vs " + boot["B"]
    ypos = np.arange(len(boot))[::-1]
    diff = boot["mean_diff (A-B)"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(diff, ypos,
                xerr=[diff - boot["ci_low"], boot["ci_high"] - diff],
                fmt="o", capsize=3)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_yticks(ypos, labels)
    ax.set_xlabel("mean daily pinball difference (A-B), "
                  "negative means A is better")
    save(fig, "bootstrap_intervals")

    # 2. calibration
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in MODEL_ORDER:
        p = preds[name]
        observed = [(y_pct <= p[:, :, j]).mean() for j in range(3)]
        ax.plot(data.quantiles, observed, marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.set_xlabel("predicted quantile")
    ax.set_ylabel("observed share below")
    ax.legend(fontsize=8)
    save(fig, "calibration")

    # 3. forecast intervals over the first stretch of test mornings
    order = day_order(metadata)
    p = preds["multiscale transformer"][order]
    y = y_pct[order]
    dates = pd.to_datetime(metadata["trading_date"]).to_numpy()[order]
    h, n = 2, 40
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(dates[:n], p[:n, h, 0], p[:n, h, 2], alpha=0.3,
                    label="10th to 90th interval")
    ax.plot(dates[:n], p[:n, h, 1], label="median forecast")
    ax.scatter(dates[:n], y[:n, h], color="black", s=12,
               label="actual return")
    ax.set_ylabel("60-minute return (%)")
    ax.legend()
    save(fig, "forecast_intervals")

    # 4. width against volatility
    mts = preds["multiscale transformer"]
    width = mts[:, 2, 2] - mts[:, 2, 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(F_test["volatility_30m"], width, s=12)
    ax.set_xlabel("30-minute volatility going into 10:00")
    ax.set_ylabel("predicted 60-minute interval width (%)")
    save(fig, "width_vs_volatility")


def main():
    args = parse_args()

    data = Dataset(args.dataset_dir)
    device = get_device(args.device)
    ckpt_dir = Path(args.checkpoints)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset {data.version}")
    print(f"device  {device}")

    train = data.load("train")
    validation = data.load("validation")

    F_train = summarize(train.X_raw, data.feature_columns)
    F_val = summarize(validation.X_raw, data.feature_columns)
    train_slot = minutes_into_session(train.metadata)

    # ---------- fit the baselines on training data ----------
    print("fitting baselines")
    linear = LinearQuantileBaseline(data.quantiles).fit(
        F_train, train.y_return_pct
    )
    lgbm = LightGBMQuantileBaseline(data.quantiles).fit(
        F_train, train.y_return_pct, F_val, validation.y_return_pct
    )

    # ---------- validation ----------
    val_preds = {
        "time of day quantiles": time_of_day_quantiles(
            train.y_return_pct, train_slot,
            minutes_into_session(validation.metadata), data.quantiles,
        ),
        "linear quantile regression": linear.predict(F_val),
        "LightGBM": lgbm.predict(F_val),
    }
    val_tf = transformer_predictions(
        validation, data, ckpt_dir, args.seeds, device
    )
    for name, (ensemble, _) in val_tf.items():
        val_preds[name] = ensemble

    validation_results = results_frame(
        val_preds, validation.y_return_pct, data
    )
    validation_results.round(4).to_csv(out_dir / "validation_results.csv")
    print("\nvalidation\n", validation_results.round(4))

    # per-seed table: how much does the random draw move a single model?
    seed_rows = []
    for name, (_, per_seed) in val_tf.items():
        for seed, pred in zip(args.seeds, per_seed):
            row = score(pred, validation.y_return_pct, name,
                        data.quantiles, data.horizons)
            row["seed"] = seed
            seed_rows.append(row)
    seed_table = pd.DataFrame(seed_rows)
    seed_table.round(4).to_csv(
        out_dir / "validation_seed_table.csv", index=False
    )
    seed_summary = seed_table.groupby("model")[
        ["pinball", "median_mae", "coverage_80", "width"]
    ].agg(["mean", "std"])
    seed_summary.round(4).to_csv(out_dir / "validation_seed_summary.csv")
    print("\nseed spread\n", seed_summary.round(4))

    # ---------- test ----------
    print("\nloading test partition")
    test = data.load("test")
    F_test = summarize(test.X_raw, data.feature_columns)

    test_preds = {
        "time of day quantiles": time_of_day_quantiles(
            train.y_return_pct, train_slot,
            minutes_into_session(test.metadata), data.quantiles,
        ),
        "linear quantile regression": linear.predict(F_test),
        "LightGBM": lgbm.predict(F_test),
    }
    test_tf = transformer_predictions(
        test, data, ckpt_dir, args.seeds, device
    )
    for name, (ensemble, _) in test_tf.items():
        test_preds[name] = ensemble

    test_results = results_frame(test_preds, test.y_return_pct, data)
    test_results.round(4).to_csv(out_dir / "test_results.csv")
    print("\ntest\n", test_results.round(4))

    # ---------- significance ----------
    order = day_order(test.metadata)
    losses = {
        name: daily_loss(p, test.y_return_pct, data.quantiles, order)
        for name, p in test_preds.items()
    }
    boot = bootstrap_table(losses, n_boot=args.n_boot)
    boot.round(4).to_csv(out_dir / "test_bootstrap.csv", index=False)
    print("\nbootstrap\n", boot.round(4))

    # ---------- where the loss sits ----------
    rows = []
    for name in MODEL_ORDER:
        loss = pinball_loss(test_preds[name], test.y_return_pct,
                            data.quantiles)
        rows.append({
            "model": name,
            "q10": loss[:, :, 0].mean(),
            "q50": loss[:, :, 1].mean(),
            "q90": loss[:, :, 2].mean(),
        })
    by_quantile = pd.DataFrame(rows).set_index("model")
    by_quantile.round(4).to_csv(out_dir / "test_by_quantile.csv")
    print("\nby quantile\n", by_quantile.round(4))

    zero_mae = np.abs(test.y_return_pct).mean()
    print(f"\nmedian MAE of a constant zero forecast: {zero_mae:.4f}")

    if not args.no_figures:
        save_figures(test_preds, test.y_return_pct, boot, F_test,
                     test.metadata, data, out_dir / "figures")
        print(f"figures written to {out_dir / 'figures'}")

    print(f"\nall tables written to {out_dir}")


if __name__ == "__main__":
    main()
