# ---------------------------------------------------------------
# Save the tables and figures for the repository.
# Paste this as a new cell at the bottom of the main notebook and run it
# after everything above has already run. It does not retrain anything.
# ---------------------------------------------------------------
import matplotlib.pyplot as plt

results_dir = project_dir / "results"
figures_dir = results_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

# --- tables ---
results.round(4).to_csv(results_dir / "validation_results.csv")
test_results.round(4).to_csv(results_dir / "test_results.csv")
seed_table.round(4).to_csv(results_dir / "seed_table.csv", index=False)
summary.round(4).to_csv(results_dir / "seed_summary.csv")
bootstrap_results.round(4).to_csv(
    results_dir / "validation_bootstrap.csv", index=False
)
test_bootstrap_results.round(4).to_csv(
    results_dir / "test_bootstrap.csv", index=False
)

# --- figure 1: bootstrap intervals ---
df = test_bootstrap_results
labels = df["A"] + " vs " + df["B"]
ypos = np.arange(len(df))[::-1]
diff = df["mean_diff (A-B)"]

plt.figure(figsize=(10, 5))
plt.errorbar(
    diff, ypos,
    xerr=[diff - df["ci_low"], df["ci_high"] - diff],
    fmt="o", capsize=3,
)
plt.axvline(0, color="gray", linestyle="--")
plt.yticks(ypos, labels)
plt.xlabel("mean daily pinball difference (A-B), negative means A is better")
plt.title("Test set: 95% five-day block bootstrap intervals")
plt.tight_layout()
plt.savefig(figures_dir / "bootstrap_intervals.png", dpi=150)
plt.close()

# --- figure 2: calibration ---
plt.figure(figsize=(10, 5))
for name, p in test_preds_map.items():
    observed = [(y_test_pct <= p[:, :, j]).mean() for j in range(3)]
    plt.plot(quantiles, observed, marker="o", label=name)
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("predicted quantile")
plt.ylabel("observed share below")
plt.title("Test set: calibration by quantile")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(figures_dir / "calibration.png", dpi=150)
plt.close()

# --- figure 3: forecast intervals against outcomes ---
p = test_preds_map["multiscale transformer"][test_order]
y = y_test_pct[test_order]
dates = pd.to_datetime(test_metadata["trading_date"]).to_numpy()[test_order]
h, n_days = 2, 40

plt.figure(figsize=(11, 4))
plt.fill_between(
    dates[:n_days], p[:n_days, h, 0], p[:n_days, h, 2],
    alpha=0.3, label="10th to 90th interval",
)
plt.plot(dates[:n_days], p[:n_days, h, 1], label="median forecast")
plt.scatter(
    dates[:n_days], y[:n_days, h], color="black", s=12, label="actual return"
)
plt.ylabel("60-minute return (%)")
plt.title("Test set: first 40 mornings, 60-minute forecast")
plt.legend()
plt.tight_layout()
plt.savefig(figures_dir / "forecast_intervals.png", dpi=150)
plt.close()

# --- figure 4: interval width against volatility ---
mts = test_preds_map["multiscale transformer"]
width = mts[:, 2, 2] - mts[:, 2, 0]

plt.figure(figsize=(6, 4))
plt.scatter(F_test["volatility_30m"], width, s=12)
plt.xlabel("30-minute volatility going into 10:00")
plt.ylabel("predicted 60-minute interval width (%)")
plt.title("Width tracks volatility")
plt.tight_layout()
plt.savefig(figures_dir / "width_vs_volatility.png", dpi=150)
plt.close()

# --- what the reported run was ---
run_note = [
    f"dataset version: {dataset_dir.name}",
    f"test windows: {len(y_test_pct)}",
    f"seeds: {seeds}",
    "transformer rows are the mean of the three seed predictions",
    "transformers retrain on GPU, so re-running shifts the fourth decimal",
]
(results_dir / "run_notes.txt").write_text("\n".join(run_note))

for path in sorted(results_dir.rglob("*")):
    if path.is_file():
        print(path.relative_to(results_dir))
