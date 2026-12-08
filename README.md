# Forecasting SPY Morning Return Quantiles with Multiscale Transformers

MSML612 Deep Learning course project, University of Maryland.
Bradley Scott, Saad Rehman, Ankan Roy.

## What this is

At 10:00 a.m. Eastern we take the 30 one-minute SPY bars from 9:30 through 9:59
and forecast where returns will land 15, 30 and 60 minutes later. We do not
predict a single number. For each horizon we predict the 10th, 50th and 90th
percentile, which gives a median forecast and an 80% interval around it.

The question we set out to answer is whether reading the opening window at
several time scales at once helps. Our multiscale model runs three parallel
1D convolutions over the same 30 minutes, with kernels of 3, 5 and 15 minutes,
before the Transformer encoder sees anything. We compare it against an
otherwise identical Transformer that projects the raw features straight into
the encoder, and against three simpler baselines.

## Models we compare

| Model | What it sees |
| --- | --- |
| Time-of-day quantiles | Nothing from today. Returns the historical percentiles for windows starting at the same clock minute. |
| Linear quantile regression | 13 summary numbers from the window. Nine separate fits, one per horizon and quantile. |
| LightGBM | The same 13 summaries, with a gradient-boosted tree per horizon and quantile. |
| Standard Transformer (STQM) | All 30 minutes, 18 features each, projected to 64 dimensions. |
| Multiscale Transformer (MTQM) | The same 30 minutes, first passed through 3-, 5- and 15-minute convolutions. |

Time-of-day is the floor. Any model that cannot beat it has learned nothing
from the morning it was given.

## Data

One-minute SPY bars from Alpaca's consolidated SIP feed, January 2016 through
August 2026. Each sample is a 30 x 18 matrix: one row per minute, 18 features
covering returns, candle shape, volume, momentum, realized volatility, clock
position and session context.

| Split | Dates | Windows | Days |
| --- | --- | --- | --- |
| Train | Feb 2016 - Dec 2024 | 24,492 | 2,239 |
| Validation | Jan - Dec 2025 | 250 | 250 |
| Test | Jan - Aug 2026 | 166 | 166 |

Training uses a window every 30 minutes through the session. Validation and
test use only the 9:30 opening window, which is the case we actually care
about. Splits are by trading day, so no day appears in two splits.
Normalization statistics are fit on training samples only and saved, then
reused everywhere else.

The data files are not in this repository because of size. `DL_data.ipynb`
rebuilds them from Alpaca and writes the `.npz` and `.parquet` files the
training notebook expects.

## How we score

Pinball (quantile) loss is the main number, averaged over three horizons and
three quantiles, in percentage-return units. Lower is better. We also report
median absolute error, the share of outcomes that fell inside the 80%
interval, and the average width of that interval. Coverage and width have to
be read together: a wide interval can cover 80% of outcomes while placing both
ends badly.

Both Transformers train on three seeds (0, 1, 2) and we average their
predictions. For significance we use a five-day block bootstrap on daily
pinball differences, which keeps consecutive days together rather than
assuming each day is independent.

## Results on the 2026 test set

| Model | Pinball | 15m | 30m | 60m | Median MAE | Coverage | Width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Time of day quantiles | 0.0598 | 0.0435 | 0.0566 | 0.0792 | 0.1830 | 0.7811 | 0.5639 |
| Linear quantile regression | 0.0576 | 0.0412 | 0.0545 | 0.0769 | 0.1830 | 0.8394 | 0.6280 |
| LightGBM | 0.0577 | 0.0413 | 0.0546 | 0.0772 | 0.1830 | 0.8112 | 0.5846 |
| Standard Transformer | 0.0577 | 0.0417 | 0.0546 | 0.0769 | 0.1853 | 0.8213 | 0.5960 |
| Multiscale Transformer | 0.0574 | 0.0414 | 0.0545 | 0.0763 | 0.1829 | 0.8474 | 0.6240 |

Three things come out of this.

Every model that sees the morning beats the time-of-day baseline by roughly
4%, and the bootstrap intervals for those comparisons stay clear of zero.

The multiscale Transformer has the lowest overall loss, but only by 0.0003,
and its bootstrap interval against the standard Transformer contains zero. We
cannot claim it is better. Its one visible edge is at the 60-minute horizon.
Linear quantile regression is as good or better at 15 and 30 minutes, and it
captures about 92% of the total improvement using 13 numbers.

Median absolute error is about 0.183 for every model, including the baseline,
which is what you get by predicting zero. The models are not calling
direction. What they learn is how wide to make the interval: on mornings with
high realized volatility they widen it, on quiet mornings they narrow it.
That is where the improvement comes from.

The exact run reported here is the one saved in `results/`. The Transformers
are retrained on GPU, so re-running shifts the fourth decimal place.

## Repository layout

```
DL_data.ipynb                 Pulls bars from Alpaca, builds features, writes the datasets
DL_proj_StarterCode.ipynb     Loads the datasets, trains everything, runs the evaluation
src/                          The same code as importable modules
scripts/                      Command-line entry points for training and evaluation
Architecture Study/notes.md   Methodology notes and the architecture diagram
configs/                      Model, training and split settings used in the notebooks
results/                      Score tables and figures from the reported run
Demo/DemoPreloadedFiles/      Saved model weights, three seeds per architecture
data/                         Empty; DL_data.ipynb writes here
```

## Running it

You need the dataset first. `DL_data.ipynb` builds it from Alpaca and writes a
versioned folder under `SPY_DL_Project/datasets/`. Copy `.env.example` to
`.env` and fill in your Alpaca keys before running it.

After that, either path works.

**From the command line.** Install with `pip install -r requirements.txt`,
then reproduce every table and figure in `results/`:

```
python scripts/evaluate.py \
    --dataset-dir path/to/spy_quantiles_20261024T165715_746627Z \
    --checkpoints Demo/DemoPreloadedFiles \
    --out results
```

This reads the saved weights rather than retraining, which is what makes the
output reproducible. GPU training is not deterministic, so retraining shifts
the numbers in the fourth decimal. To retrain anyway:

```
python scripts/train.py \
    --dataset-dir path/to/spy_quantiles_20261024T165715_746627Z \
    --out Demo/DemoPreloadedFiles
```

Roughly 15 minutes on a GPU, much longer on a CPU. See `scripts/README.md`
for the other flags.

**From the notebook.** `DL_proj_StarterCode.ipynb` is written for Google Colab
with the dataset in Drive under `MyDrive/SPY_DL_Project`. Point `dataset_dir`
at the top of the notebook at your dataset folder and run it top to bottom with
the GPU enabled. The notebook and the scripts give the same numbers from the
same weights.

Neither path touches the test partition until every model choice is frozen.

## What we would do differently

The test set is 166 days of one asset in one market regime, which is not
enough to separate models that sit 0.0003 apart. The input window is fixed at
30 minutes, so the 15-minute kernel may have little left to find. Since the
signal lives in interval width rather than direction, the next thing worth
trying is modeling width explicitly instead of adding more architecture.# Forecasting SPY Morning Return Quantiles with Multiscale Transformers

MSML612 Deep Learning course project, University of Maryland.
Bradley Scott, Saad Rehman, Ankan Roy.

## What this is

At 10:00 a.m. Eastern we take the 30 one-minute SPY bars from 9:30 through 9:59
and forecast where returns will land 15, 30 and 60 minutes later. We do not
predict a single number. For each horizon we predict the 10th, 50th and 90th
percentile, which gives a median forecast and an 80% interval around it.

The question we set out to answer is whether reading the opening window at
several time scales at once helps. Our multiscale model runs three parallel
1D convolutions over the same 30 minutes, with kernels of 3, 5 and 15 minutes,
before the Transformer encoder sees anything. We compare it against an
otherwise identical Transformer that projects the raw features straight into
the encoder, and against three simpler baselines.

## Models we compare

| Model | What it sees |
| --- | --- |
| Time-of-day quantiles | Nothing from today. Returns the historical percentiles for windows starting at the same clock minute. |
| Linear quantile regression | 13 summary numbers from the window. Nine separate fits, one per horizon and quantile. |
| LightGBM | The same 13 summaries, with a gradient-boosted tree per horizon and quantile. |
| Standard Transformer (STQM) | All 30 minutes, 18 features each, projected to 64 dimensions. |
| Multiscale Transformer (MTQM) | The same 30 minutes, first passed through 3-, 5- and 15-minute convolutions. |

Time-of-day is the floor. Any model that cannot beat it has learned nothing
from the morning it was given.

## Data

One-minute SPY bars from Alpaca's consolidated SIP feed, January 2016 through
August 2026. Each sample is a 30 x 18 matrix: one row per minute, 18 features
covering returns, candle shape, volume, momentum, realized volatility, clock
position and session context.

| Split | Dates | Windows | Days |
| --- | --- | --- | --- |
| Train | Feb 2016 - Dec 2024 | 24,492 | 2,239 |
| Validation | Jan - Dec 2025 | 250 | 250 |
| Test | Jan - Aug 2026 | 166 | 166 |

Training uses a window every 30 minutes through the session. Validation and
test use only the 9:30 opening window, which is the case we actually care
about. Splits are by trading day, so no day appears in two splits.
Normalization statistics are fit on training samples only and saved, then
reused everywhere else.

The data files are not in this repository because of size. `DL_data.ipynb`
rebuilds them from Alpaca and writes the `.npz` and `.parquet` files the
training notebook expects.

## How we score

Pinball (quantile) loss is the main number, averaged over three horizons and
three quantiles, in percentage-return units. Lower is better. We also report
median absolute error, the share of outcomes that fell inside the 80%
interval, and the average width of that interval. Coverage and width have to
be read together: a wide interval can cover 80% of outcomes while placing both
ends badly.

Both Transformers train on three seeds (0, 1, 2) and we average their
predictions. For significance we use a five-day block bootstrap on daily
pinball differences, which keeps consecutive days together rather than
assuming each day is independent.

## Results on the 2026 test set

| Model | Pinball | 15m | 30m | 60m | Median MAE | Coverage | Width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Time of day quantiles | 0.0598 | 0.0435 | 0.0566 | 0.0792 | 0.1830 | 0.7811 | 0.5639 |
| Linear quantile regression | 0.0576 | 0.0412 | 0.0545 | 0.0769 | 0.1830 | 0.8394 | 0.6280 |
| LightGBM | 0.0577 | 0.0413 | 0.0546 | 0.0772 | 0.1830 | 0.8112 | 0.5846 |
| Standard Transformer | 0.0577 | 0.0417 | 0.0546 | 0.0769 | 0.1853 | 0.8213 | 0.5960 |
| Multiscale Transformer | 0.0574 | 0.0413 | 0.0548 | 0.0760 | 0.1828 | 0.8313 | 0.6172 |

Three things come out of this.

Every model that sees the morning beats the time-of-day baseline by roughly
4%, and the bootstrap intervals for those comparisons stay clear of zero.

The multiscale Transformer has the lowest overall loss, but only by 0.0003,
and its bootstrap interval against the standard Transformer contains zero. We
cannot claim it is better. Its one visible edge is at the 60-minute horizon.
Linear quantile regression is as good or better at 15 and 30 minutes, and it
captures about 92% of the total improvement using 13 numbers.

Median absolute error is about 0.183 for every model, including the baseline,
which is what you get by predicting zero. The models are not calling
direction. What they learn is how wide to make the interval: on mornings with
high realized volatility they widen it, on quiet mornings they narrow it.
That is where the improvement comes from.

The exact run reported here is the one saved in `results/`. The Transformers
are retrained on GPU, so re-running shifts the fourth decimal place.

## Repository layout

```
DL_data.ipynb                 Pulls bars from Alpaca, builds features, writes the datasets
DL_proj_StarterCode.ipynb     Loads the datasets, trains everything, runs the evaluation
Architecture Study/notes.md   Methodology notes and the architecture diagram
configs/                      Model, training and split settings used in the notebooks
results/                      Score tables and figures from the reported run
data/                         Empty; DL_data.ipynb writes here
```

## Running it

The notebooks are written for Google Colab with the dataset in Google Drive
under `MyDrive/SPY_DL_Project`.

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in your Alpaca keys.
3. Run `DL_data.ipynb` to build the dataset. It writes a versioned folder under
   `SPY_DL_Project/datasets/`.
4. Point `dataset_dir` at the top of `DL_proj_StarterCode.ipynb` at that folder
   and run it top to bottom. Turn the GPU on first.

The training notebook does not touch the test partition until every model
choice is frozen.

## What we would do differently

The test set is 166 days of one asset in one market regime, which is not
enough to separate models that sit 0.0003 apart. The input window is fixed at
30 minutes, so the 15-minute kernel may have little left to find. Since the
signal lives in interval width rather than direction, the next thing worth
trying is modeling width explicitly instead of adding more architecture.
