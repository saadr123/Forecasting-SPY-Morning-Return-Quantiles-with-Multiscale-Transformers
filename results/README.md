# Results

Everything in this folder comes from the final run of `DL_proj_StarterCode.ipynb`.
The test partition was loaded once, after every model choice was frozen.

## Files

| File | What it holds |
| --- | --- |
| `test_results.csv` | Scores for all five models on the 166 test mornings. |
| `test_bootstrap.csv` | Five-day block bootstrap on test days, eight model pairs, 95% intervals. |
| `validation_baselines.csv` | The three baselines on the 250 validation mornings. |
| `validation_seed_table.csv` | Both Transformers on validation, one row per seed. |
| `validation_seed_summary.csv` | Mean and standard deviation across the three seeds. |
| `figures/` | The four diagnostic plots. |
| `tables/` | Screenshots of the same tables as they appeared in the notebook. |

## The test set

166 mornings, January through August 2026. Lower pinball loss is better. Coverage
should sit near 0.80 because we predict the 10th and 90th percentiles.

| Model | Pinball | 15m | 30m | 60m | Median MAE | Coverage | Width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Time of day quantiles | 0.0598 | 0.0435 | 0.0566 | 0.0792 | 0.1830 | 0.7811 | 0.5639 |
| Linear quantile regression | 0.0576 | 0.0412 | 0.0545 | 0.0769 | 0.1830 | 0.8394 | 0.6280 |
| LightGBM | 0.0577 | 0.0413 | 0.0546 | 0.0772 | 0.1830 | 0.8112 | 0.5846 |
| Standard Transformer | 0.0577 | 0.0417 | 0.0546 | 0.0769 | 0.1853 | 0.8213 | 0.5960 |
| Multiscale Transformer | 0.0574 | 0.0414 | 0.0545 | 0.0763 | 0.1829 | 0.8474 | 0.6240 |

The whole spread runs from 0.0598 down to 0.0574. Of that 0.0024, the four models
that see the morning sit within 0.0003 of each other. So there is one real step
down from the baseline and then a flat floor. Everything that matters happens in
that first step.

Linear quantile regression gets to 0.0576 using 13 summary numbers, which is
about 92% of the total improvement. Neither Transformer does better than that in
any way we can measure.

Loss grows with the horizon for every model, from roughly 0.042 at 15 minutes to
0.077 at 60. That is not the models degrading. An hour of returns is simply more
spread out than 15 minutes, so the quantiles sit farther apart. Only compare
models down a column, never across columns.

Median absolute error is about 0.183 for all five, the baseline included.
Predicting zero every morning gives the same number. None of these models
forecasts direction.

## What survived the bootstrap

We resample test days in five-day blocks so consecutive days stay together, then
put a 95% interval on the mean daily difference in pinball loss. An interval that
contains zero means we cannot separate the two models.

| Comparison | Difference | 95% interval | Clear |
| --- | --- | --- | --- |
| Multiscale vs time of day | -0.0024 | -0.0045 to -0.0006 | yes |
| Linear vs time of day | -0.0022 | -0.0042 to -0.0006 | yes |
| LightGBM vs time of day | -0.0021 | -0.0036 to -0.0007 | yes |
| Standard vs time of day | -0.0020 | -0.0044 to 0.0001 | no |
| Multiscale vs standard | -0.0003 | -0.0011 to 0.0003 | no |
| Multiscale vs LightGBM | -0.0003 | -0.0013 to 0.0005 | no |
| Standard vs LightGBM | 0.0000 | -0.0010 to 0.0010 | no |
| Standard vs linear | 0.0002 | -0.0006 to 0.0010 | no |

Three of the four feature models clearly beat the baseline. The standard
Transformer misses by a hair, with an upper bound of 0.0001.

We are not reading that as evidence for the multiscale design. One model clearing
a threshold while another just misses it is a difference in significance, not a
significant difference. The comparison that answers our research question is
multiscale against standard, and that interval contains zero.

Every pairwise interval among the four feature models contains zero. On 166 days
they are indistinguishable.

## Seed stability

On validation, the standard Transformer scores 0.0651, 0.0659 and 0.0658 across
seeds 0, 1 and 2. The multiscale Transformer scores 0.0659, 0.0657 and 0.0652.
Both average 0.0656 with a standard deviation of 0.0004.

This is the number that settles the question. Changing the random seed moves each
model by more than the two models differ from each other on the test set. Any
claim resting on a gap of 0.0003 is a claim about which seeds we happened to draw.

## What the figures show

`width_vs_volatility.png` is the one to look at first. Predicted 60-minute
interval width rises from roughly 0.4% to 1.9% as the realized volatility going
into 10:00 rises from 0.001 to 0.006, with very little scatter. The models learned
one thing and learned it well: a volatile open means a wide band.

`forecast_intervals.png` shows the other half. Across 40 mornings the band widens
and narrows while the median line stays pinned near zero. The models adjust
uncertainty rather than making a call.

`calibration.png` confirms the bands are honest. All five lines track the
diagonal, so about 10% of outcomes fall below the 10th percentile forecast and
about 90% below the 90th. The medians sit very slightly high across the board.

`bootstrap_intervals.png` is the table above in visual form. Four lines sit left
of zero, four straddle it.

Read in that order the figures tell one story. The models track volatility, they
do not track direction, the resulting bands are calibrated, and that is enough to
beat the baseline but not enough to separate the architectures.

## What we conclude

The opening half hour carries real information about how far SPY will move over
the next hour and almost none about which way. A linear model on 13 summary
features extracts most of it. A Transformer does not extract more, and adding
multiscale convolutions in front of that Transformer does not either.

We are not claiming multiscale never helps. We are saying we could not detect a
benefit on 166 days of one ETF in one market regime, where any real effect would
have to clear seed noise to show up at all. The multiscale model does have the
lowest loss at the 60-minute horizon, which is the longest one we tested, but we
treat that as a hypothesis worth testing on more data rather than a result.

## Which run this is

The Transformers retrain on GPU, so re-running shifts the fourth decimal place.
These files come from the run whose multiscale test row is

```
0.0574  0.0414  0.0545  0.0763  0.1829  0.8474  0.6240
```

The paper reports an earlier run of the same code whose multiscale row is

```
0.0574  0.0413  0.0548  0.0760  0.1828  0.8313  0.6172
```

Every other row matches. Overall pinball is 0.0574 either way and none of the
conclusions change, but the two should be reconciled so the repository and the
paper quote the same numbers.

To regenerate everything here, run the export cell at the bottom of
`DL_proj_StarterCode.ipynb` after the notebook has run top to bottom.

README.md
test_bootstrap.csv
test_results.csv
validation_baselines.csv
validation_seed_summary.csv
validation_seed_table.csv
figures/  (4 PNGs)
