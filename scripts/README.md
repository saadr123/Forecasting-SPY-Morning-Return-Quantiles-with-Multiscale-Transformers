# Scripts

Two entry points. Both read the dataset built by `DL_data.ipynb` and
neither needs Colab.

## Train

```
python scripts/train.py \
    --dataset-dir path/to/spy_quantiles_20261024T165715_746627Z \
    --out Demo/DemoPreloadedFiles
```

Trains both Transformers on seeds 0, 1 and 2 and writes six `.pt`
checkpoints. Takes about 15 minutes on a GPU and considerably longer on
a CPU. The checkpoints are already committed, so you only need this if
you want to retrain from scratch.

Useful flags: `--seeds 0 1 2`, `--device cpu`, `--max-epochs`,
`--patience`, `--quiet`.

## Evaluate

```
python scripts/evaluate.py \
    --dataset-dir path/to/spy_quantiles_20261024T165715_746627Z \
    --checkpoints Demo/DemoPreloadedFiles \
    --out results
```

Fits the three baselines, loads the Transformer checkpoints, scores
everything on validation and test, runs the block bootstrap, and writes
every table and figure in `results/`.

It reads the checkpoints rather than retraining, which is what makes the
output reproducible. GPU training is not deterministic, so retraining
shifts the reported numbers in the fourth decimal.

Useful flags: `--n-boot`, `--no-figures`, `--device cpu`.

## Layout

```
src/
  data.py        loading the saved splits, normalization, day ordering
  features.py    the 13 window summaries
  metrics.py     pinball loss, scoring, block bootstrap
  baselines.py   time of day, linear quantile regression, LightGBM
  models.py      EncoderBlock, STQM, MTQM, ordered quantiles
  training.py    the training loop and checkpoint loading
```

The functions are taken from `DL_proj_StarterCode.ipynb` without changing
their behaviour, so the scripts and the notebook produce the same numbers
from the same checkpoints.
