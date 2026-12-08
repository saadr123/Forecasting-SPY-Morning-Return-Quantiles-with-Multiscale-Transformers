"""The three models that do not read the minute sequence.

They form the lower rungs of the comparison. Time of day answers whether
this morning carries information at all. The other two answer how much of
that information survives being compressed into 13 numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LGB_PARAMS = dict(
    n_estimators=500,        # upper bound; early stopping usually ends sooner
    learning_rate=0.03,      # small steps, so each tree changes little
    num_leaves=15,           # keeps each tree simple
    min_child_samples=100,   # every leaf needs at least 100 windows
    subsample=0.8,           # each tree sees a random 80% of rows
    subsample_freq=1,
    colsample_bytree=0.8,    # each tree sees a random 80% of features
    random_state=0,
    verbose=-1,
)


def time_of_day_quantiles(
    y_train_pct: np.ndarray,
    train_slot: np.ndarray,
    target_slot: np.ndarray,
    quantiles: np.ndarray,
) -> np.ndarray:
    """Historical quantiles for windows starting at the same clock minute.

    This sees nothing of the morning being forecast, so it issues the same
    three numbers every day. Its interval width is therefore constant,
    which is a useful check that the evaluation is wired up correctly.
    """
    pred = np.zeros((len(target_slot), 3, 3))
    for slot in np.unique(target_slot):
        q = np.quantile(y_train_pct[train_slot == slot], quantiles, axis=0)
        pred[target_slot == slot] = q.T
    return pred


class LinearQuantileBaseline:
    """Nine independent quantile regressions on the 13 summaries.

    One fit per horizon and quantile, following Koenker and Bassett, so
    the predictors are free to act differently on different parts of the
    conditional distribution.
    """

    def __init__(self, quantiles: np.ndarray, max_iter: int = 2000):
        self.quantiles = quantiles
        self.max_iter = max_iter
        self.scaler: StandardScaler | None = None
        self.fits: dict[tuple[int, int], object] = {}

    def fit(self, F_train: pd.DataFrame, y_train_pct: np.ndarray):
        import statsmodels.api as sm

        self.scaler = StandardScaler().fit(F_train)
        Z_train = sm.add_constant(
            self.scaler.transform(F_train), has_constant="add"
        )

        for h in range(3):
            for j, q in enumerate(self.quantiles):
                self.fits[(h, j)] = sm.QuantReg(
                    y_train_pct[:, h], Z_train
                ).fit(q=q, max_iter=self.max_iter)
        return self

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        import statsmodels.api as sm

        Z = sm.add_constant(self.scaler.transform(F), has_constant="add")
        pred = np.zeros((len(F), 3, 3))
        for h in range(3):
            for j in range(len(self.quantiles)):
                pred[:, h, j] = self.fits[(h, j)].predict(Z)
        # Separate fits can cross, so sort each day's three predictions.
        return np.sort(pred, axis=2)


class LightGBMQuantileBaseline:
    """The same 13 features, with a gradient-boosted tree per output.

    Early stopping reads validation, so the validation score for this
    model is mildly optimistic. Nothing else about it touches validation.
    """

    def __init__(self, quantiles: np.ndarray, params: dict | None = None,
                 early_stopping_rounds: int = 50):
        self.quantiles = quantiles
        self.params = dict(LGB_PARAMS if params is None else params)
        self.early_stopping_rounds = early_stopping_rounds
        self.models: dict[tuple[int, int], object] = {}

    def fit(
        self,
        F_train: pd.DataFrame,
        y_train_pct: np.ndarray,
        F_val: pd.DataFrame,
        y_val_pct: np.ndarray,
    ):
        import lightgbm as lgb

        for h in range(3):
            for j, q in enumerate(self.quantiles):
                model = lgb.LGBMRegressor(
                    objective="quantile", alpha=q, **self.params
                )
                model.fit(
                    F_train,
                    y_train_pct[:, h],
                    eval_set=[(F_val, y_val_pct[:, h])],
                    eval_metric="quantile",
                    callbacks=[
                        lgb.early_stopping(
                            self.early_stopping_rounds, verbose=False
                        )
                    ],
                )
                self.models[(h, j)] = model
        return self

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        pred = np.zeros((len(F), 3, 3))
        for h in range(3):
            for j in range(len(self.quantiles)):
                pred[:, h, j] = self.models[(h, j)].predict(F)
        return np.sort(pred, axis=2)
