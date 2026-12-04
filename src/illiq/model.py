"""Spread point model + local-scale model (gradient boosting on log-spread)."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .features import MEAN_MONOTONE, SCALE_MONOTONE

SIGMA_FLOOR = 0.02


class SpreadModel:
    """f(x): predicted log-spread.  sigma(x): predicted |residual| (heteroskedastic scale).

    sigma is trained on *out-of-fold* residuals (issuer-grouped) so it is not shrunk by
    in-sample fit. Both are deterministic (no subsampling, early stopping disabled).
    """

    def __init__(self, seed: int = 0, n_splits: int = 5):
        self.seed, self.n_splits = seed, n_splits
        self._mean_t = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=12, min_samples_leaf=25,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
            monotonic_cst=list(MEAN_MONOTONE))
        self._scale_t = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=120, max_leaf_nodes=6, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
            monotonic_cst=list(SCALE_MONOTONE))

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray) -> "SpreadModel":
        oof = np.zeros(len(y_log))
        for tr, va in GroupKFold(n_splits=self.n_splits).split(X, y_log, groups):
            oof[va] = clone(self._mean_t).fit(X[tr], y_log[tr]).predict(X[va])
        self.scale_ = clone(self._scale_t).fit(X, np.abs(y_log - oof))
        self.mean_ = clone(self._mean_t).fit(X, y_log)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.mean_.predict(X), np.maximum(self.scale_.predict(X), SIGMA_FLOOR)
