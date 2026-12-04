"""Naive baselines a desk would actually use (point spreads in bps)."""
from __future__ import annotations

import numpy as np
import pandas as pd

_TENOR_EDGES = [2.0, 5.0, 8.0]


def _tbucket(t) -> np.ndarray:
    return np.searchsorted(_TENOR_EDGES, np.asarray(t, dtype=float), side="right")


class RatingMedian:
    """Median observed spread per rating."""
    name = "rating_median"

    def fit(self, train: pd.DataFrame) -> "RatingMedian":
        self.med_ = train.groupby("rating")["y_spread_bps"].median().to_dict()
        self.glob_ = float(train["y_spread_bps"].median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.med_.get(r, self.glob_) for r in df["rating"]], dtype=float)


class MatrixMedian:
    """Matrix pricing: median spread by (rating, sector, tenor bucket), fallback to rating."""
    name = "matrix_pricing"

    def __init__(self, min_n: int = 5):
        self.min_n = min_n

    def fit(self, train: pd.DataFrame) -> "MatrixMedian":
        t = train.assign(tb=_tbucket(train["tenor_yrs"]))
        g = t.groupby(["rating", "sector", "tb"])["y_spread_bps"].agg(["median", "count"])
        self.cell_ = {k: v["median"] for k, v in g.iterrows() if v["count"] >= self.min_n}
        self.fallback_ = RatingMedian().fit(train)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        fb = self.fallback_.predict(df)
        tb = _tbucket(df["tenor_yrs"])
        out = np.empty(len(df))
        for i, (r, s) in enumerate(zip(df["rating"], df["sector"])):
            out[i] = self.cell_.get((r, s, tb[i]), fb[i])
        return out


class LastTrade:
    """Use the last traded spread; fall back to matrix pricing when none exists."""
    name = "last_trade"

    def fit(self, train: pd.DataFrame) -> "LastTrade":
        self.fallback_ = MatrixMedian().fit(train)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        last = df["last_trade_spread_bps"].to_numpy(dtype=float)
        return np.where(np.isnan(last), self.fallback_.predict(df), last)
