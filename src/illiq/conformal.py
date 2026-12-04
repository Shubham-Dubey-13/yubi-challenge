"""Normalised, Mondrian (bucketed) split-conformal calibration.

Score r = |y - mu| / sigma. For miscoverage alpha, the bucket's quantile is the
ceil((n+1)(1-alpha))-th smallest calibration score. Under exchangeability within a
bucket, P(y in [mu - q sigma, mu + q sigma]) >= 1 - alpha (finite-sample guarantee).
"""
from __future__ import annotations

import math

import numpy as np


class MondrianConformal:
    def __init__(self, edges, min_n: int = 30):
        self.edges = np.asarray(edges, dtype=float)
        self.n_buckets = len(self.edges) + 1
        self.min_n = min_n

    def bucket(self, illiq: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, np.asarray(illiq), side="right")

    def fit(self, scores: np.ndarray, illiq: np.ndarray) -> "MondrianConformal":
        scores = np.asarray(scores, dtype=float)
        if scores.size == 0 or not np.all(np.isfinite(scores)):
            raise ValueError("calibration scores must be non-empty and finite")
        b = self.bucket(illiq)
        self._pooled = np.sort(scores)
        self._sorted = [np.sort(scores[b == k]) for k in range(self.n_buckets)]
        return self

    def bucket_sizes(self) -> list[int]:
        return [len(a) for a in self._sorted]

    def _arr(self, k: int) -> np.ndarray:
        a = self._sorted[k]
        return a if len(a) >= self.min_n else self._pooled   # documented small-bucket fallback

    def q(self, alpha: float, k: int) -> float:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        a = self._arr(k)
        n = len(a)
        rank = math.ceil(round((n + 1) * (1.0 - alpha), 9))
        return float("inf") if rank > n else float(a[max(rank, 1) - 1])

    def quantiles(self, alpha: float, buckets: np.ndarray) -> np.ndarray:
        table = np.array([self.q(alpha, k) for k in range(self.n_buckets)])
        return table[np.asarray(buckets)]
