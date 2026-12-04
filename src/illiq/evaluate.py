"""Metrics: coverage, interval score, calibration curve, cluster bootstrap."""
from __future__ import annotations

import numpy as np


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def bucket_coverage(y, lo, hi, buckets, n_buckets: int) -> list[float]:
    inside = (np.asarray(y) >= lo) & (np.asarray(y) <= hi)
    return [float(inside[buckets == k].mean()) for k in range(n_buckets)]


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / interval score (lower is better): width + (2/alpha) * miss distance."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)))


def binomial_tol(p: float, n: int, z: float = 3.0) -> float:
    """z-sigma binomial tolerance for an empirical coverage estimate."""
    return z * np.sqrt(p * (1 - p) / n) + 1.0 / n


def cluster_bootstrap_mean(values, groups, n_boot: int = 1000, seed: int = 0):
    """Mean with 95% CI, resampling whole issuers (bonds of one issuer are correlated)."""
    values = np.asarray(values, dtype=float)
    uniq, inv = np.unique(groups, return_inverse=True)
    sums, cnt = np.bincount(inv, weights=values), np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def calibration_curve(engine, df, levels=None):
    """Nominal vs empirical coverage on df (labels used only here, for evaluation)."""
    levels = levels if levels is not None else np.round(np.arange(0.1, 0.99, 0.1), 2)
    y = df["y_spread_bps"].to_numpy()
    emp = []
    for lv in levels:
        _, lo, hi, _ = engine.spread_interval(df, float(lv))
        emp.append(coverage(y, lo, hi))
    emp = np.array(emp)
    return {"nominal": [float(x) for x in levels], "empirical": [float(x) for x in emp],
            "mean_abs_gap": float(np.mean(np.abs(emp - levels)))}
