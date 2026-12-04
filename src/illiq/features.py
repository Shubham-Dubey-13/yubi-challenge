"""Feature construction and input validation (shared by batch and single-bond paths)."""
from __future__ import annotations

from datetime import date

import numpy as np

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B")
SECTORS = ("Financials", "Infrastructure", "RealEstate", "Consumer", "Energy", "Technology")
FEATURE_NAMES = ("rating_idx", "sector_idx", "tenor", "log_size", "log_days",
                 "log_bidask", "log_last_trade", "illiq_score")
# Domain monotonicity: spread increases with weaker rating; noise grows with illiquidity.
MEAN_MONOTONE = (1, 0, 0, 0, 0, 0, 0, 0)
SCALE_MONOTONE = (0, 0, 0, 0, 0, 1, 0, 1)

_R = {r: i for i, r in enumerate(RATINGS)}
_S = {s: i for i, s in enumerate(SECTORS)}


def tenor_years(maturity: date, valuation: date) -> float:
    return (maturity - valuation).days / 365.25


def illiquidity_score(days: np.ndarray, bid_ask: np.ndarray) -> np.ndarray:
    """Fixed, label-free illiquidity score in [0, 1] (staleness + bid-ask width)."""
    a = np.log1p(days) / np.log1p(720.0)
    b = (np.log(bid_ask) - np.log(5.0)) / (np.log(150.0) - np.log(5.0))
    return np.clip(0.5 * a + 0.5 * b, 0.0, 1.0)


def encode_inputs(rating, sector, tenor, size_mm, days, bid_ask, last_trade):
    """Validate and encode raw observables into arrays. Raises ValueError on bad input."""
    try:
        ri = np.array([_R[r] for r in rating], dtype=float)
    except KeyError as e:
        raise ValueError(f"unknown rating {e.args[0]!r}; expected one of {RATINGS}") from None
    try:
        si = np.array([_S[s] for s in sector], dtype=float)
    except KeyError as e:
        raise ValueError(f"unknown sector {e.args[0]!r}; expected one of {SECTORS}") from None
    tenor, size_mm, days, bid_ask = (np.asarray(a, dtype=float) for a in (tenor, size_mm, days, bid_ask))
    last = np.array([np.nan if v is None else v for v in last_trade], dtype=float)
    for name, arr in (("tenor", tenor), ("size_mm", size_mm), ("days_since_trade", days),
                      ("bid_ask_bps", bid_ask)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite")
    if np.any(tenor <= 0) or np.any(size_mm <= 0) or np.any(bid_ask <= 0) or np.any(days < 0):
        raise ValueError("tenor, size_mm, bid_ask_bps must be > 0 and days_since_trade >= 0")
    if np.any(np.isinf(last)) or np.any(last[~np.isnan(last)] <= 0):
        raise ValueError("last_trade_spread_bps must be positive or missing")
    return ri, si, tenor, size_mm, days, bid_ask, last


def feature_matrix(ri, si, tenor, size_mm, days, bid_ask, last):
    illiq = illiquidity_score(days, bid_ask)
    X = np.column_stack([ri, si, tenor, np.log(size_mm), np.log1p(days), np.log(bid_ask),
                         np.log(last), illiq])
    return X, illiq
