"""Synthetic illiquid-bond market with a known latent fair spread.

Why synthetic: real illiquid-bond marks are not available offline. The generator
embeds the structure real desks face: rating/sector/tenor/size effects, persistent
issuer effects (unobservable -> irreducible error under issuer-level splits), an
illiquidity premium, liquidity-dependent (heteroskedastic) trade noise, and stale
last-trade quotes that drift. The model never sees the generator's formulae.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .curve import NelsonSiegel
from .daycount import DayCount
from .features import RATINGS, SECTORS, tenor_years

VAL_DATE = date(2026, 6, 30)
_BASE_BPS = np.array([45.0, 75.0, 120.0, 200.0, 380.0, 650.0])
_RATING_P = np.array([0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
_SECTOR_MULT = np.array([0.90, 1.00, 1.10, 1.25, 0.95, 1.05])
_DC = [DayCount.THIRTY_360_US.value, DayCount.ACT_365F.value, DayCount.ACT_ACT_ISDA.value]


def generate_market(n_issuers: int = 1500, seed: int = 0, noise_scale: float = 1.0,
                    spread_mult: float = 1.0, extra_bps: float = 0.0, noise_mult: float = 1.0,
                    valuation: date = VAL_DATE, curve: NelsonSiegel | None = None) -> pd.DataFrame:
    """Return one row per bond. `spread_mult/extra_bps/noise_mult` create a regime shift:
    the *current* fair spread and trade noise move, while last-trade quotes stay stale
    (they reflect the pre-shift regime)."""
    curve = curve or NelsonSiegel()
    rng = np.random.default_rng(seed)
    r_iss = rng.choice(len(RATINGS), size=n_issuers, p=_RATING_P)
    s_iss = rng.integers(0, len(SECTORS), size=n_issuers)
    eff_iss = rng.normal(0.0, 0.15, size=n_issuers)
    nb = np.minimum(1 + rng.poisson(1.2, size=n_issuers), 5)
    issuer_id = np.repeat(np.arange(n_issuers), nb)
    n = len(issuer_id)
    r, s, eff = r_iss[issuer_id], s_iss[issuer_id], eff_iss[issuer_id]

    T = rng.uniform(0.5, 12.0, size=n)
    size_mm = np.exp(rng.normal(4.6, 0.9, size=n))
    freq = rng.choice([1, 2, 4], p=[0.40, 0.45, 0.15], size=n)
    dc = rng.choice(_DC, p=[0.5, 0.3, 0.2], size=n)

    base = _BASE_BPS[r]
    tenor_f = 0.7 + 0.5 * (1.0 - np.exp(-T / 4.0))
    distress = np.where((r >= 4) & (T < 2.0), 1.25, 1.0)          # nonlinear interaction
    size_f = np.clip(1.0 - 0.06 * (np.log(size_mm) - 4.6), 0.7, 1.3)
    core = base * _SECTOR_MULT[s] * np.exp(eff) * tenor_f * distress * size_f

    z = -0.55 * (np.log(size_mm) - 4.6) + 0.12 * r + 0.35 * rng.normal(size=n)
    illiq = 1.0 / (1.0 + np.exp(-z))                              # latent illiquidity in (0,1)
    fair_old = core + 60.0 * illiq                                # illiquidity premium

    days = np.minimum(rng.exponential(3.0 + 120.0 * illiq ** 2), 720.0)
    bid_ask = np.exp(rng.normal(np.log(8.0 + 60.0 * illiq), 0.25))
    vol = (core / 120.0) ** 0.35
    # mark noise is *relative* to spread level (3% liquid -> 23% illiquid): quote dispersion scales
    # with the quantity being quoted. (v1 used absolute bps, which came out flat in log terms.)
    noise_sd = noise_scale * fair_old * (0.03 + 0.20 * illiq)

    fair = fair_old * spread_mult + extra_bps
    y = np.maximum(fair + rng.normal(size=n) * noise_sd * noise_mult, 5.0)   # reference mark
    drift_sd = 1.2 * np.sqrt(days) * vol
    last = np.maximum(fair_old + rng.normal(size=n) * noise_sd + rng.normal(size=n) * drift_sd, 5.0)
    last[(days > 300) | (rng.random(n) < 0.03)] = np.nan          # no usable last trade

    coupon = np.clip(np.round((curve.zero(T) + base / 1e4) * 200.0) / 200.0, 0.01, 0.25)
    maturity = [valuation + timedelta(days=int(t * 365.25)) for t in T]
    return pd.DataFrame({
        "issuer_id": issuer_id, "coupon_rate": coupon, "freq": freq, "daycount": dc,
        "maturity": maturity, "rating": np.array(RATINGS)[r], "sector": np.array(SECTORS)[s],
        "size_mm": size_mm, "tenor_yrs": [tenor_years(m, valuation) for m in maturity],
        "days_since_trade": days, "bid_ask_bps": bid_ask, "last_trade_spread_bps": last,
        "fair_spread_bps": fair, "y_spread_bps": y,
    })


def split_by_issuer(df: pd.DataFrame, fractions=(0.55, 0.20, 0.25), seed: int = 0):
    """Issuer-disjoint train / calibration / test split (no issuer leakage)."""
    rng = np.random.default_rng(seed + 10_000)
    ids = rng.permutation(df["issuer_id"].unique())
    n1 = int(len(ids) * fractions[0])
    n2 = n1 + int(len(ids) * fractions[1])
    parts = [ids[:n1], ids[n1:n2], ids[n2:]]
    return tuple(df[df["issuer_id"].isin(p)].reset_index(drop=True) for p in parts)
