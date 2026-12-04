"""Deterministic pricing core: cash flows, yield pricing, risk, spread (z-spread) pricing.

Conventions (documented, fixed):
* Coupon amount per period = face * coupon_rate / freq (independent of day-count).
* Day-count drives (a) accrued interest and (b) the fractional first period w.
* Yield pricing: street convention, periodic compounding at `freq`,
  dirty = sum CF_k / (1 + y/f)^(w + k), k = 0..n-1; clean = dirty - accrued.
* Curve pricing: discount factor exp(-(z(t) + s) t), t = ACT/365F years to the
  weekend-adjusted payment date; s is the z-spread (decimal).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from .bond import Bond
from .curve import NelsonSiegel
from .daycount import year_fraction
from .schedule import adjust_following, coupon_schedule


@dataclass(frozen=True)
class CashFlows:
    times: np.ndarray     # ACT/365F years from valuation to (adjusted) payment date
    amounts: np.ndarray   # cash amounts (last includes principal)
    exps: np.ndarray      # periodic-compounding exponents w + k
    freq: int
    accrued: float


def build_cashflows(bond: Bond, valuation: date) -> CashFlows:
    sch = coupon_schedule(bond, valuation)
    f = bond.freq
    c = bond.face * bond.coupon_rate / f
    period_yf = year_fraction(sch.prev, sch.nxt, bond.daycount)
    elapsed = year_fraction(sch.prev, valuation, bond.daycount) / period_yf
    n = len(sch.pay_dates)
    amounts = np.full(n, c, dtype=float)
    if bond.issue_date is not None and bond.issue_date > sch.prev:
        # short first coupon (stub): accrues from issue date
        amounts[0] = c * year_fraction(bond.issue_date, sch.nxt, bond.daycount) / period_yf
        accrued = c * year_fraction(bond.issue_date, valuation, bond.daycount) / period_yf
    else:
        accrued = c * elapsed
    amounts[-1] += bond.face
    w = 1.0 - elapsed
    exps = w + np.arange(n, dtype=float)
    times = np.array([(adjust_following(d) - valuation).days / 365.0 for d in sch.pay_dates])
    return CashFlows(times=times, amounts=amounts, exps=exps, freq=f, accrued=float(accrued))


# ----------------------------------------------------------------- yield space
def _disc(cf: CashFlows, y: float) -> float:
    d = 1.0 + y / cf.freq
    if d <= 0.0:
        raise ValueError("yield too negative for periodic compounding")
    return d


def dirty_from_yield(cf: CashFlows, y: float) -> float:
    return float(np.sum(cf.amounts / _disc(cf, y) ** cf.exps))


def clean_from_yield(cf: CashFlows, y: float) -> float:
    return dirty_from_yield(cf, y) - cf.accrued


def yield_from_clean(cf: CashFlows, clean: float) -> float:
    if not clean > 0:
        raise ValueError("clean price must be positive")

    def g(y: float) -> float:
        return clean_from_yield(cf, y) - clean

    lo, hi = -0.5, 2.0
    while g(hi) > 0 and hi < 64.0:
        hi *= 2.0
    if g(lo) < 0 or g(hi) > 0:
        raise ValueError("no yield reproduces this price")
    return float(brentq(g, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=200))


def risk_measures(cf: CashFlows, y: float) -> dict[str, float]:
    d = _disc(cf, y)
    pv = cf.amounts / d ** cf.exps
    dirty = float(pv.sum())
    t = cf.exps / cf.freq
    mac = float((t * pv).sum() / dirty)
    conv = float((pv * cf.exps * (cf.exps + 1.0)).sum() / (dirty * d ** 2 * cf.freq ** 2))
    return {"macaulay_duration": mac, "modified_duration": mac / d, "convexity": conv}


# ---------------------------------------------------------------- spread space
def dirty_from_spread(cf: CashFlows, curve: NelsonSiegel, s: float) -> float:
    return float(np.sum(cf.amounts * np.exp(-(curve.zero(cf.times) + s) * cf.times)))


def clean_from_spread(cf: CashFlows, curve: NelsonSiegel, s: float) -> float:
    return dirty_from_spread(cf, curve, s) - cf.accrued


def spread_from_clean(cf: CashFlows, curve: NelsonSiegel, clean: float) -> float:
    if not clean > 0:
        raise ValueError("clean price must be positive")

    def g(s: float) -> float:
        return clean_from_spread(cf, curve, s) - clean

    lo, hi = -0.05, 10.0
    if g(lo) < 0 or g(hi) > 0:
        raise ValueError("no spread reproduces this price")
    return float(brentq(g, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=300))


@dataclass(frozen=True)
class CashFlowBatch:
    """Zero-padded (N, K) cash-flow matrices for vectorised pricing."""
    times: np.ndarray
    amounts: np.ndarray
    accrued: np.ndarray


def stack_cashflows(cfs: list[CashFlows]) -> CashFlowBatch:
    n, k = len(cfs), max(len(c.times) for c in cfs)
    T = np.zeros((n, k))
    A = np.zeros((n, k))
    for i, c in enumerate(cfs):
        T[i, : len(c.times)] = c.times
        A[i, : len(c.amounts)] = c.amounts
    return CashFlowBatch(T, A, np.array([c.accrued for c in cfs]))


def clean_from_spread_batch(batch: CashFlowBatch, curve: NelsonSiegel, s) -> np.ndarray:
    """Vectorised clean price for spreads s (decimal), shape (N,)."""
    s = np.asarray(s, dtype=float)
    z = curve.zero(batch.times)
    return (batch.amounts * np.exp(-(z + s[:, None]) * batch.times)).sum(axis=1) - batch.accrued
