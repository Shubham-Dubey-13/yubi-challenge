"""Coupon schedule generation (backward from maturity, end-of-month aware)."""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

from .bond import Bond


@dataclass(frozen=True)
class Schedule:
    prev: date                  # nominal previous coupon date (<= valuation)
    nxt: date                   # next coupon date (> valuation)
    pay_dates: tuple[date, ...]  # all unadjusted future coupon dates, last = maturity


def _month_end(y: int, m: int) -> int:
    return calendar.monthrange(y, m)[1]


def is_month_end(d: date) -> bool:
    return d.day == _month_end(d.year, d.month)


def _shift(maturity: date, months_back: int, eom: bool) -> date:
    total = maturity.year * 12 + (maturity.month - 1) - months_back
    y, m = divmod(total, 12)
    m += 1
    last = _month_end(y, m)
    return date(y, m, last if eom else min(maturity.day, last))


def adjust_following(d: date) -> date:
    """Weekend 'following' adjustment (no holiday calendar: documented simplification)."""
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def coupon_schedule(bond: Bond, valuation: date) -> Schedule:
    if bond.maturity <= valuation:
        raise ValueError("bond has matured on or before the valuation date")
    if bond.issue_date is not None and valuation < bond.issue_date:
        raise ValueError("valuation date precedes issue date (when-issued not supported)")
    step = 12 // bond.freq
    eom = is_month_end(bond.maturity)
    dates = [bond.maturity]
    k = 1
    while True:
        d = _shift(bond.maturity, k * step, eom)
        if d <= valuation:
            prev = d
            break
        dates.append(d)
        k += 1
    dates.sort()
    return Schedule(prev=prev, nxt=dates[0], pay_dates=tuple(dates))
