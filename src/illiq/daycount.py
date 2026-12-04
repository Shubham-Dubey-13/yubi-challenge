"""Day-count conventions (pure functions, no I/O).

Supported: 30/360 US (NASD bond basis), ACT/360, ACT/365F, ACT/ACT (ISDA).
"""
from __future__ import annotations

from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360_US = "30/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT"


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _year_len(year: int) -> int:
    return 366 if is_leap(year) else 365


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == (29 if is_leap(d.year) else 28)


def thirty_360_us_days(d1: date, d2: date) -> int:
    """Day count under the US (NASD) 30/360 bond-basis rules, incl. Feb end-of-month."""
    dd1, dd2 = d1.day, d2.day
    if _is_last_day_of_feb(d1) and _is_last_day_of_feb(d2):
        dd2 = 30
    if _is_last_day_of_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def year_fraction(d1: date, d2: date, conv: DayCount | str) -> float:
    """Year fraction from d1 to d2 (negative if d1 > d2)."""
    conv = DayCount(conv)
    if d1 > d2:
        return -year_fraction(d2, d1, conv)
    if conv is DayCount.THIRTY_360_US:
        return thirty_360_us_days(d1, d2) / 360.0
    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    # ACT/ACT ISDA: split across calendar years, each over its own year length
    y1, y2 = d1.year, d2.year
    if y1 == y2:
        return (d2 - d1).days / _year_len(y1)
    first = (date(y1 + 1, 1, 1) - d1).days / _year_len(y1)
    last = (d2 - date(y2, 1, 1)).days / _year_len(y2)
    return first + (y2 - y1 - 1) + last
