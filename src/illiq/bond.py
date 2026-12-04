"""Bond term-sheet container with strict validation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .daycount import DayCount

VALID_FREQ = (1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    coupon_rate: float          # annual, decimal (0.095 = 9.5%)
    freq: int                   # coupons per year
    maturity: date
    daycount: DayCount = DayCount.THIRTY_360_US
    face: float = 100.0
    issue_date: date | None = None   # only needed for a short first coupon (stub)

    def __post_init__(self) -> None:
        object.__setattr__(self, "daycount", DayCount(self.daycount))
        if not (isinstance(self.coupon_rate, (int, float)) and math.isfinite(self.coupon_rate)
                and 0.0 <= self.coupon_rate <= 1.0):
            raise ValueError(f"coupon_rate must be finite in [0, 1], got {self.coupon_rate!r}")
        if self.freq not in VALID_FREQ:
            raise ValueError(f"freq must be one of {VALID_FREQ}, got {self.freq!r}")
        if not (math.isfinite(self.face) and self.face > 0):
            raise ValueError(f"face must be positive, got {self.face!r}")
        if self.issue_date is not None and self.issue_date >= self.maturity:
            raise ValueError("issue_date must be before maturity")
