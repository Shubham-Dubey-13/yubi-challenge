import random
import unittest
from datetime import date, timedelta

import numpy as np

from tests import _fixtures  # noqa: F401
from illiq.bond import Bond
from illiq.daycount import DayCount
from illiq.pricing import (build_cashflows, clean_from_yield, dirty_from_yield, risk_measures,
                           yield_from_clean)
from illiq.schedule import adjust_following, coupon_schedule

VAL = date(2026, 6, 30)


class ScheduleTests(unittest.TestCase):
    def test_end_of_month_rolls_through_leap_february(self):
        s = coupon_schedule(Bond(0.08, 2, date(2025, 2, 28)), date(2024, 6, 15))
        self.assertEqual(s.prev, date(2024, 2, 29))
        self.assertEqual(s.pay_dates, (date(2024, 8, 31), date(2025, 2, 28)))

    def test_valuation_on_coupon_date_excludes_that_coupon(self):
        s = coupon_schedule(Bond(0.08, 2, date(2030, 6, 30)), VAL)
        self.assertEqual(s.prev, VAL)
        self.assertEqual(len(s.pay_dates), 8)
        self.assertEqual(s.nxt, date(2026, 12, 31))

    def test_rejects_matured_and_when_issued(self):
        with self.assertRaises(ValueError):
            coupon_schedule(Bond(0.08, 2, VAL), VAL)
        with self.assertRaises(ValueError):
            coupon_schedule(Bond(0.08, 2, date(2030, 6, 30), issue_date=date(2026, 8, 1)), VAL)

    def test_weekend_following(self):
        self.assertEqual(adjust_following(date(2026, 7, 4)), date(2026, 7, 6))   # Saturday -> Monday
        self.assertEqual(adjust_following(date(2026, 7, 6)), date(2026, 7, 6))

    def test_bond_validation(self):
        for kw in ({"coupon_rate": -0.01}, {"coupon_rate": float("nan")}, {"freq": 3}, {"face": 0}):
            args = {"coupon_rate": 0.05, "freq": 2, "maturity": date(2030, 1, 1), **kw}
            with self.assertRaises(ValueError):
                Bond(**args)


class PricingInvariants(unittest.TestCase):
    def test_par_bond_prices_at_100_on_coupon_date(self):
        for freq in (1, 2, 4):
            for dc in DayCount:
                for y in (0.03, 0.08, 0.15):
                    cf = build_cashflows(Bond(y, freq, date(2030, 6, 30), dc), VAL)
                    self.assertAlmostEqual(clean_from_yield(cf, y), 100.0, places=9)

    def test_zero_coupon_closed_form_parity(self):
        cf = build_cashflows(Bond(0.0, 2, date(2030, 6, 30)), VAL)
        for y in (0.0, 0.05, 0.2):
            self.assertAlmostEqual(clean_from_yield(cf, y), 100.0 / (1 + y / 2) ** 8, places=10)

    def test_price_strictly_decreasing_in_yield(self):
        cf = build_cashflows(Bond(0.07, 2, date(2033, 3, 15), DayCount.ACT_ACT_ISDA), VAL)
        ys = np.linspace(-0.02, 0.30, 80)
        p = [clean_from_yield(cf, y) for y in ys]
        self.assertTrue(all(a > b for a, b in zip(p, p[1:])))

    def test_yield_roundtrip_randomised(self):
        rng = random.Random(11)
        for _ in range(300):
            b = Bond(rng.uniform(0, 0.2), rng.choice([1, 2, 4, 12]), VAL + timedelta(days=rng.randint(200, 6000)),
                     rng.choice(list(DayCount)))
            cf = build_cashflows(b, VAL)
            y = rng.uniform(-0.01, 0.25)
            self.assertAlmostEqual(yield_from_clean(cf, clean_from_yield(cf, y)), y, delta=1e-10)

    def test_accrued_zero_on_coupon_date_and_half_mid_period(self):
        b = Bond(0.08, 2, date(2030, 6, 15))
        self.assertEqual(build_cashflows(b, date(2026, 6, 15)).accrued, 0.0)
        self.assertAlmostEqual(build_cashflows(b, date(2026, 9, 15)).accrued, 2.0, places=12)   # 0.5 * 4.0

    def test_dirty_price_drops_by_the_coupon_across_payment_date(self):
        b, y = Bond(0.08, 2, date(2030, 6, 15)), 0.08
        before = dirty_from_yield(build_cashflows(b, date(2026, 12, 14)), y)
        on = dirty_from_yield(build_cashflows(b, date(2026, 12, 15)), y)
        self.assertAlmostEqual(before - on, 4.0, delta=0.05)

    def test_short_first_coupon_stub(self):
        b = Bond(0.08, 2, date(2030, 6, 15), issue_date=date(2026, 10, 15))
        cf = build_cashflows(b, date(2026, 11, 15))
        self.assertAlmostEqual(cf.amounts[0], 4.0 * 60 / 180, places=12)
        self.assertAlmostEqual(cf.accrued, 4.0 * 30 / 180, places=12)

    def test_risk_measures_match_finite_differences(self):
        cf = build_cashflows(Bond(0.09, 2, date(2034, 9, 15), DayCount.ACT_365F), VAL)
        y, h = 0.085, 1e-5
        p0, up, dn = (clean_from_yield(cf, y + d) + cf.accrued for d in (0, h, -h))
        rm = risk_measures(cf, y)
        self.assertAlmostEqual(rm["modified_duration"], -(up - dn) / (2 * h) / p0, delta=1e-6)
        self.assertAlmostEqual(rm["convexity"], (up - 2 * p0 + dn) / h ** 2 / p0, delta=1e-3)

    def test_edge_cases_one_cashflow_left_and_negative_yield(self):
        cf = build_cashflows(Bond(0.06, 2, date(2026, 8, 31)), VAL)
        self.assertEqual(len(cf.amounts), 1)
        self.assertAlmostEqual(yield_from_clean(cf, clean_from_yield(cf, -0.004)), -0.004, delta=1e-10)
        with self.assertRaises(ValueError):
            yield_from_clean(cf, -5.0)


if __name__ == "__main__":
    unittest.main()
