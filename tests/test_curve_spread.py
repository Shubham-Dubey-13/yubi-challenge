import unittest
from datetime import date, timedelta

import numpy as np

from tests import _fixtures  # noqa: F401
from illiq.bond import Bond
from illiq.curve import NelsonSiegel
from illiq.pricing import (build_cashflows, clean_from_spread, clean_from_spread_batch,
                           spread_from_clean, stack_cashflows)
from illiq.schedule import adjust_following

VAL = date(2026, 6, 30)


class CurveTests(unittest.TestCase):
    def test_limits_and_discount_bounds(self):
        c = NelsonSiegel()
        self.assertAlmostEqual(float(c.zero(0.0)), c.beta0 + c.beta1, places=8)
        self.assertAlmostEqual(float(c.zero(1e6)), c.beta0, places=6)
        d = c.discount(np.linspace(0.01, 30, 200))
        self.assertTrue(np.all((d > 0) & (d < 1)) and np.all(np.diff(d) < 0))

    def test_invalid_tau(self):
        with self.assertRaises(ValueError):
            NelsonSiegel(tau=0.0)

    def test_zero_coupon_spread_price_closed_form(self):
        c, mat = NelsonSiegel(), date(2031, 7, 1)
        cf = build_cashflows(Bond(0.0, 1, mat), VAL)
        t = (adjust_following(mat) - VAL).days / 365.0
        for s in (0.0, 0.01, 0.05):
            self.assertAlmostEqual(clean_from_spread(cf, c, s), 100 * np.exp(-(float(c.zero(t)) + s) * t), places=10)

    def test_price_decreasing_in_spread_and_roundtrip(self):
        c = NelsonSiegel()
        cf = build_cashflows(Bond(0.09, 2, date(2033, 12, 15)), VAL)
        ss = np.linspace(0, 0.1, 50)
        p = [clean_from_spread(cf, c, s) for s in ss]
        self.assertTrue(all(a > b for a, b in zip(p, p[1:])))
        for s in (0.0, 0.0123, 0.05, 0.2):
            self.assertAlmostEqual(spread_from_clean(cf, c, clean_from_spread(cf, c, s)), s, delta=1e-12)

    def test_batch_scalar_exact_parity(self):
        c = NelsonSiegel()
        rng = np.random.default_rng(3)
        bonds = [Bond(float(rng.uniform(0.02, 0.15)), int(rng.choice([1, 2, 4])),
                      VAL + timedelta(days=int(rng.integers(100, 5000)))) for _ in range(200)]
        cfs = [build_cashflows(b, VAL) for b in bonds]
        s = rng.uniform(0.001, 0.08, size=200)
        batch = clean_from_spread_batch(stack_cashflows(cfs), c, s)
        scalar = np.array([clean_from_spread(cf, c, x) for cf, x in zip(cfs, s)])
        self.assertLess(np.max(np.abs(batch - scalar)), 1e-10)


if __name__ == "__main__":
    unittest.main()
