import unittest

import numpy as np

from tests import _fixtures  # noqa: F401
from illiq.conformal import MondrianConformal


class ConformalTests(unittest.TestCase):
    def test_finite_sample_coverage_guarantee_iid(self):
        rng = np.random.default_rng(0)
        n, trials, cov = 100, 400, []
        for _ in range(trials):
            cc = MondrianConformal([]).fit(rng.exponential(size=n), np.zeros(n))
            q = cc.q(0.1, 0)
            cov.append(np.mean(rng.exponential(size=2000) <= q))
        # theory: E[coverage] = ceil((n+1)(1-a))/(n+1) = 91/101 ~ 0.901 (>= 0.9)
        self.assertGreaterEqual(np.mean(cov), 0.895)
        self.assertLess(np.mean(cov), 0.915)

    def test_quantile_monotone_in_alpha(self):
        rng = np.random.default_rng(1)
        cc = MondrianConformal([0.5]).fit(rng.exponential(size=500), rng.random(500))
        qs = [cc.q(a, 1) for a in (0.5, 0.2, 0.1, 0.05)]
        self.assertEqual(qs, sorted(qs))

    def test_small_bucket_falls_back_to_pooled(self):
        scores = np.arange(1.0, 201.0)
        illiq = np.r_[np.zeros(195), np.ones(5)]
        cc = MondrianConformal([0.5], min_n=30).fit(scores, illiq)
        self.assertEqual(cc.q(0.1, 1), cc.q(0.1, 0) if False else float(np.sort(scores)[int(np.ceil(201 * 0.9)) - 1]))

    def test_insufficient_calibration_gives_infinite_interval_not_a_false_guarantee(self):
        cc = MondrianConformal([], min_n=1).fit(np.arange(1.0, 6.0), np.zeros(5))
        self.assertEqual(cc.q(0.05, 0), float("inf"))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            MondrianConformal([]).fit(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            MondrianConformal([]).fit(np.array([1.0, np.nan]), np.zeros(2))
        cc = MondrianConformal([]).fit(np.arange(1.0, 50.0), np.zeros(49))
        for a in (0.0, 1.0, -0.1):
            with self.assertRaises(ValueError):
                cc.q(a, 0)


if __name__ == "__main__":
    unittest.main()
