import copy
import unittest
from datetime import date

import numpy as np

from tests import _fixtures
from illiq.bond import Bond
from illiq.engine import IlliqPricer
from illiq.evaluate import binomial_tol, bucket_coverage, coverage
from illiq.synth import generate_market, split_by_issuer

LEVELS = (0.5, 0.8, 0.9, 0.95)
OBS = {"rating": "BBB", "sector": "Financials", "size_mm": 40, "days_since_trade": 75,
       "bid_ask_bps": 55, "last_trade_spread_bps": 260}
BOND = Bond(0.095, 2, date(2031, 3, 15))


class EngineInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng, cls.tr, cls.ca, cls.te = _fixtures.fitted()

    def test_no_issuer_leakage_between_splits(self):
        sets = [set(d["issuer_id"]) for d in (self.tr, self.ca, self.te)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_marginal_coverage_within_binomial_tolerance(self):
        y = self.te["y_spread_bps"].to_numpy()
        for lv in LEVELS:
            _, lo, hi, _ = self.eng.spread_interval(self.te, lv)
            self.assertAlmostEqual(coverage(y, lo, hi), lv, delta=binomial_tol(lv, len(y)), msg=f"level {lv}")

    def test_per_bucket_coverage_is_not_hidden_by_the_average(self):
        y = self.te["y_spread_bps"].to_numpy()
        for lv in LEVELS:
            _, lo, hi, b = self.eng.spread_interval(self.te, lv)
            for k, c in enumerate(bucket_coverage(y, lo, hi, b, self.eng.n_buckets)):
                n = int((b == k).sum())
                self.assertAlmostEqual(c, lv, delta=binomial_tol(lv, n), msg=f"level {lv} bucket {k}")

    def test_interval_ordering_and_nesting(self):
        prev = None
        for lv in LEVELS:
            s, lo, hi, _ = self.eng.spread_interval(self.te, lv)
            self.assertTrue(np.all((lo < s) & (s < hi)) and np.all(np.isfinite(hi)))
            if prev is not None:
                self.assertTrue(np.all(lo <= prev[0] + 1e-9) and np.all(hi >= prev[1] - 1e-9))
            prev = (lo, hi)

    def test_price_interval_ordering_and_coverage_parity_with_spread_space(self):
        out = self.eng.price_df(self.te, 0.9)
        self.assertTrue(np.all((out.price_lo < out.price) & (out.price < out.price_hi)))
        _, batch = self.eng.cashflow_batch(self.te)
        y_s = self.te["y_spread_bps"].to_numpy()
        y_p = self.eng.price_batch_from_spreads(batch, y_s)
        in_p = (y_p >= out.price_lo) & (y_p <= out.price_hi)
        in_s = (y_s >= out.spread_lo_bps) & (y_s <= out.spread_hi_bps)
        self.assertTrue(np.array_equal(in_p.to_numpy(), in_s.to_numpy()))   # monotone map preserves coverage

    def test_interval_width_grows_with_illiquidity(self):
        # Trend, not strict monotonicity: per-bucket conformal quantiles are estimated from ~180
        # points each, so adjacent buckets can swap (documented limitation, see SUBMISSION.md).
        s, lo, hi, b = self.eng.spread_interval(self.te, 0.9)
        w = np.array([np.median((hi - lo)[b == k] / s[b == k]) for k in range(self.eng.n_buckets)])
        self.assertGreater(w[2:].mean(), 1.10 * w[:2].mean())
        self.assertGreater(w[-1], w[0])

    def test_deterministic_refit_is_bit_identical(self):
        again = IlliqPricer(seed=0).fit(self.tr, self.ca)
        a, b = self.eng.price_df(self.te, 0.9), again.price_df(self.te, 0.9)
        self.assertTrue(np.array_equal(a.to_numpy(), b.to_numpy()))

    def test_predictions_never_depend_on_labels(self):
        before = self.eng.price_df(self.te, 0.9)
        t2 = self.te.copy()
        t2["y_spread_bps"] = 1.0
        t2["fair_spread_bps"] = 1.0
        self.assertTrue(np.array_equal(before.to_numpy(), self.eng.price_df(t2, 0.9).to_numpy()))

    def test_spread_is_monotone_in_rating(self):
        base = self.te.sample(150, random_state=1)
        mus = []
        for r in ("AAA", "AA", "A", "BBB", "BB", "B"):
            mu, _, _, _ = self.eng.predict_log(base.assign(rating=r))
            mus.append(mu)
        self.assertTrue(np.all(np.diff(np.vstack(mus), axis=0) >= -1e-12))

    def test_dispersion_is_monotone_in_bid_ask(self):
        base = self.te.sample(150, random_state=2)
        sg = [self.eng.predict_log(base.assign(bid_ask_bps=v))[1] for v in (5, 10, 20, 40, 80, 150)]
        self.assertTrue(np.all(np.diff(np.vstack(sg), axis=0) >= -1e-12))

    def test_single_bond_path_matches_batch_path(self):
        rows = self.te.sample(25, random_state=4)
        batch = self.eng.price_df(rows, 0.9)
        for (_, r), (_, o) in zip(rows.iterrows(), batch.iterrows()):
            last = None if np.isnan(r.last_trade_spread_bps) else float(r.last_trade_spread_bps)
            res = self.eng.price(Bond(float(r.coupon_rate), int(r.freq), r.maturity, r.daycount),
                                 {"rating": r.rating, "sector": r.sector, "size_mm": float(r.size_mm),
                                  "days_since_trade": float(r.days_since_trade),
                                  "bid_ask_bps": float(r.bid_ask_bps), "last_trade_spread_bps": last}, 0.9)
            self.assertAlmostEqual(res.clean_price, o.price, places=8)
            self.assertAlmostEqual(res.price_lo, o.price_lo, places=8)
            self.assertAlmostEqual(res.price_hi, o.price_hi, places=8)

    def test_adversarial_out_of_range_inputs_stay_finite_and_ordered(self):
        cases = [
            {**OBS, "days_since_trade": 720, "last_trade_spread_bps": None},
            {**OBS, "size_mm": 0.1, "bid_ask_bps": 1000},
            {**OBS, "rating": "B", "size_mm": 5000, "bid_ask_bps": 1, "days_since_trade": 0},
            {**OBS, "last_trade_spread_bps": 5000},
        ]
        for o in cases:
            for mat in (date(2026, 7, 15), date(2031, 3, 15), date(2056, 6, 30)):
                r = self.eng.price(Bond(0.09, 2, mat), o)
                vals = [r.clean_price, r.price_lo, r.price_hi, r.ytm, r.modified_duration]
                self.assertTrue(all(np.isfinite(vals)), msg=f"{o} {mat}")
                self.assertLess(r.price_lo, r.clean_price)
                self.assertLess(r.clean_price, r.price_hi)

    def test_invalid_inputs_are_rejected_loudly(self):
        bad = [{**OBS, "rating": "ZZZ"}, {**OBS, "sector": "Crypto"}, {**OBS, "size_mm": 0},
               {**OBS, "days_since_trade": -1}, {**OBS, "bid_ask_bps": float("nan")},
               {**OBS, "last_trade_spread_bps": -3.0}, {**OBS, "bid_ask_bps": 0}]
        for o in bad:
            with self.assertRaises(ValueError, msg=str(o)):
                self.eng.price(BOND, o)
        with self.assertRaises(ValueError):
            self.eng.price(Bond(0.09, 2, date(2026, 6, 30)), OBS)   # matured

    def test_result_carries_explanations(self):
        r = self.eng.price(BOND, OBS)
        self.assertIn(r.confidence, ("HIGH", "MEDIUM", "LOW"))
        self.assertTrue(any("stale" in d for d in r.drivers))


class RegimeShiftStress(unittest.TestCase):
    def test_static_calibration_degrades_and_recalibration_restores_coverage(self):
        eng = copy.deepcopy(_fixtures.fitted()[0])
        m = generate_market(1500, 500, spread_mult=1.4, extra_bps=20.0, noise_mult=1.8)
        window, _, test = split_by_issuer(m, fractions=(0.12, 0.0, 0.88), seed=0)
        y = test["y_spread_bps"].to_numpy()
        _, lo, hi, _ = eng.spread_interval(test, 0.9)
        self.assertLess(coverage(y, lo, hi), 0.7)           # the shift is real and hurts static intervals
        eng.recalibrate(window, recenter=True)
        _, lo, hi, _ = eng.spread_interval(test, 0.9)
        self.assertAlmostEqual(coverage(y, lo, hi), 0.9, delta=0.05)


class SyntheticMarket(unittest.TestCase):
    def test_generator_deterministic_and_clean(self):
        a, b = generate_market(300, 5), generate_market(300, 5)
        self.assertTrue(a.equals(b))
        self.assertTrue((a.y_spread_bps > 0).all() and a.y_spread_bps.notna().all())
        self.assertFalse(a.equals(generate_market(300, 6)))


if __name__ == "__main__":
    unittest.main()
