import random
import unittest
from datetime import date, timedelta

from tests import _fixtures  # noqa: F401  (sets sys.path)
from illiq.daycount import DayCount, thirty_360_us_days, year_fraction


class DayCountTests(unittest.TestCase):
    def test_30_360_known_values(self):
        self.assertEqual(thirty_360_us_days(date(2023, 2, 28), date(2023, 3, 31)), 30)   # Feb EOM rule
        self.assertEqual(thirty_360_us_days(date(2024, 1, 31), date(2024, 3, 31)), 60)
        self.assertEqual(thirty_360_us_days(date(2024, 1, 1), date(2025, 1, 1)), 360)

    def test_act_act_leap_year_exact(self):
        self.assertEqual(year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_ACT_ISDA), 1.0)
        yf = year_fraction(date(2023, 7, 1), date(2024, 7, 1), DayCount.ACT_ACT_ISDA)
        self.assertAlmostEqual(yf, 184 / 365 + 182 / 366, places=12)

    def test_simple_conventions(self):
        a, b = date(2026, 1, 1), date(2026, 7, 1)   # 181 days
        self.assertAlmostEqual(year_fraction(a, b, "ACT/360"), 181 / 360)
        self.assertAlmostEqual(year_fraction(a, b, "ACT/365F"), 181 / 365)

    def test_additivity_and_antisymmetry_randomised(self):
        rng = random.Random(7)
        base = date(2000, 1, 1)
        for _ in range(400):
            ds = sorted(base + timedelta(days=rng.randint(0, 9000)) for _ in range(3))
            for conv in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
                s = year_fraction(ds[0], ds[1], conv) + year_fraction(ds[1], ds[2], conv)
                self.assertAlmostEqual(s, year_fraction(ds[0], ds[2], conv), places=12)
            for conv in DayCount:
                self.assertAlmostEqual(year_fraction(ds[0], ds[2], conv), -year_fraction(ds[2], ds[0], conv), places=12)
                self.assertGreaterEqual(year_fraction(ds[0], ds[2], conv), 0.0)


if __name__ == "__main__":
    unittest.main()
