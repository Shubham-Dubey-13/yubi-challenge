"""Orchestration: term sheet + observables -> price, yield, risk, calibrated interval."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .bond import Bond
from .conformal import MondrianConformal
from .curve import NelsonSiegel
from .features import encode_inputs, feature_matrix
from .model import SpreadModel
from .pricing import (build_cashflows, clean_from_spread, clean_from_spread_batch,
                      risk_measures, stack_cashflows, yield_from_clean)
from .synth import VAL_DATE

BPS = 1e4


@dataclass
class PricingResult:
    level: float
    spread_bps: float
    spread_lo_bps: float
    spread_hi_bps: float
    clean_price: float
    price_lo: float
    price_hi: float
    dirty_price: float
    accrued: float
    ytm: float
    modified_duration: float
    convexity: float
    illiquidity_bucket: int
    confidence: str
    drivers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class IlliqPricer:
    def __init__(self, curve: NelsonSiegel | None = None, valuation: date = VAL_DATE, seed: int = 0,
                 min_bucket: int = 30, n_buckets: int = 4):
        self.curve = curve or NelsonSiegel()
        self.valuation = valuation
        self.seed, self.min_bucket, self.n_buckets = seed, min_bucket, n_buckets
        self.log_shift = 0.0
        self.fitted = False

    # ------------------------------------------------------------------ input
    def _encode(self, df: pd.DataFrame):
        last = [None if pd.isna(v) else float(v) for v in df["last_trade_spread_bps"]]
        arrs = encode_inputs(df["rating"], df["sector"], df["tenor_yrs"], df["size_mm"],
                             df["days_since_trade"], df["bid_ask_bps"], last)
        return feature_matrix(*arrs)

    def predict_log(self, df: pd.DataFrame):
        """(mu, sigma, illiq, bucket) in log-spread space. Never touches labels."""
        X, illiq = self._encode(df)
        mu, sigma = self.model.predict(X)
        return mu + self.log_shift, sigma, illiq, self.conformal.bucket(illiq)

    # -------------------------------------------------------------------- fit
    def fit(self, train: pd.DataFrame, calib: pd.DataFrame) -> "IlliqPricer":
        X, illiq = self._encode(train)
        self.model = SpreadModel(seed=self.seed).fit(
            X, np.log(train["y_spread_bps"].to_numpy()), train["issuer_id"].to_numpy())
        edges = np.quantile(illiq, np.linspace(0, 1, self.n_buckets + 1)[1:-1])
        self.conformal = MondrianConformal(edges, min_n=self.min_bucket)
        self.train_sigma_median = float(np.median(self.model.predict(X)[1]))
        self.fitted = True
        self._calibrate(calib)
        return self

    def _calibrate(self, df: pd.DataFrame) -> None:
        mu, sigma, illiq, _ = self.predict_log(df)
        scores = np.abs(np.log(df["y_spread_bps"].to_numpy()) - mu) / sigma
        self.conformal.fit(scores, illiq)

    def recalibrate(self, window: pd.DataFrame, recenter: bool = True) -> None:
        """Adaptive recalibration on a fresh labelled window (regime shift / drift)."""
        self.log_shift = 0.0
        if recenter:
            mu, _, _, _ = self.predict_log(window)
            self.log_shift = float(np.median(np.log(window["y_spread_bps"].to_numpy()) - mu))
        self._calibrate(window)

    # ---------------------------------------------------------------- predict
    def spread_interval(self, df: pd.DataFrame, level: float):
        """(point, lo, hi) spreads in bps and the illiquidity bucket."""
        mu, sigma, _, b = self.predict_log(df)
        q = self.conformal.quantiles(1.0 - level, b)
        return np.exp(mu), np.exp(mu - q * sigma), np.exp(mu + q * sigma), b

    def cashflow_batch(self, df: pd.DataFrame):
        cfs = [build_cashflows(_bond(r), self.valuation) for r in df.itertuples(index=False)]
        return cfs, stack_cashflows(cfs)

    def price_batch_from_spreads(self, batch, spread_bps) -> np.ndarray:
        return clean_from_spread_batch(batch, self.curve, np.asarray(spread_bps) / BPS)

    def price_df(self, df: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
        _, batch = self.cashflow_batch(df)
        s, lo, hi, b = self.spread_interval(df, level)
        out = pd.DataFrame({"spread_bps": s, "spread_lo_bps": lo, "spread_hi_bps": hi, "bucket": b})
        out["price"] = self.price_batch_from_spreads(batch, s)
        out["price_lo"] = self.price_batch_from_spreads(batch, hi)   # higher spread => lower price
        out["price_hi"] = self.price_batch_from_spreads(batch, lo)
        return out

    def price(self, bond: Bond, obs: dict, level: float = 0.9) -> PricingResult:
        """Price one bond. obs keys: rating, sector, size_mm, days_since_trade, bid_ask_bps,
        and optionally last_trade_spread_bps."""
        from .features import tenor_years
        row = pd.DataFrame([{
            "rating": obs["rating"], "sector": obs["sector"], "size_mm": obs["size_mm"],
            "tenor_yrs": tenor_years(bond.maturity, self.valuation),
            "days_since_trade": obs["days_since_trade"], "bid_ask_bps": obs["bid_ask_bps"],
            "last_trade_spread_bps": obs.get("last_trade_spread_bps"),
        }])
        cf = build_cashflows(bond, self.valuation)
        mu, sigma, _, b = self.predict_log(row)          # single model evaluation
        q = float(self.conformal.quantiles(1.0 - level, b)[0])
        mu, sg, b = float(mu[0]), float(sigma[0]), int(b[0])
        s, lo, hi = np.exp(mu), np.exp(mu - q * sg), np.exp(mu + q * sg)
        p = clean_from_spread(cf, self.curve, s / BPS)
        p_lo, p_hi = clean_from_spread(cf, self.curve, hi / BPS), clean_from_spread(cf, self.curve, lo / BPS)
        ytm = yield_from_clean(cf, p)
        rm = risk_measures(cf, ytm)
        return PricingResult(
            level=level, spread_bps=s, spread_lo_bps=lo, spread_hi_bps=hi, clean_price=p,
            price_lo=p_lo, price_hi=p_hi, dirty_price=p + cf.accrued,
            accrued=cf.accrued, ytm=ytm, modified_duration=rm["modified_duration"],
            convexity=rm["convexity"], illiquidity_bucket=b,
            confidence=_tier(p, p_lo, p_hi), drivers=self._drivers(obs, b, sg))

    def _drivers(self, obs: dict, bucket: int, sigma: float) -> list[str]:
        d = []
        if obs.get("last_trade_spread_bps") is None:
            d.append("no usable last-trade price")
        if obs["days_since_trade"] >= 60:
            d.append(f"stale last trade ({obs['days_since_trade']:.0f} days)")
        if obs["bid_ask_bps"] >= 40:
            d.append(f"wide bid-ask ({obs['bid_ask_bps']:.0f} bps)")
        if obs["size_mm"] < 25:
            d.append("small issue size")
        if sigma > 1.5 * self.train_sigma_median:
            d.append("high model dispersion for this profile")
        d.append(f"illiquidity bucket {bucket + 1}/{self.n_buckets}")
        return d


def _bond(r) -> Bond:
    return Bond(coupon_rate=float(r.coupon_rate), freq=int(r.freq), maturity=r.maturity,
                daycount=r.daycount)


def _tier(p: float, lo: float, hi: float) -> str:
    """Presentation-layer label from relative 90%-interval width (thresholds are conventions)."""
    w = (hi - lo) / p
    return "HIGH" if w < 0.02 else "MEDIUM" if w < 0.06 else "LOW"
