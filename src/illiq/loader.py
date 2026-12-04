"""Real-data CSV loader with strict boundary schema validation."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .bond import Bond
from .features import encode_inputs, tenor_years
from .synth import VAL_DATE

REQUIRED_COLUMNS = (
    "issuer_id",
    "coupon_rate",
    "freq",
    "daycount",
    "maturity",
    "rating",
    "sector",
    "size_mm",
    "days_since_trade",
    "bid_ask_bps",
    "y_spread_bps",
)


def load_market_csv(path: str | Path, valuation: date = VAL_DATE) -> pd.DataFrame:
    """Load a bond-market CSV and validate its schema and domain invariants."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV file not found: {p}")

    df = pd.read_csv(p)
    if df.empty:
        raise ValueError("CSV file is empty")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    if df["issuer_id"].isna().any():
        raise ValueError("issuer_id must not contain missing values")

    out = df.copy()
    try:
        out["maturity"] = [
            v if isinstance(v, date) else date.fromisoformat(str(v).strip())
            for v in out["maturity"]
        ]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid maturity date in CSV: {exc}") from None

    for idx, row in out.iterrows():
        try:
            bond = Bond(
                coupon_rate=float(row["coupon_rate"]),
                freq=int(row["freq"]),
                maturity=row["maturity"],
                daycount=str(row["daycount"]),
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"row {idx}: invalid bond term sheet: {exc}") from None
        if bond.maturity <= valuation:
            raise ValueError(f"row {idx}: maturity {bond.maturity} must be after valuation {valuation}")

    out["tenor_yrs"] = [tenor_years(m, valuation) for m in out["maturity"]]

    if "last_trade_spread_bps" not in out.columns:
        out["last_trade_spread_bps"] = np.nan
    last = [None if pd.isna(v) else float(v) for v in out["last_trade_spread_bps"]]

    encode_inputs(
        out["rating"].astype(str),
        out["sector"].astype(str),
        out["tenor_yrs"],
        out["size_mm"],
        out["days_since_trade"],
        out["bid_ask_bps"],
        last,
    )

    y_spread = pd.to_numeric(out["y_spread_bps"], errors="coerce")
    if y_spread.isna().any() or not np.all(np.isfinite(y_spread)) or (y_spread <= 0).any():
        raise ValueError("y_spread_bps must be finite and > 0")
    out["y_spread_bps"] = y_spread.astype(float)

    for col in ("coupon_rate", "size_mm", "days_since_trade", "bid_ask_bps"):
        out[col] = out[col].astype(float)
    out["freq"] = out["freq"].astype(int)
    out["daycount"] = out["daycount"].astype(str)
    out["rating"] = out["rating"].astype(str)
    out["sector"] = out["sector"].astype(str)
    return out.reset_index(drop=True)
