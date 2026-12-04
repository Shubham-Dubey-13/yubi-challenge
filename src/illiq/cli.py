"""CLI:  run | benchmark | price --bond FILE.json | serve --port 8000"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from .api import create_server
from .benchmark import run_benchmark, to_markdown, write_reports
from .bond import Bond
from .engine import IlliqPricer
from .loader import load_market_csv
from .synth import generate_market, split_by_issuer

SAMPLE = {
    "bond": {"coupon_rate": 0.095, "freq": 2, "maturity": "2031-03-15", "daycount": "30/360"},
    "obs": {"rating": "BBB", "sector": "Financials", "size_mm": 40, "days_since_trade": 75,
            "bid_ask_bps": 55, "last_trade_spread_bps": 260},
}


def _engine(seed: int, csv_path: str | None = None) -> IlliqPricer:
    mkt = load_market_csv(csv_path) if csv_path else generate_market(2500, seed)
    tr, ca, _ = split_by_issuer(mkt, seed=seed)
    return IlliqPricer(seed=seed).fit(tr, ca)


def _price(eng: IlliqPricer, payload: dict, level: float) -> dict:
    b = dict(payload["bond"])
    b["maturity"] = date.fromisoformat(b["maturity"])
    if b.get("issue_date"):
        b["issue_date"] = date.fromisoformat(b["issue_date"])
    return eng.price(Bond(**b), payload["obs"], level=level).to_dict()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="illiq")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("run", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", default="reports")
        p.add_argument("--quick", action="store_true")
    p = sub.add_parser("price")
    p.add_argument("--bond", help="JSON file; omit to price a built-in sample")
    p.add_argument("--level", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csv", help="Optional market CSV file to fit/calibrate on")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--csv", help="Optional market CSV file to fit/calibrate on")
    a = ap.parse_args(argv)
    if a.cmd in (None, "run", "benchmark"):
        seed, out, quick = (getattr(a, k, d) for k, d in (("seed", 0), ("out", "reports"), ("quick", False)))
        rep = run_benchmark(seed=seed, quick=quick)
        write_reports(rep, out)
        print(to_markdown(rep))
        if a.cmd in (None, "run"):
            print("## Sample single-bond valuation\n")
            print(json.dumps(_price(_engine(seed), SAMPLE, 0.9), indent=2))
        return 0
    if a.cmd == "serve":
        srv = create_server(_engine(a.seed, a.csv), host=a.host, port=a.port)
        print(f"IlliqPrice API listening on http://{a.host}:{a.port}")
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
        return 0
    payload = json.load(open(a.bond)) if a.bond else SAMPLE
    try:
        print(json.dumps(_price(_engine(a.seed, a.csv), payload, a.level), indent=2))
    except (ValueError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
