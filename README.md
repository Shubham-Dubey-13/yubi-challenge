# IlliqPrice: illiquid fixed-income valuation with calibrated uncertainty

Yubi Engineering Campus Challenge, **Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration**.

Prices non-actively-traded bonds and returns a **point price plus a prediction interval with a
finite-sample coverage guarantee**, together with plain-language reasons for how much to trust the mark.

## Run (one command, ~20 s)

```bash
make run          # or:  docker build -t yubi-illiq . && docker run --rm yubi-illiq
make test         # 48 unit / edge-case / invariant / stress tests (~14 s)
make serve        # JSON HTTP API on http://127.0.0.1:8000 (/health, /price, /price/batch)
```

`make run` generates a synthetic market, trains, calibrates, benchmarks against three baselines,
runs a regime-shift stress test and a robustness grid, measures latency, writes
`reports/benchmark.{md,json}` and prints a sample single-bond valuation.

Price your own bond (JSON with `bond` and `obs` keys; see `src/illiq/cli.py::SAMPLE`), or fit on a real CSV:

```bash
PYTHONPATH=src python3 -m illiq.cli price --bond mybond.json --level 0.9
PYTHONPATH=src python3 -m illiq.cli price --bond mybond.json --csv market.csv
```

## Execution flow

```
term sheet --> schedule.py --> pricing.py (cash flows, accrued, yield, duration)
observables --> features.py --> model.py (log-spread f(x), scale sigma(x))
                                   |
calibration set --> conformal.py (normalised Mondrian split-conformal, q per illiquidity bucket)
                                   |
spread interval [f -/+ q*sigma] --> curve.py (Nelson-Siegel z-spread pricing, monotone) --> price interval
```

* `daycount.py`  30/360 US, ACT/360, ACT/365F, ACT/ACT ISDA
* `schedule.py`  backward coupon generation, end-of-month aware, weekend-following adjustment
* `pricing.py`   street-convention yield pricing, accrued, stub coupons, duration/convexity, z-spread pricing, vectorised batch kernel
* `curve.py`     Nelson-Siegel reference curve
* `synth.py`     synthetic illiquid market with a known latent fair spread and regime-shift knobs
* `model.py`     gradient boosting with monotonic constraints; scale model trained on out-of-fold residuals
* `conformal.py` normalised split-conformal with Mondrian buckets and small-bucket fallback
* `engine.py`    orchestration, single-bond and batch paths, adaptive recalibration
* `api.py`       stdlib JSON HTTP API (`/health`, `/price`, `/price/batch`)
* `loader.py`    real-data CSV loader with boundary schema validation
* `baselines.py` last trade, rating median, matrix pricing
* `benchmark.py` / `evaluate.py`  metrics, calibration curve, ablations, cluster bootstrap, stress, performance

## Key design points

1. **Model the spread, not the price.** Removes rate and pull-to-par effects; the pricing map is monotone, so
   coverage in spread space equals coverage in price space (asserted in tests).
2. **Issuer-disjoint train / calibration / test splits.** No leakage.
3. **Conformal, not a hand-tuned multiplier.** Intervals have finite-sample coverage under exchangeability;
   calibration is bucketed by illiquidity so coverage is checked where it matters, not just on average.
4. **Honest about distribution shift.** Static intervals fail under a regime shift (stress test shows how badly);
   `IlliqPricer.recalibrate()` restores coverage from a small fresh labelled window.

## Data and limitations (read this)

Real illiquid-bond marks are not available offline, so the benchmark uses a **documented synthetic market**
(`synth.py`). Absolute numbers therefore describe the method on that market, not real-world performance.
`src/illiq/benchmark.py` also runs a robustness grid across seeds and noise levels. A loader for real CSVs
only needs the columns in `synth.generate_market`.

Pinned versions: see `requirements.txt` (exact, including transitive dependencies).
