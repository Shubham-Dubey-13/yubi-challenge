# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Shubham Dubey
**Institution & Roll Identifier:** VIT Chennai | 23BAI1344
**GitHub Repository Link:** https://github.com/Shubham-Dubey-13/yubi-challenge
**Target Commit Hash:** Frozen at submission commit (see coordinator submission)

## 1. Problem Definition
Illiquid bonds lack a reliable last price, yet desks need marks for valuation and collateral. A single number with false precision is dangerous. The engine must output a price **and** an interval whose stated confidence is statistically honest, widening when evidence is thin.

## 2. Solution Approach with Use Case
1. User supplies a term sheet (coupon, frequency, maturity, day-count) and observables (rating, sector, size, days since last trade, bid-ask, last-trade spread if any).
2. Engine builds the cash-flow schedule and accrued interest.
3. A learned model predicts the credit spread over a reference curve from liquid peers.
4. The spread is priced on the curve; a conformal layer turns it into a price interval.
5. Output: clean/dirty price, yield, duration, interval, confidence tier, and reasons ("stale last trade (75 days)", "wide bid-ask").

Trade-offs: *spread not price* (stable target; needs a curve); *conformal over Bayesian* (distribution-free guarantee, cheap; guarantee is marginal, so we bucket); *gradient boosting over deep nets* (small tabular data, monotone constraints, speed).

## 3. User Interface
CLI (`make run`, `illiq price --bond file.json --csv market.csv`) returning JSON; stdlib JSON HTTP API (`illiq serve`: `/health`, `/price`, `/price/batch`); benchmark written to `reports/benchmark.{md,json}`.

## 4. System Architecture & Technical Approach
Spread s = f(x) + e. Model: HistGradientBoosting on log s with monotone constraint in rating; scale model σ(x) trained on **issuer-grouped out-of-fold** residuals (monotone in bid-ask/illiquidity). Normalised score r = |ln y − f|/σ. Per illiquidity bucket (quartiles), q = ⌈(n+1)(1−α)⌉-th smallest score, giving P(y ∈ f·exp(±qσ)) ≥ 1−α under exchangeability. Price interval = z-spread pricing (Nelson-Siegel curve) at the interval ends; the map is monotone so coverage is identical in price space. Pricing core: 30/360 US, ACT/360, ACT/365F, ACT/ACT ISDA; end-of-month schedules; stub coupons; street-convention yield (Brent solver); vectorised NumPy batch kernel; strict CSV schema loader (`loader.py`).

## 5. Invariants, Concurrency & Edge Conditions
48 tests assert: par bond = 100; zero-coupon parity; price strictly decreasing in yield; yield round-trip 1e-10 (300 random bonds); duration/convexity vs finite differences; batch/scalar parity 1e-10; day-count additivity; leap/month-end/one-cash-flow/negative-yield cases; coverage within 3σ binomial tolerance at 50/80/90/95% **overall and per bucket**; interval nesting; spread/price coverage parity; no issuer leakage; bit-identical refit; predictions independent of labels; rating monotonicity; adversarial out-of-range inputs finite and ordered; invalid inputs/CSVs rejected; API endpoints; regime-shift degradation and recovery. The engine is read-only after fit (thread-safe `ThreadingHTTPServer`).

## 6. Empirical Benchmarks (synthetic market; seed 0; Python 3.12.3, sklearn 1.6.1, macOS arm64)
Train/calib/test = 2976/1124/1378 bonds, issuer-disjoint.

| Method | MAE bps vs mark |
|---|---|
| **IlliqPrice** | **32.76** |
| last trade | 37.30 |
| matrix pricing | 38.56 |
| rating median | 42.19 |

Paired differences (issuer-cluster bootstrap 95% CI): −4.54 [−6.67, −2.53] vs last trade; −5.80 [−7.74, −3.75] vs matrix.
Coverage at nominal 0.5/0.8/0.9/0.95: 0.474/0.799/0.904/0.945; mean calibration gap 0.0115. Worst per-bucket coverage at 0.9: 0.882.
Regime shock (spreads ×1.4 +20 bp, noise ×1.8): static coverage collapses to 0.283; recalibration on 489 fresh bonds restores 0.913.
Robustness (3 seeds × 3 noise levels): coverage 0.900–0.926; worst bucket 0.835.
Latency per bond p50/p95/p99 = 16.7/21.0/27.5 ms; vectorised kernel ≈444k bonds/s; full pipeline ≈10.7k bonds/s.
**Assumptions:** all data is synthetic (real illiquid marks unavailable offline); labels are noisy reference trades. Ablation: normalised Mondrian intervals score ~1.9% better (Winkler 7.93 vs 8.09) than global conformal/Gaussian, which is **not** a statistically established gain here.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: bucket count (conditional coverage vs ~180 points/bucket; adjacent bucket widths can swap), monotone constraints (bias if violated), synthetic realism vs verifiability. At 10×: (a) Python schedule generation dominates batch cost—vectorise date arithmetic or move to Rust; (b) sklearn single-row predict overhead sets latency—export trees (ONNX/treelite) or micro-batch; (c) drift breaks marginal coverage—use rolling conformal with a feature store.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), used for design, code and tests; every number above was produced by running the code.
1. **Flawed simulator logic.** Generator noise was meant to grow with illiquidity but was specified in absolute bps; larger spreads for weak names cancelled it, so relative noise was flat (~0.095 in every bucket) and the interval-width test failed. Diagnosed by decomposing error (mark noise vs model error) per bucket; fixed by making noise proportional to spread level.
2. **Over-strong test assumption.** AI first asserted strictly monotone widths across buckets; per-bucket conformal quantiles from ~180 points do not guarantee it. Replaced with a trend test and documented the limit.
3. **Redundant computation.** `price()` evaluated the model twice (p99 ≈10 ms); fixed with a single evaluation (p99 ≈7–8 ms).
