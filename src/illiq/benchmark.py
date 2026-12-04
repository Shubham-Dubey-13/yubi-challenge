"""End-to-end benchmark: accuracy vs baselines, calibration, ablations, stress, robustness, perf."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import norm

from . import __version__
from .baselines import LastTrade, MatrixMedian, RatingMedian
from .conformal import MondrianConformal
from .engine import BPS, IlliqPricer
from .evaluate import (binomial_tol, bucket_coverage, calibration_curve, cluster_bootstrap_mean,
                       coverage, interval_score)
from .synth import generate_market, split_by_issuer

LEVELS = (0.5, 0.8, 0.9, 0.95)


def _fit(seed, n_issuers, noise_scale=1.0):
    m = generate_market(n_issuers, seed, noise_scale)
    tr, ca, te = split_by_issuer(m, seed=seed)
    return IlliqPricer(seed=seed).fit(tr, ca), tr, ca, te


def _point_metrics(eng, te, batch, preds: dict):
    y, fair = te["y_spread_bps"].to_numpy(), te["fair_spread_bps"].to_numpy()
    p_y = eng.price_batch_from_spreads(batch, y)
    out, errs = {}, {}
    for name, s in preds.items():
        pe = np.abs(eng.price_batch_from_spreads(batch, s) - p_y)
        errs[name] = np.abs(s - y)
        out[name] = {"mae_bps_vs_mark": float(np.mean(np.abs(s - y))),
                     "mae_bps_vs_latent_fair": float(np.mean(np.abs(s - fair))),
                     "mae_price_vs_mark": float(pe.mean())}
    return out, errs


def _interval_variants(eng, ca, te, batch, alpha=0.1):
    """Ours vs ablations (global conformal, Gaussian) at one level; price-space scores."""
    y_s = te["y_spread_bps"].to_numpy()
    y_p = eng.price_batch_from_spreads(batch, y_s)
    mu_c, _, _, _ = eng.predict_log(ca)
    res_c = np.log(ca["y_spread_bps"].to_numpy()) - mu_c
    mu, sigma, illiq, b = eng.predict_log(te)
    n = len(res_c)
    q_glob = np.sort(np.abs(res_c))[int(np.ceil((n + 1) * (1 - alpha))) - 1]
    z = norm.ppf(1 - alpha / 2)
    sd = float(np.std(res_c))
    s_ours = eng.spread_interval(te, 1 - alpha)
    variants = {
        "ours_normalized_mondrian": (s_ours[1], s_ours[2]),
        "global_split_conformal": (np.exp(mu - q_glob), np.exp(mu + q_glob)),
        "gaussian_global_sigma": (np.exp(mu - z * sd), np.exp(mu + z * sd)),
    }
    out = {}
    for name, (lo_s, hi_s) in variants.items():
        p_lo = eng.price_batch_from_spreads(batch, hi_s)
        p_hi = eng.price_batch_from_spreads(batch, lo_s)
        bc = bucket_coverage(y_s, lo_s, hi_s, b, eng.n_buckets)
        out[name] = {"coverage": coverage(y_s, lo_s, hi_s), "bucket_coverage": bc,
                     "worst_bucket_gap": float(max(abs(c - (1 - alpha)) for c in bc)),
                     "mean_width_price": float(np.mean(p_hi - p_lo)),
                     "interval_score_price": interval_score(y_p, p_lo, p_hi, alpha)}
    return out


def _stress(seed, eng, n_issuers=2000):
    """Regime shift: spreads x1.4 + 20bps, trade noise x1.8, last-trade quotes stale."""
    m = generate_market(n_issuers, seed + 500, spread_mult=1.4, extra_bps=20.0, noise_mult=1.8)
    window, _, test = split_by_issuer(m, fractions=(0.12, 0.0, 0.88), seed=seed)
    y = test["y_spread_bps"].to_numpy()
    res = {}
    _, lo, hi, b = eng.spread_interval(test, 0.9)
    res["static_calibration"] = {"coverage_90": coverage(y, lo, hi),
                                 "bucket_coverage": bucket_coverage(y, lo, hi, b, eng.n_buckets)}
    eng.recalibrate(window, recenter=True)
    s, lo, hi, b = eng.spread_interval(test, 0.9)
    res["adaptive_recalibration"] = {"coverage_90": coverage(y, lo, hi),
                                     "bucket_coverage": bucket_coverage(y, lo, hi, b, eng.n_buckets),
                                     "mae_bps": float(np.mean(np.abs(s - y))), "window_bonds": len(window)}
    res["n_test"] = len(test)
    return res


def _robustness(seeds=(0, 1, 2), noises=(0.5, 1.0, 2.0), n_issuers=1200):
    rows = []
    for ns in noises:
        for sd in seeds:
            eng, tr, ca, te = _fit(sd + 20, n_issuers, ns)
            y = te["y_spread_bps"].to_numpy()
            _, lo, hi, b = eng.spread_interval(te, 0.9)
            bc = bucket_coverage(y, lo, hi, b, eng.n_buckets)
            rows.append({"noise_scale": ns, "seed": sd + 20, "coverage_90": coverage(y, lo, hi),
                         "worst_bucket_cov": float(min(bc)), "n_test": len(te)})
    return rows


def _performance(eng, te, n_single=300):
    _, batch = eng.cashflow_batch(te)
    rows = te.sample(n=min(n_single, len(te)), random_state=0)
    from .bond import Bond
    from .features import tenor_years
    items = []
    for r in rows.itertuples(index=False):
        last = None if pd.isna(r.last_trade_spread_bps) else float(r.last_trade_spread_bps)
        items.append((Bond(float(r.coupon_rate), int(r.freq), r.maturity, r.daycount),
                      {"rating": r.rating, "sector": r.sector, "size_mm": float(r.size_mm),
                       "days_since_trade": float(r.days_since_trade), "bid_ask_bps": float(r.bid_ask_bps),
                       "last_trade_spread_bps": last}))
    for b, o in items[:20]:
        eng.price(b, o)                                          # warm-up
    lat = []
    for b, o in items:
        t = time.perf_counter(); eng.price(b, o); lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)
    # vectorised spread->price kernel on 10k bonds (cash-flows pre-built)
    reps = int(np.ceil(10_000 / len(te)))
    big = type(batch)(np.tile(batch.times, (reps, 1))[:10_000], np.tile(batch.amounts, (reps, 1))[:10_000],
                      np.tile(batch.accrued, reps)[:10_000])
    s = np.full(10_000, 0.02)
    t = time.perf_counter()
    for _ in range(5):
        eng.price_batch_from_spreads(big, s * BPS)
    kernel = 5 * 10_000 / (time.perf_counter() - t)
    t = time.perf_counter(); eng.price_df(te); full = len(te) / (time.perf_counter() - t)
    return {"single_bond_latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                       "p99": float(np.percentile(lat, 99)), "n": int(len(lat))},
            "batch_kernel_bonds_per_s": float(kernel), "full_pipeline_bonds_per_s": float(full)}


def run_benchmark(seed: int = 0, n_issuers: int = 2500, quick: bool = False) -> dict:
    t0 = time.time()
    eng, tr, ca, te = _fit(seed, n_issuers)
    _, batch = eng.cashflow_batch(te)
    base = {m.name: m.fit(tr) for m in (LastTrade(), RatingMedian(), MatrixMedian())}
    preds = {"IlliqPrice (ours)": eng.spread_interval(te, 0.9)[0]}
    preds.update({k: v.predict(te) for k, v in base.items()})
    point, errs = _point_metrics(eng, te, batch, preds)

    groups = te["issuer_id"].to_numpy()
    paired = {}
    for k in base:
        diff = errs["IlliqPrice (ours)"] - errs[k]
        mean, lo, hi = cluster_bootstrap_mean(diff, groups)
        paired[k] = {"mean_diff_bps": mean, "ci95": [lo, hi]}

    y = te["y_spread_bps"].to_numpy()
    cov = {}
    for lv in LEVELS:
        _, lo, hi, b = eng.spread_interval(te, lv)
        cov[str(lv)] = {"coverage": coverage(y, lo, hi),
                        "bucket_coverage": bucket_coverage(y, lo, hi, b, eng.n_buckets),
                        "tolerance_3sigma": float(binomial_tol(lv, len(te)))}
    s, lo, hi, b = eng.spread_interval(te, 0.9)
    fair = te["fair_spread_bps"].to_numpy()
    width = [float(np.median((hi - lo)[b == k] / s[b == k])) for k in range(eng.n_buckets)]

    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cpu_count": os.cpu_count(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "pandas": pd.__version__, "illiq": __version__},
        "setup": {"seed": seed, "n_issuers": n_issuers, "n_train": len(tr), "n_calib": len(ca),
                  "n_test": len(te), "split": "issuer-disjoint 55/20/25", "calib_bucket_sizes": eng.conformal.bucket_sizes(),
                  "valuation_date": str(eng.valuation), "label": "reference trade spread (bps); latent fair spread used only for diagnostics"},
        "point_accuracy": point, "paired_mae_diff_vs_baselines": paired,
        "coverage_by_level": cov,
        "coverage_of_latent_fair_90": coverage(fair, lo, hi),
        "median_relative_width_by_bucket_90": width,
        "calibration_curve": calibration_curve(eng, te),
        "interval_ablation_alpha_0.1": _interval_variants(eng, ca, te, batch),
    }
    if not quick:
        report["stress_regime_shift"] = _stress(seed, IlliqPricer(seed=seed).fit(tr, ca))
        report["robustness_grid"] = _robustness()
        report["performance"] = _performance(eng, te)
    report["runtime_s"] = time.time() - t0
    return report


def to_markdown(r: dict) -> str:
    L = ["# IlliqPrice benchmark report", "", f"Runtime: {r['runtime_s']:.1f}s | seed {r['setup']['seed']} | "
         f"train/calib/test = {r['setup']['n_train']}/{r['setup']['n_calib']}/{r['setup']['n_test']} bonds", "",
         "## Point accuracy (test set, issuer-disjoint)", "", "| Method | MAE bps vs mark | MAE bps vs latent fair | MAE price vs mark |", "|---|---|---|---|"]
    for k, v in r["point_accuracy"].items():
        L.append(f"| {k} | {v['mae_bps_vs_mark']:.2f} | {v['mae_bps_vs_latent_fair']:.2f} | {v['mae_price_vs_mark']:.4f} |")
    L += ["", "Paired MAE difference (ours minus baseline, bps; negative = ours better), issuer-cluster bootstrap 95% CI:", ""]
    for k, v in r["paired_mae_diff_vs_baselines"].items():
        L.append(f"- vs {k}: {v['mean_diff_bps']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    L += ["", "## Coverage by nominal level", "", "| Nominal | Empirical | 3-sigma tol | Per-bucket (low to high illiquidity) |", "|---|---|---|---|"]
    for k, v in r["coverage_by_level"].items():
        L.append(f"| {k} | {v['coverage']:.3f} | ±{v['tolerance_3sigma']:.3f} | {', '.join(f'{c:.3f}' for c in v['bucket_coverage'])} |")
    L += ["", f"Coverage of the *latent fair* spread at nominal 0.90: {r['coverage_of_latent_fair_90']:.3f}",
          f"Median relative interval width by illiquidity bucket (90%): {', '.join(f'{w:.3f}' for w in r['median_relative_width_by_bucket_90'])}",
          "", "## Calibration curve", "", "| Nominal | " + " | ".join(f"{x:.1f}" for x in r["calibration_curve"]["nominal"]) + " |",
          "|---|" + "---|" * len(r["calibration_curve"]["nominal"]),
          "| Empirical | " + " | ".join(f"{x:.3f}" for x in r["calibration_curve"]["empirical"]) + " |",
          f"", f"Mean absolute calibration gap: {r['calibration_curve']['mean_abs_gap']:.4f}", "",
          "## Interval ablation (nominal 90%)", "", "| Variant | Coverage | Worst bucket gap | Mean width (price) | Interval score (price) |", "|---|---|---|---|---|"]
    for k, v in r["interval_ablation_alpha_0.1"].items():
        L.append(f"| {k} | {v['coverage']:.3f} | {v['worst_bucket_gap']:.3f} | {v['mean_width_price']:.3f} | {v['interval_score_price']:.3f} |")
    if "stress_regime_shift" in r:
        st = r["stress_regime_shift"]
        L += ["", "## Stress: regime shift (spreads x1.4 +20bps, noise x1.8, stale quotes)", "",
              f"- Static calibration: coverage {st['static_calibration']['coverage_90']:.3f} (nominal 0.90)",
              f"- After adaptive recalibration on {st['adaptive_recalibration']['window_bonds']} fresh bonds: "
              f"coverage {st['adaptive_recalibration']['coverage_90']:.3f}",
              "", "## Robustness grid (nominal 0.90)", "", "| Noise scale | Seed | Coverage | Worst-bucket cov | n_test |", "|---|---|---|---|---|"]
        for x in r["robustness_grid"]:
            L.append(f"| {x['noise_scale']} | {x['seed']} | {x['coverage_90']:.3f} | {x['worst_bucket_cov']:.3f} | {x['n_test']} |")
        p = r["performance"]
        L += ["", "## Performance", "", f"- Single-bond latency ms: p50 {p['single_bond_latency_ms']['p50']:.2f}, "
              f"p95 {p['single_bond_latency_ms']['p95']:.2f}, p99 {p['single_bond_latency_ms']['p99']:.2f}",
              f"- Vectorised spread-to-price kernel: {p['batch_kernel_bonds_per_s']:,.0f} bonds/s",
              f"- Full batch pipeline (cash flows + model + intervals): {p['full_pipeline_bonds_per_s']:,.0f} bonds/s"]
    e = r["environment"]
    L += ["", "## Environment", "", f"Python {e['python']}, numpy {e['numpy']}, scipy {e['scipy']}, scikit-learn {e['sklearn']}, pandas {e['pandas']}, {e['cpu_count']} CPU(s), {e['platform']}"]
    return "\n".join(L) + "\n"


def write_reports(report: dict, outdir: str = "reports") -> None:
    Path(outdir).mkdir(parents=True, exist_ok=True)
    Path(outdir, "benchmark.json").write_text(json.dumps(report, indent=2, default=float))
    Path(outdir, "benchmark.md").write_text(to_markdown(report))
