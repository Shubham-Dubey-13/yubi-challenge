# IlliqPrice benchmark report

Runtime: 72.6s | seed 0 | train/calib/test = 2976/1124/1378 bonds

## Point accuracy (test set, issuer-disjoint)

| Method | MAE bps vs mark | MAE bps vs latent fair | MAE price vs mark |
|---|---|---|---|
| IlliqPrice (ours) | 32.76 | 20.08 | 1.4714 |
| last_trade | 37.30 | 25.99 | 1.6543 |
| rating_median | 42.19 | 34.29 | 1.8807 |
| matrix_pricing | 38.56 | 29.42 | 1.7386 |

Paired MAE difference (ours minus baseline, bps; negative = ours better), issuer-cluster bootstrap 95% CI:

- vs last_trade: -4.54 [-6.67, -2.53]
- vs rating_median: -9.43 [-11.94, -7.04]
- vs matrix_pricing: -5.80 [-7.74, -3.75]

## Coverage by nominal level

| Nominal | Empirical | 3-sigma tol | Per-bucket (low to high illiquidity) |
|---|---|---|---|
| 0.5 | 0.474 | ±0.041 | 0.469, 0.513, 0.447, 0.469 |
| 0.8 | 0.799 | ±0.033 | 0.776, 0.797, 0.836, 0.781 |
| 0.9 | 0.904 | ±0.025 | 0.882, 0.899, 0.942, 0.889 |
| 0.95 | 0.945 | ±0.018 | 0.929, 0.934, 0.974, 0.939 |

Coverage of the *latent fair* spread at nominal 0.90: 0.989
Median relative interval width by illiquidity bucket (90%): 0.515, 0.572, 0.691, 0.682

## Calibration curve

| Nominal | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| Empirical | 0.104 | 0.194 | 0.282 | 0.371 | 0.474 | 0.590 | 0.695 | 0.799 | 0.904 |

Mean absolute calibration gap: 0.0115

## Interval ablation (nominal 90%)

| Variant | Coverage | Worst bucket gap | Mean width (price) | Interval score (price) |
|---|---|---|---|---|
| ours_normalized_mondrian | 0.904 | 0.042 | 6.310 | 7.933 |
| global_split_conformal | 0.891 | 0.049 | 5.826 | 8.087 |
| gaussian_global_sigma | 0.898 | 0.041 | 5.902 | 8.067 |

## Stress: regime shift (spreads x1.4 +20bps, noise x1.8, stale quotes)

- Static calibration: coverage 0.283 (nominal 0.90)
- After adaptive recalibration on 489 fresh bonds: coverage 0.913

## Robustness grid (nominal 0.90)

| Noise scale | Seed | Coverage | Worst-bucket cov | n_test |
|---|---|---|---|---|
| 0.5 | 20 | 0.906 | 0.882 | 658 |
| 0.5 | 21 | 0.912 | 0.858 | 633 |
| 0.5 | 22 | 0.926 | 0.902 | 649 |
| 1.0 | 20 | 0.904 | 0.847 | 658 |
| 1.0 | 21 | 0.921 | 0.901 | 633 |
| 1.0 | 22 | 0.911 | 0.895 | 649 |
| 2.0 | 20 | 0.903 | 0.835 | 658 |
| 2.0 | 21 | 0.913 | 0.870 | 633 |
| 2.0 | 22 | 0.900 | 0.876 | 649 |

## Performance

- Single-bond latency ms: p50 16.65, p95 20.99, p99 27.51
- Vectorised spread-to-price kernel: 444,347 bonds/s
- Full batch pipeline (cash flows + model + intervals): 10,745 bonds/s

## Environment

Python 3.12.3, numpy 1.26.4, scipy 1.15.3, scikit-learn 1.6.1, pandas 2.2.3, 8 CPU(s), macOS-26.6.2-arm64-arm-64bit
