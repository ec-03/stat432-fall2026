# Elastic-net analysis: rev_30 on BTC `5m_only` events, `regime == 'pre'`

Skill: `/home/user/skill/SKILL.md` (v2). Script: `analysis.py` (single run, 318 s on 4 cores).
Machine-readable output: `results.json`, `stability_*.csv`. Figures: `figures/`.

Reproducibility: input `/home/user/data/processed/events.parquet`,
sha256 `709142187b38476b13ba772220e702a2d17e7cd68aac6c2fd8d033889db127a3`, mtime 2026-12-10 22:10:06.
Python 3.13.18, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, seed 20261210.

## 0. Framing

| item | choice |
|---|---|
| Unit | one event = one 5-minute clock boundary that is not a 15-minute boundary (`t % 300 == 0`; exactly 192 per day = 288 - 96) |
| Sample | `type=='5m_only' & regime=='pre'`: 17,664 rows, 92 days (2026-05-01 to 2026-07-31), no missing values, no duplicates |
| Targets | (a) `rev_30`, continuous -> `ElasticNet`; (b) `rev_30 > q75(rev_30 in training data)` -> elastic-net `LogisticRegression` (saga) |
| Scale-free variants (v2) | `z = rev_30 / max(rv_300, floor)`, floor = 5th percentile of `rv_300` in the training data; same regression + top-quartile classification |
| Primary metrics (fixed in advance) | regression: test R^2 against the training-mean prediction; classification: test ROC-AUC (hyper-parameters tuned on CV log-loss, a proper score) |
| Naive baselines | training mean / training base rate; nuisance-only elastic nets (below) |
| Leakage | `fwd_30, rev_30, fwd_60, rev_60, rev_30_flow` are measured after t and are never features. `type`, `regime` are constant in the subset |

### Data dictionary (inferred; no dictionary supplied)

| column(s) | inferred meaning / unit | evidence and confidence |
|---|---|---|
| `t` | Unix time in seconds of the event | spacing is exactly 300 / 600 s. High confidence |
| `ret_10, ret_60, fwd_30, fwd_60, rev_*` | log/simple returns in **basis points** over windows of **10, 60, 30, 60 seconds** (not minutes) | (1) the share of exact zeros falls with the window: 18.4 % (10), 5.6 % (30), 2.5 % (60); a BTC price unchanged for 10 *minutes* 18 % of the time would be implausible. (2) The SDs, 2.1 / 4.1 / 5.4 / 5.7, grow roughly like sqrt(window) and are the size of BTC moves over seconds in bps, not over 30-60 minutes (that would be tens of bps). (3) `count_10` = log(trade count) with a median of about 205 trades per window, which fits 10 s of BTC trades. Units bps: moderately confident. Seconds: fairly confident, not verified against raw data (I was not allowed to read the raw files). **"rev_30" is therefore treated as a 30-second reversal, not a 30-minute one.** |
| `rev_30` | `= -pre_dir * fwd_30` (verified exactly on all rows): the 30 s forward return signed **against** the pre-event direction; > 0 means reversal | verified |
| `pre_dir` | +/-1 pre-event direction; its sign matches `ret_10` 82 % and `nflow_10` 82 % of the time. Its exact definition is unknown | uncertain; assumed to be known at t (the name says "pre") |
| `imb_k, nflow_k` (k = 5, 10, 30) | order-flow imbalance in [-1, 1] and net signed flow (units unknown, possibly BTC) over the k s before t | the range of `imb` was checked; the units of `nflow` were not |
| `vol_spike_10` | volume over the last 10 s relative to a baseline (ratio, heavy tail up to 149) | inferred |
| `rv_300` | realised volatility over the previous 300 s, bps | inferred from the name and its scale (median 6.7) |
| `count_10` | log trade count, last 10 s | inferred (values 0-9.5) |
| `absflow_pre5`, `absflow_base`, `norm_absflow` | absolute flow in the 5 s before t, a baseline absolute-flow level, and a normalised absolute flow | `absflow_pre5` ~ `|nflow_5|` (r = 0.96); `norm_absflow` is **not** `absflow_pre5/absflow_base` (r = -0.04), so its definition is unknown |
| `hod_sin, hod_cos, dow` | hour-of-day (cyclic, already encoded) and weekday 0-6 (encoded here as sin/cos) | |

### Nuisance vs substantive features (v2)
- **Narrow nuisance** (volatility and activity levels): `rv_300, count_10, absflow_base`.
- **Broad nuisance** (every direction-free magnitude feature): the narrow set plus `vol_spike_10, norm_absflow, absflow_pre5`.
- Substantive: directional flow and return features and their direction-aligned versions, `pre_dir`, and calendar terms.

## 1. Data checks (`figures/01_target_distribution.png`)
- Target `rev_30`: mean -0.06, SD 4.10, skew -0.41, **excess kurtosis 12**; 1 % / 99 % quantiles -11.8 / +11.6.
- **Mass point: 5.6 % exact zeros.** They are mechanical, because the price did not change within the window. They pile up in quiet periods: the share of zeros by `count_10` quintile is 13.3 %, 7.1 %, 3.7 %, 2.6 %, 1.1 %. In the classification task every zero is labelled 0, so low activity predicts "no big reversal" mechanically. This is part of why the nuisance baselines matter.
- Class balance: the training q75 threshold is 1.70 bps, which gives 25 % positives in training but only **20.7 % in the test period**, a calmer period. The P(raw big reversal) bar rises steeply with the `rv_300` quintile (fig. 01, right panel); the scale-free label is much flatter.
- Heavy tails: `nflow_*`, `vol_spike_10`, `absflow_*`, `rv_300`. Handling: log1p for the non-negative heavy features, then winsorisation at the 0.5 / 99.5 % quantiles, fitted inside the pipeline on training folds only.
- No feature pair has |r| > 0.9. The largest univariate correlations with `rev_30` are below 0.075 (`vol_spike_10` 0.074, `al_nflow_30` 0.065).
- Effective sample: 92 days x 192 events. Inference resamples days.

## 2-4. Preprocessing, split, CV, grid
- Features (27): the 8 signed flow/return features, 6 magnitude features, `pre_dir`, **8 direction-aligned versions `al_x = pre_dir * x`**, and hour and weekday sin/cos. The aligned terms are needed because the target is sign-flipped by `pre_dir`: a linear model in the raw signed features cannot express "flow in the pre-event direction predicts a reversal". This is a deterministic per-row transform, so it cannot leak.
- Pipeline: `Winsorizer(0.5 %, 99.5 %) -> StandardScaler -> model`, refitted within every fold. Targets, the classification threshold and the scale-free floor are recomputed from each fold's training part (`make_target`).
- Split: the **last 18 days (2026-07-14 to 07-31, 3,456 rows) are the test set**, used once. CV on the 74 training days uses 5 forward-chaining folds (`TimeSeriesSplit` over days) with a 1-day gap. The validation blocks are 12 days each, from 05-15 to 07-13. The same folds are used for every model.
- Grid: ElasticNet `alpha = logspace(-4, 1, 20)`; logistic `C = logspace(-3, 2, 12)` (passed as `alpha = 1/C`, because sklearn 1.10 deprecates `C`); `l1_ratio` in {0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1}. The grids extend automatically at an edge. None of the four main (full-feature) models sat on an edge. Several nuisance-only models chose l1_ratio = 0.1, so 0.01 and 0.05 were added. The scale-free nuisance-narrow logistic went to the no-penalty edge (C = 1e6). That makes no difference with 3 features.
- Chosen (full model): raw reg alpha = 0.043, l1 = 0.7 (15 non-zero coefficients); raw clf C = 0.023, l1 = 0.7 (16); scale-free reg alpha = 0.013, l1 = 0.3 (17); scale-free clf C = 0.066, l1 = 1.0 (22). Heat-maps: `figures/02_cv_*.png`.

## 5. Test-set results (main subset). 95 % CIs from a day-block bootstrap of the 18 test days (B = 1000)

### Regression
| target | model | test R^2 [95 % CI] | RMSE (baseline RMSE) |
|---|---|---|---|
| raw `rev_30` (bps) | elastic net, all features | **0.0143 [0.0056, 0.0245]** | 3.223 (3.246) |
| | nuisance narrow | 0.000 (CV chose the intercept-only model) | 3.246 |
| | nuisance broad | 0.0091 [-0.0013, 0.0204] | 3.231 |
| | gradient boosting (HGB, same folds) | 0.0158 [0.0048, 0.0286] | 3.220 |
| scale-free `z` | elastic net, all features | **0.0179 [0.0087, 0.0285]** | 0.505 (0.510) |
| | nuisance narrow | 0.0007 | |
| | nuisance broad | 0.0142 [0.0052, 0.0240] | |

Incremental R^2 (full minus nuisance, paired bootstrap): raw **+0.0147 [0.0056, 0.0245]** over narrow and **+0.0053 [0.0013, 0.0090]** over broad. Scale-free: +0.0176 [0.0079, 0.0279] over narrow and +0.0038 [0.0012, 0.0067] over broad. Linear vs HGB: -0.0015 [-0.0062, 0.0031], so assuming linearity costs nothing measurable.

### Classification ("big reversal" = above the training 75th percentile)
| target | model | ROC-AUC [95 % CI] | PR-AUC (base rate) | log-loss skill vs base rate | Brier (base) |
|---|---|---|---|---|---|
| raw | elastic net, all features | **0.683 [0.646, 0.725]** | 0.357 (0.207) | 7.8 % [4.8, 11.8] | 0.152 (0.166) |
| | nuisance narrow | 0.666 [0.625, 0.708] | 0.330 | 6.3 % | 0.155 |
| | nuisance broad | 0.673 [0.636, 0.715] | 0.349 | 7.3 % | 0.153 |
| | HGB | 0.685 [0.649, 0.724] | 0.357 | 8.2 % | 0.152 |
| scale-free | elastic net, all features | **0.587 [0.564, 0.607]** | 0.331 (0.240) | 2.2 % [1.4, 3.0] | 0.178 (0.183) |
| | nuisance narrow | 0.545 [0.527, 0.563] | 0.302 | 0.4 % | 0.182 |
| | nuisance broad | 0.558 [0.538, 0.579] | 0.319 | 1.6 % | 0.179 |

Incremental AUC (paired): raw **+0.017 [0.009, 0.025]** over narrow and +0.009 [0.005, 0.014] over broad. Scale-free **+0.041 [0.021, 0.060]** over narrow and +0.028 [0.009, 0.045] over broad. Elastic net vs HGB (raw): -0.003 [-0.011, 0.005].

**Reading:** about 0.67 of the raw AUC of 0.68 comes from volatility and activity alone. On the raw label, `rv_300` is by far the largest coefficient (+0.47 log-odds per SD). The skill beyond scale is real but small. The scale-free label gives a lower AUC, but the gain over nuisance there is larger (+0.04). The calibration on the test set is good above p = 0.2 and over-predicts in the lowest deciles (`figures/03_test_raw_clf.png`), as expected from the lower test base rate.

### Negative control: `type=='placebo' & regime=='pre'` (same features, grids, folds design, and test days)
| target | 5m_only | placebo | difference [95 % CI, paired by day] | difference in incremental skill over narrow nuisance |
|---|---|---|---|---|
| raw R^2 | 0.0143 | 0.0021 | **+0.012 [0.004, 0.021]** | +0.013 [0.004, 0.022] |
| scale-free R^2 | 0.0179 | 0.0055 | **+0.012 [0.004, 0.022]** | +0.016 [0.006, 0.026] |
| raw AUC | 0.683 | 0.671 | +0.013 [-0.020, 0.040] | +0.011 [-0.000, 0.021] |
| scale-free AUC | 0.587 | 0.577 | +0.011 [-0.020, 0.044] | +0.022 [-0.001, 0.047] |

For placebo times, the full model adds nothing significant over nuisance in raw regression (+0.0015 [-0.0005, 0.0033]) or raw classification (+0.006 [-0.000, 0.012]). It adds a little for the scale-free label (+0.019 [0.005, 0.033]). **A raw AUC near 0.67 is therefore not specific to 5-minute boundaries: placebo times reach it too, almost entirely through volatility.** The evidence that the boundaries are special is the regression R^2 and the incremental skill, which are higher on `5m_only` events, with CIs that exclude 0. The classification differences point the same way but are not significant.

## 6. Coefficients and stability (`figures/04_coef_*.png`, `stability_*.csv`)
Day-block bootstrap of the training days at the tuned hyper-parameters: B = 100 for the regressions, B = 50 for the logistic models (tol 1e-3). Coefficients are per training-SD of the (log, winsorised) feature, conditional on the others, and shrunk. I call a feature "interpretable" only if it is selected in >= 50 % of fits, has sign consistency >= 90 %, and its 95 % interval excludes 0.

Features that are stable in all four models (sign shown for the reversal target):
- `al_nflow_30` (+): net flow over the 30 s window in the **same** direction as `pre_dir` -> a larger subsequent reversal. Raw regression median +0.18 bps per SD [0.09, 0.26]; it is the largest term in both scale-free models.
- `vol_spike_10` (+): a burst of volume just before t -> a larger reversal and more big reversals.
- `al_imb_5` (-): imbalance in the last 5 s aligned with `pre_dir` -> **less** reversal (short-horizon continuation). This works alongside the 30 s flow term with the opposite sign, so read it as "recent imbalance vs longer flow", conditionally, not on its own.
- `rv_300` (+): it dominates the raw classifier (+0.47) and stays clearly positive (+0.02 in z units) in scale-free regression. Higher volatility beyond the scaling predicts somewhat larger reversals.

Not interpretable or only partly: `count_10` (negative; its interval reaches 0 in raw regression, stable in scale-free regression), `ret_10`, `pre_dir`, `nflow_5`, `al_ret_10`, and the calendar terms (`dow_sin` is stable in both classifiers but has no prior rationale and only 13 weeks of data). Everything else has selection < 50 % or sign flips.

## 8. Pitfalls checklist
- [x] No post-t features (`fwd_*`, `rev_*`, `rev_30_flow` excluded). Assumes `pre_dir` and `norm_absflow` are pre-t, as their names suggest.
- [x] Winsor bounds, scaling, the q75 threshold and the scale floor are fitted on training folds only.
- [x] Forward-chaining day folds with a 1-day gap; the same folds for all models (EN, nuisance, HGB).
- [x] Test set (last 18 days) used once per model, with frozen hyper-parameters.
- [x] No full model on a grid edge; edges were handled automatically for the nuisance fits.
- [x] Day-block bootstrap CIs; baselines and paired increments reported.
- [x] Stability bootstrap done (B reported).
- [x] Seeds, versions, data hash and mtime recorded.
- [x] Horizons verified as far as the data allows: **seconds, not minutes**. Units inferred as bps, with stated uncertainty.
- [x] Nuisance-only baseline and scale-free target both reported.
- [x] Negative-control subset (placebo / pre) run with the identical pipeline.

## Caveats
- Small effects: R^2 is about 1-2 %, and the incremental AUC is 0.01-0.04. The test period is only 18 days, so the CIs rest on 18 blocks.
- The test base rate (20.7 %) is below the training 25 % because volatility shifted. Threshold-based metrics are period-dependent.
- The 1-SE rule was not applied; the models shown are at the CV optimum.
- HGB was tuned over only 3 configurations, so it is a rough check on non-linearity, not an optimised benchmark.
- The definitions of `pre_dir`, `norm_absflow` and the `nflow` units are not documented. Interpretations of the aligned features rest on `rev_30 = -pre_dir * fwd_30`, which was verified.
