---
name: elastic-net-analysis
description: End-to-end elastic-net analysis (linear regression or logistic classification) for any tabular dataset - data checks, leakage-safe preprocessing, CV design, hyper-parameter grid, evaluation, coefficient interpretation and stability, required plots. Use when asked to fit, tune, evaluate or interpret a penalised linear/logistic model on a table.
version: 2
---

# Elastic-net analysis skill (regression and logistic)

Goal: produce an honest, reproducible estimate of how well a penalised linear model
predicts a target, plus a defensible interpretation of which features matter.
Work in Python with scikit-learn. Set `random_state` everywhere.

## 0. Frame the task (write these down first)
- Target column and task type: continuous -> `ElasticNet`; binary -> `LogisticRegression(penalty="elasticnet", solver="saga")`.
- Unit of observation, and the **grouping / time structure** (dates, users, sessions, sites).
- Which columns are known **at prediction time**. Any column computed from the future or from the target is a leak and must be dropped.
- Primary metric (decided before looking at results) and a naive baseline.
- **Data dictionary with units (new in v2).** For every column, write its unit and its time window or horizon
  (seconds vs minutes, bps vs %, counts vs logs). If no dictionary is supplied, infer it from the
  data (e.g. column suffixes, value ranges, spacing of timestamps) and **state the inference and its uncertainty**
  in the results. Never describe a horizon (for example "30-minute move") that you have not verified.
- **Nuisance vs substantive features (new in v2).** List features that predict the target only through scale or
  exposure (volatility, size, activity, period length). They set the bar for "incremental" skill (section 5).

## 1. Data checks
- Shape, dtypes, missingness per column, duplicated rows, constant columns.
- Target distribution: skew, outliers, class balance.
- Heavy tails in features (inspect 0.1/99.9 percentiles). Plan winsorisation or a transform.
- Pairwise correlation among features (|r| > 0.9 clusters). Elastic net handles them, but interpretation must account for them.
- Report counts per group/period so you know the effective sample size.

## 2. Leakage-safe preprocessing
- All learned transforms (imputation, scaling, winsorisation bounds, one-hot vocabularies, target thresholds) go **inside a `Pipeline`**, or are computed on the training fold only.
- Standardise features (`StandardScaler`). The penalty is scale-dependent, so this is mandatory.
- Encode cyclic variables (hour, weekday) as sin/cos. One-hot low-cardinality categoricals.
- If the target is derived (for example "top quartile"), compute the cut-off on training data only, and recompute it inside each CV fold.
- **Scale-dependent derived targets (new in v2).** A threshold on a signed, heteroskedastic quantity (returns, errors,
  sales changes) mostly labels high-variance rows. Also fit a **scale-free version** (target divided by a pre-period
  scale estimate, e.g. trailing volatility, and computed from training-safe columns only), and report both.
- Check the target for mass points (exact zeros, ties) and find out **why** they occur. Mechanical zeros can make a
  model look good by predicting the mechanics.

## 3. Train/test split and cross-validation
- Choose the split by the data's structure:
  - **iid rows** -> random `train_test_split` (stratified for classification) + `KFold` / `StratifiedKFold`.
  - **time-ordered** -> hold out the **last** block as test; inside training use forward-chaining `TimeSeriesSplit` over **time blocks** (e.g. days), with a gap of at least one block.
  - **grouped** (repeated units) -> `GroupKFold` so no group is in both train and validation.
- Never shuffle time-series rows into random folds: autocorrelation inflates scores.
- Use the **same folds** for every model you compare.
- Touch the test set **once**, after all choices are frozen.

## 4. Hyper-parameter grid
- Regression: `alpha` on a log grid (e.g. `np.logspace(-4, 1, 20)`), `l1_ratio` in `[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]`.
  `ElasticNetCV(l1_ratio=[...], n_alphas=50, cv=<your splitter>)` is fine if the splitter is passed explicitly.
- Logistic: `C = 1/alpha` on `np.logspace(-3, 2, 12)`, the same `l1_ratio` grid, `solver="saga"`, `max_iter>=5000`.
  In scikit-learn >= 1.8, pass `l1_ratio` without `penalty="elasticnet"`, which is deprecated.
- If the selected value sits on the edge of the grid, extend the grid and refit.
- Optionally apply the 1-SE rule (the sparsest model within one SE of the best CV score) for interpretability.

## 5. Evaluation
- Regression: test R^2, RMSE, MAE, and a baseline (training-mean prediction). R^2 near zero is common for noisy targets. Report it honestly.
- Classification: ROC-AUC, log-loss (vs the base-rate predictor), Brier score; precision-recall AUC if classes are imbalanced. A calibration plot.
- **Uncertainty**: bootstrap the test metrics. If rows are grouped or time-clustered, resample **blocks / groups**, not rows.
- Compare against at least one non-linear model (e.g. gradient boosting) with the same folds, to show what linearity costs.
- **Incremental-skill baseline (new in v2).** Fit the same pipeline on the nuisance features alone (section 0), and report
  the metric of the full model **minus** this baseline, with a paired block-bootstrap CI. "AUC = 0.67" means little if
  volatility alone gives 0.66.
- **Negative control / comparison subset (new in v2).** If the question is whether predictability is special to a
  subgroup, period or treatment, run the identical pipeline (same features, grids and CV) on a control subset and compare.
  Absolute skill on one subset is not evidence of a subgroup-specific effect.

## 6. Coefficient interpretation and stability
- Coefficients are on the standardised scale: "+1 SD of feature -> beta change in target (or log-odds)".
- Coefficients are **conditional** on the other features and **shrunk** towards 0. Do not read them as causal or as unpenalised effect sizes.
- **Stability**: refit the tuned pipeline on B >= 100 bootstrap resamples of the training data (block or group bootstrap if structured). Report, per feature:
  - selection frequency (share of fits with coef != 0)
  - median coefficient and its 2.5-97.5% interval
  - sign consistency
- Features selected in < 50% of resamples, or with sign flips, should not be interpreted.
- Cost control: refit the bootstrap at the **tuned** hyper-parameters (no re-tuning), use `warm_start=True` where
  available, and use B = 100 for regression. For saga logistic on > 10k rows, B = 50 and `tol=1e-3` are usually
  enough. Report B.
- With correlated features, elastic net spreads weight across the group. Interpret groups, not single members.

## 7. Required plots
1. Target distribution (and class balance).
2. Regularisation path or CV-score heat-map over (alpha, l1_ratio), with the chosen point marked.
3. Predicted vs actual (regression) or ROC + calibration (classification) on the test set.
4. Coefficient plot with bootstrap intervals and selection frequency.

## 8. Pitfalls checklist (verify before reporting)
- [ ] No feature uses information from after the prediction time.
- [ ] Scaling / thresholds / winsor bounds fit on training folds only.
- [ ] CV respects time / group structure; same folds across models.
- [ ] Test set used once.
- [ ] Hyper-parameters not at the grid edge.
- [ ] Metrics have (block-)bootstrap CIs and are compared to a baseline.
- [ ] Coefficient claims backed by stability analysis.
- [ ] Results reproducible (seeds, package versions, saved script, **hash and modification time of the input data**).
- [ ] Units/horizons of every feature and of the target stated and verified (no guessed "minutes").
- [ ] Incremental skill over a nuisance-only baseline reported; scale-free target checked when the target is a threshold on a signed quantity.
- [ ] Negative-control subset run when the claim is about a subgroup.

## 9. Deliverables
- `analysis.py` (single script, runnable end to end), `results.md` (findings, tables, caveats), and `figures/`.
