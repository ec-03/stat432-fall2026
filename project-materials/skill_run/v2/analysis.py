"""Elastic-net analysis of rev_30 for BTC 5-minute-boundary events (type=='5m_only', regime=='pre').

Follows /home/user/skill/SKILL.md (v2). Run:
    /home/user/.venv/bin/python /home/user/skill_run/v2/analysis.py
Outputs (all under /home/user/skill_run/v2/): results.json, stability_*.csv, figures/*.png (results.md written from these)
"""
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             mean_absolute_error, mean_squared_error, roc_auc_score, roc_curve)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 20261210
DATA = "/home/user/data/processed/events.parquet"
OUT = "/home/user/skill_run/v2"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
N_JOBS = 4
TEST_FRAC = 0.2            # last 20% of days held out
N_CV = 5                   # forward-chaining folds over days
GAP_DAYS = 1
WINSOR_Q = (0.005, 0.995)
Q_BIG = 0.75               # "big reversal" = above training 75th percentile
B_TEST = 1000              # day-block bootstrap of test metrics
B_STAB_REG, B_STAB_CLF = 100, 50

ALPHAS_REG = np.logspace(-4, 1, 20)
C_GRID = np.logspace(-3, 2, 12)
L1_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]

# ---------------------------------------------------------------- features
SIGNED = ["imb_5", "nflow_5", "imb_10", "nflow_10", "imb_30", "nflow_30", "ret_10", "ret_60"]
UNSIGNED = ["vol_spike_10", "rv_300", "count_10", "norm_absflow", "absflow_pre5", "absflow_base"]
LOG1P = ["vol_spike_10", "rv_300", "absflow_pre5", "absflow_base"]
LEAK = ["fwd_30", "rev_30", "fwd_60", "rev_60", "rev_30_flow"]   # measured after t: never features
NUIS_NARROW = ["rv_300", "count_10", "absflow_base"]               # volatility / activity level
NUIS_BROAD = UNSIGNED                                               # every direction-free magnitude feature


def build_X(df):
    X = pd.DataFrame(index=df.index)
    for c in SIGNED:
        X[c] = df[c]
    for c in UNSIGNED:
        X[c] = np.log1p(df[c]) if c in LOG1P else df[c]
    X["pre_dir"] = df["pre_dir"]
    # direction-aligned versions: target is rev_30 = -pre_dir * fwd_30, so signed
    # pre-event features can only enter a linear model for rev_30 through pre_dir * x.
    for c in SIGNED:
        X["al_" + c] = df["pre_dir"] * df[c]
    X["hod_sin"], X["hod_cos"] = df["hod_sin"], df["hod_cos"]
    X["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    X["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    return X


FEATS_FULL = list(build_X(pd.read_parquet(DATA).head(5)).columns)


class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, q=WINSOR_Q):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = np.quantile(X, self.q[0], axis=0), np.quantile(X, self.q[1], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def pipe(model):
    return Pipeline([("win", Winsorizer()), ("sc", StandardScaler()), ("m", model)])


# ---------------------------------------------------------------- targets (thresholds learnt on train only)
def scale_floor(d_tr):
    return float(np.quantile(d_tr["rv_300"], 0.05))


def make_target(kind, d_tr, d_ap):
    """kind in raw_reg, sf_reg, raw_clf, sf_clf. Fitted quantities come from d_tr only."""
    def cont(d, sf):
        y = d["rev_30"].to_numpy()
        if sf:
            y = y / np.maximum(d["rv_300"].to_numpy(), scale_floor(d_tr))
        return y
    sf = kind.startswith("sf")
    y_ap = cont(d_ap, sf)
    if kind.endswith("reg"):
        return y_ap
    thr = np.quantile(cont(d_tr, sf), Q_BIG)
    return (y_ap > thr).astype(int)


# ---------------------------------------------------------------- splits
def day_folds(days_tr, d):
    """Forward-chaining folds over training days, gap of GAP_DAYS; returns row-index pairs."""
    udays = np.array(sorted(days_tr))
    out = []
    for tr_i, va_i in TimeSeriesSplit(n_splits=N_CV, gap=GAP_DAYS).split(udays):
        out.append((np.where(d["date"].isin(udays[tr_i]))[0], np.where(d["date"].isin(udays[va_i]))[0]))
    return out


# ---------------------------------------------------------------- scoring
def r2_vs_trainmean(y, p, ytr_mean):
    return 1 - np.mean((y - p) ** 2) / np.mean((y - ytr_mean) ** 2)


def _fold_path(kind, X, d, tr, va, l1, grid):
    """Score one fold & l1_ratio along the penalty grid (warm-started). Returns list of scores
    (higher is better): R^2 vs training mean for regression, minus log-loss for classification."""
    dtr, dva = d.iloc[tr], d.iloc[va]
    ytr, yva = make_target(kind, dtr, dtr), make_target(kind, dtr, dva)
    pre = Pipeline([("win", Winsorizer()), ("sc", StandardScaler())]).fit(X[tr])
    Xtr, Xva = pre.transform(X[tr]), pre.transform(X[va])
    scores, nnz = [], []
    if kind.endswith("reg"):
        m = ElasticNet(l1_ratio=l1, warm_start=True, max_iter=20000, random_state=SEED, selection="cyclic")
        for a in sorted(grid, reverse=True):          # strong -> weak penalty
            m.set_params(alpha=a).fit(Xtr, ytr)
            scores.append((a, r2_vs_trainmean(yva, m.predict(Xva), ytr.mean())))
            nnz.append((a, int((m.coef_ != 0).sum())))
    else:
        m = LogisticRegression(l1_ratio=l1, solver="saga", max_iter=5000, tol=1e-3,
                               warm_start=True, random_state=SEED)
        for C in sorted(grid):                         # strong -> weak penalty
            m.set_params(alpha=1.0 / C).fit(Xtr, ytr)
            scores.append((C, -log_loss(yva, m.predict_proba(Xva)[:, 1], labels=[0, 1])))
            nnz.append((C, int((m.coef_ != 0).sum())))
    sd, nd = dict(scores), dict(nnz)
    return [sd[g] for g in grid], [nd[g] for g in grid]


def cv_grid(kind, X, d, folds, grid, l1s):
    jobs = [(i, j) for i in range(len(l1s)) for j in range(len(folds))]
    res = Parallel(n_jobs=N_JOBS)(delayed(_fold_path)(kind, X, d, folds[j][0], folds[j][1], l1s[i], grid)
                                  for i, j in jobs)
    S = np.zeros((len(l1s), len(folds), len(grid)))
    NZ = np.zeros_like(S)
    for (i, j), (s, nz) in zip(jobs, res):
        S[i, j], NZ[i, j] = s, nz
    return S, NZ


def tune(kind, X, d, folds):
    """Grid search; extend the penalty grid (and l1 grid at 0.1) if the optimum sits on an edge."""
    grid = list(ALPHAS_REG if kind.endswith("reg") else C_GRID)
    l1s = list(L1_GRID)
    notes = []
    for _ in range(3):
        S, NZ = cv_grid(kind, X, d, folds, grid, l1s)
        mean = S.mean(1)
        i, k = np.unravel_index(np.nanargmax(mean), mean.shape)
        null_model = NZ[i, :, k].max() == 0
        ext = False
        # regression: big alpha = strong penalty (edge is k = len-1); logistic: small C = strong penalty (k = 0)
        strong_edge = (k == len(grid) - 1) if kind.endswith("reg") else (k == 0)
        weak_edge = (k == 0) if kind.endswith("reg") else (k == len(grid) - 1)
        if weak_edge:
            f = grid[0] if kind.endswith("reg") else grid[-1]
            new = [f * 10 ** (-0.5 * s) for s in (1, 2, 3, 4)] if kind.endswith("reg") \
                else [f * 10 ** (0.5 * s) for s in (1, 2, 3, 4)]
            grid = sorted(set(grid) | set(new)); ext = True
            notes.append(f"optimum at weak-penalty edge; grid extended to {min(grid):.2g}-{max(grid):.2g}")
        if strong_edge and not null_model:
            f = grid[-1] if kind.endswith("reg") else grid[0]
            new = [f * 10 ** (0.5 * s) for s in (1, 2, 3, 4)] if kind.endswith("reg") \
                else [f * 10 ** (-0.5 * s) for s in (1, 2, 3, 4)]
            grid = sorted(set(grid) | set(new)); ext = True
            notes.append(f"optimum at strong-penalty edge with non-empty model; grid extended")
        if strong_edge and null_model:
            notes.append("optimum at strong-penalty edge = intercept-only model (all coefs 0); "
                         "extending further cannot change predictions")
        if l1s[i] == min(l1s) and min(l1s) > 0.01 and not null_model:
            l1s = sorted(set(l1s) | {0.01, 0.05}); ext = True
            notes.append("optimum at l1_ratio=0.1 edge; l1 grid extended with 0.01, 0.05")
        if not ext:
            break
    se = S[i, :, k].std(ddof=1) / np.sqrt(S.shape[1])
    return dict(kind=kind, grid=grid, l1s=l1s, S=S, NZ=NZ, best_pen=grid[k], best_l1=l1s[i],
                best_cv=float(mean[i, k]), best_cv_se=float(se), null_model=bool(null_model),
                notes=notes, k=int(k), i=int(i))


def make_model(kind, pen, l1, tol=None):
    if kind.endswith("reg"):
        return pipe(ElasticNet(alpha=pen, l1_ratio=l1, max_iter=20000, random_state=SEED))
    return pipe(LogisticRegression(alpha=1.0 / pen, l1_ratio=l1, solver="saga", max_iter=5000,
                                   tol=tol or 1e-4, random_state=SEED))


def predict(m, kind, X):
    return m.predict(X) if kind.endswith("reg") else m.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- test metrics + block bootstrap
def metrics(kind, y, p, ytr_mean):
    if kind.endswith("reg"):
        return dict(R2=r2_vs_trainmean(y, p, ytr_mean), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                    MAE=float(mean_absolute_error(y, p)),
                    RMSE_base=float(np.sqrt(np.mean((y - ytr_mean) ** 2))),
                    corr=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else 0.0)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll0 = log_loss(y, np.full_like(p, ytr_mean), labels=[0, 1])
    ll = log_loss(y, p, labels=[0, 1])
    return dict(AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p), base_rate=float(y.mean()),
                logloss=ll, logloss_base=ll0, logloss_skill=1 - ll / ll0, Brier=brier_score_loss(y, p),
                Brier_base=brier_score_loss(y, np.full_like(p, ytr_mean)))


def block_boot_idx(days, B, rng):
    ud = np.unique(days)
    pos = {d: np.where(days == d)[0] for d in ud}
    for _ in range(B):
        yield np.concatenate([pos[d] for d in rng.choice(ud, len(ud), replace=True)])


def boot_ci(kind, y, preds, ytr_mean, days, key, B=B_TEST, seed=SEED):
    """preds: dict name->pred. Returns CIs for each and for paired differences vs the first entry."""
    rng = np.random.default_rng(seed)
    names = list(preds)
    vals = {n: [] for n in names}
    for idx in block_boot_idx(days, B, rng):
        if not kind.endswith("reg") and y[idx].min() == y[idx].max():
            continue
        for n in names:
            vals[n].append(metrics(kind, y[idx], preds[n][idx], ytr_mean)[key])
    out = {}
    for n in names:
        v = np.array(vals[n]); out[n] = (float(np.quantile(v, .025)), float(np.quantile(v, .975)))
        if n != names[0]:
            dv = np.array(vals[names[0]]) - v
            out[f"{names[0]}-{n}"] = (float(dv.mean()), float(np.quantile(dv, .025)), float(np.quantile(dv, .975)))
    return out


# ---------------------------------------------------------------- HGB comparator (same folds)
HGB_GRID = [dict(learning_rate=0.05, max_leaf_nodes=15, max_iter=200, min_samples_leaf=200),
            dict(learning_rate=0.05, max_leaf_nodes=31, max_iter=300, min_samples_leaf=100),
            dict(learning_rate=0.02, max_leaf_nodes=7, max_iter=300, min_samples_leaf=400)]


def hgb(kind, params):
    cls = HistGradientBoostingRegressor if kind.endswith("reg") else HistGradientBoostingClassifier
    return cls(random_state=SEED, early_stopping=False, l2_regularization=1.0, **params)


def tune_hgb(kind, X, d, folds):
    best = None
    for prm in HGB_GRID:
        sc = []
        for tr, va in folds:
            dtr, dva = d.iloc[tr], d.iloc[va]
            ytr, yva = make_target(kind, dtr, dtr), make_target(kind, dtr, dva)
            m = hgb(kind, prm).fit(X[tr], ytr)
            p = predict(m, kind, X[va])
            sc.append(r2_vs_trainmean(yva, p, ytr.mean()) if kind.endswith("reg")
                      else -log_loss(yva, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        if best is None or np.mean(sc) > best[1]:
            best = (prm, float(np.mean(sc)))
    return best


# ---------------------------------------------------------------- one full analysis on a subset
def run_subset(name, d, do_hgb=True, feat_sets=None):
    d = d.sort_values("t").reset_index(drop=True)
    udays = np.array(sorted(d["date"].unique()))
    n_test = int(round(TEST_FRAC * len(udays)))
    test_days, train_days = udays[-n_test:], udays[:-n_test]
    dtr, dte = d[d["date"].isin(train_days)].reset_index(drop=True), d[d["date"].isin(test_days)].reset_index(drop=True)
    Xall_tr, Xall_te = build_X(dtr), build_X(dte)
    folds = day_folds(train_days, dtr)
    feat_sets = feat_sets or {"full": FEATS_FULL, "nuis_narrow": NUIS_NARROW, "nuis_broad": NUIS_BROAD}
    res = dict(n_train=len(dtr), n_test=len(dte), train_days=[str(train_days[0])[:10], str(train_days[-1])[:10]],
               test_days=[str(test_days[0])[:10], str(test_days[-1])[:10]], n_train_days=len(train_days),
               n_test_days=len(test_days),
               folds=[dict(n_tr=len(a), n_va=len(b), va_from=str(dtr['date'].iloc[b[0]])[:10],
                           va_to=str(dtr['date'].iloc[b[-1]])[:10]) for a, b in folds], tasks={})
    te_days = dte["date"].to_numpy()
    for kind in ["raw_reg", "raw_clf", "sf_reg", "sf_clf"]:
        ytr, yte = make_target(kind, dtr, dtr), make_target(kind, dtr, dte)
        task = dict(train_target_mean=float(ytr.mean()))
        if kind.endswith("clf"):
            cont = make_target(kind.replace("clf", "reg"), dtr, dtr)
            task["threshold_train"] = float(np.quantile(cont, Q_BIG))
        preds, models = {}, {}
        for fs, cols in feat_sets.items():
            t0 = time.time()
            tu = tune(kind, Xall_tr[cols].to_numpy(), dtr, folds)
            m = make_model(kind, tu["best_pen"], tu["best_l1"]).fit(Xall_tr[cols].to_numpy(), ytr)
            p = predict(m, kind, Xall_te[cols].to_numpy())
            preds[fs], models[fs] = p, m
            task[fs] = dict(best_pen=float(tu["best_pen"]), best_l1=float(tu["best_l1"]), cv=tu["best_cv"],
                            cv_se=tu["best_cv_se"], null_model=tu["null_model"], notes=tu["notes"],
                            n_nonzero=int((m[-1].coef_ != 0).sum()),
                            test=metrics(kind, yte, p, ytr.mean()), secs=round(time.time() - t0, 1))
            task[fs]["_tune"] = tu
            print(f"[{name}] {kind} {fs}: pen={tu['best_pen']:.3g} l1={tu['best_l1']} cv={tu['best_cv']:.4f} "
                  f"test={task[fs]['test']} ({task[fs]['secs']}s) {tu['notes']}", flush=True)
        if do_hgb and kind.startswith("raw"):
            prm, cvs = tune_hgb(kind, Xall_tr[FEATS_FULL].to_numpy(), dtr, folds)
            mh = hgb(kind, prm).fit(Xall_tr[FEATS_FULL].to_numpy(), ytr)
            preds["hgb"] = predict(mh, kind, Xall_te[FEATS_FULL].to_numpy())
            task["hgb"] = dict(params=prm, cv=cvs, test=metrics(kind, yte, preds["hgb"], ytr.mean()))
            print(f"[{name}] {kind} hgb: {prm} cv={cvs:.4f} test={task['hgb']['test']}", flush=True)
        key = "R2" if kind.endswith("reg") else "AUC"
        task["boot"] = boot_ci(kind, yte, preds, ytr.mean(), te_days, key)
        if kind.endswith("clf"):
            task["boot_logloss_skill"] = boot_ci(kind, yte, preds, ytr.mean(), te_days, "logloss_skill",
                                                 B=300)
        task["_preds"], task["_yte"], task["_models"] = preds, yte, models
        res["tasks"][kind] = task
    res["_dtr"], res["_dte"], res["_folds"] = dtr, dte, folds
    return res


# ---------------------------------------------------------------- stability
def _stab_one(kind, pen, l1, X, dtr, idx):
    d_b = dtr.iloc[idx]
    y = make_target(kind, d_b, d_b)
    m = make_model(kind, pen, l1, tol=1e-3 if kind.endswith("clf") else None).fit(X[idx], y)
    return m[-1].coef_.ravel()


def stability(kind, res, B):
    t = res["tasks"][kind]["full"]
    dtr = res["_dtr"]
    X = build_X(dtr)[FEATS_FULL].to_numpy()
    rng = np.random.default_rng(SEED + 1)
    idxs = list(block_boot_idx(dtr["date"].to_numpy(), B, rng))
    coefs = np.array(Parallel(n_jobs=N_JOBS)(delayed(_stab_one)(kind, t["best_pen"], t["best_l1"], X, dtr, i)
                                             for i in idxs))
    full = res["tasks"][kind]["_models"]["full"][-1].coef_.ravel()
    rows = []
    for j, f in enumerate(FEATS_FULL):
        c = coefs[:, j]
        nz = c[c != 0]
        sign_cons = float(max((nz > 0).mean(), (nz < 0).mean())) if len(nz) else np.nan
        rows.append(dict(feature=f, coef_full=full[j], sel_freq=float((c != 0).mean()),
                         median=float(np.median(c)), lo=float(np.quantile(c, .025)), hi=float(np.quantile(c, .975)),
                         sign_consistency=sign_cons))
    df = pd.DataFrame(rows)
    df["interpretable"] = (df.sel_freq >= 0.5) & (df.sign_consistency >= 0.9) & ((df.lo > 0) | (df.hi < 0))
    return df.sort_values("median", key=np.abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- plots
def plot_target(d, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    y = d["rev_30"]
    ax[0].hist(y.clip(-20, 20), bins=161, color="#3b6ea5")
    ax[0].axvline(np.quantile(y, Q_BIG), color="#c0392b", ls="--", label=f"75th pct (all rows) = {np.quantile(y, Q_BIG):.2f}")
    ax[0].set(title=f"rev_30 (clipped to +/-20 for display); {100*(y==0).mean():.1f}% exact zeros",
              xlabel="rev_30 (bps, inferred)", ylabel="events"); ax[0].legend(fontsize=8)
    z = y / np.maximum(d["rv_300"], np.quantile(d["rv_300"], .05))
    ax[1].hist(z.clip(-3, 3), bins=121, color="#5b8c5a")
    ax[1].set(title="scale-free target rev_30 / max(rv_300, floor)", xlabel="z")
    q = d.groupby(pd.qcut(d["rv_300"], 5, labels=False))["rev_30"]
    thr = np.quantile(y, Q_BIG)
    ax[2].bar(np.arange(5) - 0.2, q.apply(lambda s: (s > thr).mean()), 0.4, label="P(raw big reversal)", color="#3b6ea5")
    qz = pd.Series(z.values).groupby(pd.qcut(d["rv_300"], 5, labels=False).values)
    ax[2].bar(np.arange(5) + 0.2, qz.apply(lambda s: (s > np.quantile(z, Q_BIG)).mean()), 0.4,
              label="P(scale-free big reversal)", color="#5b8c5a")
    ax[2].axhline(0.25, color="k", lw=0.8, ls=":")
    ax[2].set(title="Class balance by rv_300 quintile", xlabel="rv_300 quintile (0 = calmest)", ylabel="share labelled 1")
    ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_cv(task, title, path, reg):
    tu = task["full"]["_tune"]
    M = tu["S"].mean(1)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(tu["l1s"])), [str(v) for v in tu["l1s"]])
    ax.set_xticks(range(len(tu["grid"])), [f"{v:.1e}" for v in tu["grid"]], rotation=90, fontsize=7)
    ax.scatter([tu["k"]], [tu["i"]], marker="*", s=250, color="red", label="chosen")
    ax.set(xlabel="alpha" if reg else "C = 1/alpha", ylabel="l1_ratio", title=title)
    fig.colorbar(im, ax=ax, label="mean CV R^2 vs train mean" if reg else "mean CV -log-loss")
    ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_reg(task, path, title):
    y, p = task["_yte"], task["_preds"]["full"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(p, y, s=3, alpha=0.25, color="#3b6ea5")
    lo, hi = np.quantile(y, [.005, .995])
    ax[0].set(ylim=(lo, hi), xlabel="predicted", ylabel="actual", title=f"{title}: predicted vs actual (test)")
    ax[0].axhline(0, color="k", lw=0.5)
    b = pd.qcut(p, 10, labels=False, duplicates="drop")
    g = pd.DataFrame(dict(p=p, y=y, b=b)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), s=("y", "sem"))
    ax[1].errorbar(g.p, g.y, yerr=1.96 * g.s, fmt="o-", color="#c0392b")
    mn, mx = g.p.min(), g.p.max(); ax[1].plot([mn, mx], [mn, mx], "k:", label="y = x")
    ax[1].set(xlabel="mean predicted (decile)", ylabel="mean actual +/- 95% CI", title="binned calibration (test)")
    ax[1].legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_clf(task, path, title):
    y = task["_yte"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n, c in [("full", "#c0392b"), ("nuis_narrow", "#7f8c8d"), ("nuis_broad", "#3b6ea5"), ("hgb", "#5b8c5a")]:
        if n not in task["_preds"]:
            continue
        p = task["_preds"][n]
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, color=c, label=f"{n} AUC={roc_auc_score(y, p):.3f}")
    ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(xlabel="FPR", ylabel="TPR", title=f"{title}: ROC (test)")
    ax[0].legend(fontsize=8)
    p = task["_preds"]["full"]
    fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[1].plot(mp, fr, "o-", color="#c0392b", label="elastic net (full)")
    ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set(xlabel="mean predicted", ylabel="observed frequency",
                                               title="calibration (test, quantile bins)", xlim=(0, max(.6, mp.max() + .05)),
                                               ylim=(0, max(.6, fr.max() + .05)))
    ax[1].legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_coef(st, path, title):
    st = st.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.32 * len(st) + 1.5), gridspec_kw=dict(width_ratios=[3, 1]), sharey=True)
    y = np.arange(len(st))
    col = np.where(st.interpretable, "#c0392b", "#95a5a6")
    ax[0].errorbar(st["median"], y, xerr=[st["median"] - st.lo, st.hi - st["median"]], fmt="none", ecolor=col)
    ax[0].scatter(st["median"], y, color=col, zorder=3)
    ax[0].axvline(0, color="k", lw=0.6)
    ax[0].set_yticks(y, st.feature); ax[0].set(xlabel="standardised coefficient (median, 95% bootstrap interval)",
                                              title=title)
    ax[1].barh(y, st.sel_freq, color=col); ax[1].axvline(0.5, color="k", ls=":")
    ax[1].set(xlabel="selection frequency", xlim=(0, 1))
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- main
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    t0 = time.time()
    raw = pd.read_parquet(DATA)
    h = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
    meta = dict(data=DATA, sha256=h, mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(DATA))),
                python=sys.version.split()[0], sklearn=sklearn.__version__, pandas=pd.__version__,
                numpy=np.__version__, seed=SEED)
    d = raw[(raw["type"] == "5m_only") & (raw["regime"] == "pre")].copy()
    ctrl = raw[(raw["type"] == "placebo") & (raw["regime"] == "pre")].copy()

    # ---- data checks
    chk = dict(shape=list(d.shape), n_days=int(d["date"].nunique()), rows_per_day=d.groupby("date").size().describe().to_dict(),
               missing=int(d.isna().sum().sum()), dup_rows=int(d.duplicated().sum()),
               constant_cols=[c for c in d.columns if d[c].nunique() <= 1],
               t_mod_300=int((d["t"] % 300 != 0).sum()),
               rev_eq_minus_predir_fwd=bool(np.allclose(d["rev_30"], -d["pre_dir"] * d["fwd_30"])),
               zero_share={c: float((d[c] == 0).mean()) for c in ["ret_10", "fwd_30", "ret_60", "fwd_60"]},
               sd={c: float(d[c].std()) for c in ["ret_10", "fwd_30", "ret_60", "fwd_60", "rv_300"]},
               trades_10_median=float(np.exp(d["count_10"]).median()),
               target=dict(mean=float(d.rev_30.mean()), sd=float(d.rev_30.std()), skew=float(d.rev_30.skew()),
                           kurt=float(d.rev_30.kurt()), q75=float(d.rev_30.quantile(.75)),
                           zero_share=float((d.rev_30 == 0).mean())),
               zero_by_activity=d.groupby(pd.qcut(d["count_10"], 5, labels=False))["rev_30"].apply(lambda s: float((s == 0).mean())).to_dict(),
               tails={c: [float(d[c].quantile(q)) for q in (0, .001, .5, .999, 1)] for c in SIGNED + UNSIGNED})
    Xd = build_X(d)
    C = Xd.corr()
    chk["high_corr_pairs"] = [(a, b, round(float(C.loc[a, b]), 3)) for i, a in enumerate(C.columns)
                              for b in C.columns[i + 1:] if abs(C.loc[a, b]) > 0.9]
    chk["corr_with_target"] = {c: round(float(np.corrcoef(Xd[c], d["rev_30"])[0, 1]), 4) for c in Xd.columns}
    plot_target(d, os.path.join(FIG, "01_target_distribution.png"))

    # ---- main analysis
    main_res = run_subset("5m_only/pre", d)
    # ---- negative control: identical pipeline on placebo/pre
    ctrl_res = run_subset("placebo/pre", ctrl, do_hgb=False)

    # ---- paired (same test days) comparison main vs control
    cmp = {}
    rng = np.random.default_rng(SEED + 7)
    for kind in ["raw_reg", "raw_clf", "sf_reg", "sf_clf"]:
        key = "R2" if kind.endswith("reg") else "AUC"
        a, b = main_res["tasks"][kind], ctrl_res["tasks"][kind]
        da, db = main_res["_dte"]["date"].to_numpy(), ctrl_res["_dte"]["date"].to_numpy()
        ud = np.unique(da)
        pa, pb = {x: np.where(da == x)[0] for x in ud}, {x: np.where(db == x)[0] for x in ud}
        diffs, incs = [], []
        for _ in range(B_TEST):
            dd = rng.choice(ud, len(ud))
            ia, ib = np.concatenate([pa[x] for x in dd]), np.concatenate([pb[x] for x in dd])
            ma = metrics(kind, a["_yte"][ia], a["_preds"]["full"][ia], a["train_target_mean"])[key]
            mb = metrics(kind, b["_yte"][ib], b["_preds"]["full"][ib], b["train_target_mean"])[key]
            na = metrics(kind, a["_yte"][ia], a["_preds"]["nuis_narrow"][ia], a["train_target_mean"])[key]
            nb = metrics(kind, b["_yte"][ib], b["_preds"]["nuis_narrow"][ib], b["train_target_mean"])[key]
            diffs.append(ma - mb); incs.append((ma - na) - (mb - nb))
        cmp[kind] = dict(metric=key, main=a["full"]["test"][key], control=b["full"]["test"][key],
                         diff=float(np.mean(diffs)), diff_ci=[float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))],
                         incr_diff=float(np.mean(incs)), incr_diff_ci=[float(np.quantile(incs, .025)), float(np.quantile(incs, .975))])

    # ---- stability
    stab = {}
    for kind, B in [("raw_reg", B_STAB_REG), ("raw_clf", B_STAB_CLF), ("sf_reg", B_STAB_REG), ("sf_clf", B_STAB_CLF)]:
        if main_res["tasks"][kind]["full"]["null_model"]:
            stab[kind] = None; continue
        stab[kind] = stability(kind, main_res, B)
        stab[kind].to_csv(os.path.join(OUT, f"stability_{kind}.csv"), index=False)
        plot_coef(stab[kind], os.path.join(FIG, f"04_coef_{kind}.png"),
                  f"{kind}: bootstrap coefficients (B={B}, day blocks); red = interpretable")

    # ---- plots
    for kind, reg in [("raw_reg", True), ("raw_clf", False), ("sf_reg", True), ("sf_clf", False)]:
        plot_cv(main_res["tasks"][kind], f"{kind}: CV grid (5 forward-chaining day folds)", os.path.join(FIG, f"02_cv_{kind}.png"), reg)
        (plot_reg if reg else plot_clf)(main_res["tasks"][kind], os.path.join(FIG, f"03_test_{kind}.png"), kind)

    out = dict(meta=meta, checks=chk, main=strip(main_res), control=strip(ctrl_res), main_vs_control=cmp,
               stability={k: (v.to_dict(orient="records") if v is not None else None) for k, v in stab.items()},
               runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("done in", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
