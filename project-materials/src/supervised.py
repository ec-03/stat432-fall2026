"""Supervised prediction of post-settlement reversal, per (type x regime) cell.

Validation (identical for all models):
  * within each cell, the last 20% of days form the test set (touched once);
  * on the first 80%: blocked forward-chaining CV over sorted days
    (TimeSeriesSplit, 5 folds, 1-day gap);
  * response winsorisation (0.1/99.9%) and the big_reversal threshold (75th pct)
    are computed on the training fold only; scaling lives inside Pipelines.
"""
import itertools, json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, log_loss
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
from common import *

set_style()
RESP = "rev_30"
FEATS = ["imb_5", "imb_10", "imb_30", "nflow_5", "nflow_10", "nflow_30", "vol_spike_10",
         "ret_10", "ret_60", "rv_300", "count_10", "abs_ret_10", "abs_imb_10", "abs_nflow_10",
         "aligned_imb_10", "hod_sin", "hod_cos", "dow_sin", "dow_cos"]
CELLS = [(ty, rg) for ty in ["5m_only", "15m", "placebo"] for rg in ["pre", "post"]]


def prep(f):
    f = f.copy()
    f["abs_ret_10"] = f.ret_10.abs()
    f["abs_imb_10"] = f.imb_10.abs()
    f["abs_nflow_10"] = f.nflow_10.abs()
    f["aligned_imb_10"] = f.imb_10 * f.pre_dir
    f["dow_sin"] = np.sin(2 * np.pi * f.dow / 7); f["dow_cos"] = np.cos(2 * np.pi * f.dow / 7)
    return f


def split_cell(g):
    days = np.sort(g.date.unique())
    ntest = int(round(0.2 * len(days)))
    test_days = days[-ntest:]
    tr = g[~g.date.isin(test_days)].reset_index(drop=True)
    te = g[g.date.isin(test_days)].reset_index(drop=True)
    return tr, te


def day_folds(tr, n_splits=5, gap=1):
    days = np.sort(tr.date.unique())
    tss = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    for a, b in tss.split(days):
        yield np.where(tr.date.isin(days[a]))[0], np.where(tr.date.isin(days[b]))[0]


MODELS = {
    "Elastic net": dict(
        reg=lambda p: make_pipeline(StandardScaler(), ElasticNet(alpha=p["alpha"], l1_ratio=p["l1"], max_iter=5000, random_state=SEED)),
        clf=lambda p: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], l1_ratio=p["l1"], solver="saga", max_iter=3000, random_state=SEED)),
        reg_grid=[dict(alpha=a, l1=l) for a in np.logspace(-3, 0.5, 8) for l in [0.1, 0.5, 0.9, 1.0]],
        clf_grid=[dict(C=c, l1=l) for c in np.logspace(-3, 0, 5) for l in [0.1, 0.5, 0.9]]),
    "Gradient boosting": dict(
        reg=lambda p: HistGradientBoostingRegressor(learning_rate=p["lr"], max_leaf_nodes=p["leaves"], max_iter=p["it"], min_samples_leaf=200, l2_regularization=1.0, random_state=SEED),
        clf=lambda p: HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"], max_iter=p["it"], min_samples_leaf=200, l2_regularization=1.0, random_state=SEED),
        reg_grid=[dict(lr=lr, leaves=lv, it=it) for lr in [0.02, 0.05] for lv in [7, 15] for it in [100, 300]],
        clf_grid=[dict(lr=lr, leaves=lv, it=it) for lr in [0.02, 0.05] for lv in [7, 15] for it in [100, 300]]),
    "k-NN": dict(
        reg=lambda p: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p["k"])),
        clf=lambda p: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=p["k"])),
        reg_grid=[dict(k=k) for k in [50, 150, 400, 1000]],
        clf_grid=[dict(k=k) for k in [50, 150, 400, 1000]]),
}


def targets(y_tr, y_other):
    """Winsorise with training quantiles; big_reversal threshold = training 75th pct."""
    lo, hi = np.quantile(y_tr, [0.001, 0.999])
    ytr, yot = np.clip(y_tr, lo, hi), np.clip(y_other, lo, hi)
    thr = np.quantile(ytr, 0.75)
    return ytr, yot, (ytr > thr).astype(int), (yot > thr).astype(int)


def cv_select(task, name, X, y, folds, z=None):
    spec = MODELS[name]
    best, best_score = None, -np.inf
    grid = spec[f"{'reg' if task == 'reg' else 'clf'}_grid"]
    if "k" in grid[0]:
        grid = [p for p in grid if p["k"] <= min(len(a) for a, _ in folds) // 2] or [dict(k=25)]
    for p in grid:
        scores = []
        for a, b in folds:
            ytr, yva, btr, bva = targets(y[a], y[b])
            if task == "reg":
                m = spec["reg"](p).fit(X[a], ytr)
                scores.append(-mean_squared_error(yva, m.predict(X[b])))
            else:
                if task == "clfz":
                    _, _, btr, bva = targets(z[a], z[b])
                m = spec["clf"](p).fit(X[a], btr)
                scores.append(roc_auc_score(bva, m.predict_proba(X[b])[:, 1]))
        sc = np.mean(scores)
        if sc > best_score:
            best, best_score = p, sc
    return best, best_score


def boot_ci(days, y, yhat, fn, B=500, seed=SEED):
    r = np.random.default_rng(seed)
    ud = np.unique(days); groups = {d: np.where(days == d)[0] for d in ud}
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[d] for d in r.choice(ud, len(ud), replace=True)])
        try:
            vals.append(fn(y[idx], yhat[idx]))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


def main():
    f = prep(load_events()[0])
    rows, coefs, perm = [], {}, {}
    for ty, rg in CELLS:
        g = f[(f.type == ty) & (f.regime == rg)].sort_values("t")
        tr, te = split_cell(g)
        Xtr, Xte = tr[FEATS].to_numpy(), te[FEATS].to_numpy()
        ytr_raw, yte_raw = tr[RESP].to_numpy(), te[RESP].to_numpy()
        folds = list(day_folds(tr))
        ytr, yte, btr, bte = targets(ytr_raw, yte_raw)
        # volatility-standardised reversal (scale = pre-t 5-min realised vol, rescaled to 30s)
        ztr_raw = ytr_raw / (tr.rv_300.to_numpy() * np.sqrt(30 / 300) + 0.1)
        zte_raw = yte_raw / (te.rv_300.to_numpy() * np.sqrt(30 / 300) + 0.1)
        _, _, bztr, bzte = targets(ztr_raw, zte_raw)
        dte = te.date.to_numpy()
        for name in MODELS:
            t0 = time.time()
            p_r, cv_r = cv_select("reg", name, Xtr, ytr_raw, folds)
            p_c, cv_c = cv_select("clf", name, Xtr, ytr_raw, folds)
            p_z, cv_z = cv_select("clfz", name, Xtr, ytr_raw, folds, z=ztr_raw)
            mz = MODELS[name]["clf"](p_z).fit(Xtr, bztr)
            pz = np.clip(mz.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
            aucz = roc_auc_score(bzte, pz); aucz_ci = boot_ci(dte, bzte, pz, roc_auc_score)
            llz = log_loss(bzte, pz) - log_loss(bzte, np.full(len(bzte), bztr.mean()))
            mr = MODELS[name]["reg"](p_r).fit(Xtr, ytr)
            mc = MODELS[name]["clf"](p_c).fit(Xtr, btr)
            yh = mr.predict(Xte); ph = np.clip(mc.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
            r2 = r2_score(yte, yh); rmse = np.sqrt(mean_squared_error(yte, yh))
            auc = roc_auc_score(bte, ph); ll = log_loss(bte, ph)
            r2_ci = boot_ci(dte, yte, yh, r2_score)
            auc_ci = boot_ci(dte, bte, ph, roc_auc_score)
            rows.append(dict(cell=f"{ty}-{rg}", type=ty, regime=rg, model=name, n_train=len(tr), n_test=len(te),
                             r2=r2, r2_lo=r2_ci[0], r2_hi=r2_ci[1], rmse=rmse,
                             rmse_base=np.sqrt(np.mean((yte - ytr.mean()) ** 2)),
                             auc=auc, auc_lo=auc_ci[0], auc_hi=auc_ci[1], logloss=ll,
                             logloss_base=log_loss(bte, np.full(len(bte), btr.mean())),
                             aucz=aucz, aucz_lo=aucz_ci[0], aucz_hi=aucz_ci[1], dllz=llz,
                             params_reg=json.dumps(p_r), params_clf=json.dumps(p_c), cv_auc=cv_c, cv_mse=-cv_r))
            print(f"{ty:8s} {rg:5s} {name:18s} R2={r2:+.4f} [{r2_ci[0]:+.4f},{r2_ci[1]:+.4f}] AUC={auc:.3f} [{auc_ci[0]:.3f},{auc_ci[1]:.3f}] AUCz={aucz:.3f} [{aucz_ci[0]:.3f},{aucz_ci[1]:.3f}] ({time.time()-t0:.0f}s) {p_r} {p_c}", flush=True)
            if name == "Elastic net":
                coefs[(ty, rg, "reg")] = mr[-1].coef_
                coefs[(ty, rg, "clf")] = mc[-1].coef_.ravel()
                coefs[(ty, rg, "clfz")] = mz[-1].coef_.ravel()
            if name == "Gradient boosting":
                pi = permutation_importance(mz, Xte, bzte, scoring="roc_auc", n_repeats=10, random_state=SEED)
                perm[(ty, rg)] = pi.importances_mean
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "supervised_results.csv", index=False)
    pd.DataFrame({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in coefs.items()}, index=FEATS).to_csv(TAB / "en_coefs.csv")
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in perm.items()}, index=FEATS).to_csv(TAB / "gbm_perm.csv")
    make_outputs()


def make_outputs():
    res = pd.read_csv(TAB / "supervised_results.csv")
    # ---- LaTeX table ----
    t = res.copy()
    t["Cell"] = t.type.str.replace("_", r"\_") + " / " + t.regime
    t["$R^2$ (\\%)"] = t.apply(lambda r: f"{100*r.r2:.2f} [{100*r.r2_lo:.2f}, {100*r.r2_hi:.2f}]", axis=1)
    t["RMSE"] = t.rmse.map("{:.2f}".format)
    t["AUC"] = t.apply(lambda r: f"{r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]", axis=1)
    t["AUC$_z$"] = t.apply(lambda r: f"{r.aucz:.3f} [{r.aucz_lo:.3f}, {r.aucz_hi:.3f}]", axis=1)
    t["Model"] = t.model.replace({"Gradient boosting": "GBM", "Elastic net": "EN"})
    t.loc[t.duplicated("Cell"), "Cell"] = ""
    t = t[["Cell", "Model", "$R^2$ (\\%)", "RMSE", "AUC", "AUC$_z$"]]
    (TAB / "supervised.tex").write_text(t.to_latex(index=False, escape=False))
    # ---- figure: test AUC and R2 with CIs per cell ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    cells = [f"{ty}-{rg}" for ty, rg in CELLS]
    models = list(MODELS)
    for k, (met, lo, hi, ref, lab, sc) in enumerate([("r2", "r2_lo", "r2_hi", 0, "test $R^2$ (%)", 100),
                                                    ("auc", "auc_lo", "auc_hi", 0.5, "test AUC, raw big reversal", 1),
                                                    ("aucz", "aucz_lo", "aucz_hi", 0.5, "test AUC, vol-standardised", 1)]):
        for j, mname in enumerate(models):
            d = res[res.model == mname].set_index("cell").reindex(cells)
            x = np.arange(len(cells)) + (j - 1) * 0.25
            ax[k].errorbar(x, d[met] * sc, yerr=[(d[met] - d[lo]) * sc, (d[hi] - d[met]) * sc], fmt="o", ms=5,
                           color=CAT[j], capsize=2, lw=1, label=mname)
        ax[k].axhline(ref, color="k", lw=0.6)
        ax[k].set_xticks(np.arange(len(cells)), [c.replace("_only", "").replace("-", "\n") for c in cells])
        ax[k].set_ylabel(lab); ax[k].grid(alpha=0.25, lw=0.5, axis="y")
        for b in [1.5, 3.5]:
            ax[k].axvline(b, color="0.8", lw=0.8)
    ax[0].legend(frameon=False, fontsize=8)
    ax[2].set_ylim(ax[1].get_ylim())
    fig.tight_layout(); savefig(fig, "fig_supervised")
    # ---- figure: EN coefficients + GBM permutation importance ----
    co = pd.read_csv(TAB / "en_coefs.csv", index_col=0)
    pm = pd.read_csv(TAB / "gbm_perm.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(FEATS))
    for j, (ty, rg) in enumerate([("5m_only", "pre"), ("5m_only", "post"), ("placebo", "pre")]):
        c = CAT[j] if ty == "5m_only" else COLORS["other"]
        ax[0].barh(y + (j - 1) * 0.27, co[f"{ty}|{rg}|reg"], 0.25, color=[COLORS["pre"], COLORS["post"], COLORS["other"]][j], label=f"{ty} {rg}")
        ax[1].barh(y + (j - 1) * 0.27, pm[f"{ty}|{rg}"] * 100, 0.25, color=[COLORS["pre"], COLORS["post"], COLORS["other"]][j], label=f"{ty} {rg}")
    ax[0].set_yticks(y, FEATS); ax[0].invert_yaxis()
    ax[0].axvline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5)
    ax[0].set_xlabel("elastic-net regression coefficient (bps per SD)")
    ax[1].set_xlabel("GBM perm. importance, vol-std. target (AUC drop ×100)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); savefig(fig, "fig_importance")


if __name__ == "__main__":
    import sys
    make_outputs() if "--outputs" in sys.argv else main()
