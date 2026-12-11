"""PCA + clustering (k-means, GMM) on 120-dim normalised signed-flow profiles."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from common import *

set_style()
f, fp, _ = load_events()
m = f.regime.notna().to_numpy()
f = f[m].reset_index(drop=True); fp = fp[m]
fp = np.clip(fp, *np.quantile(fp, [0.001, 0.999]))
off = np.arange(-60, 60)
NPC = 10

Z = StandardScaler().fit_transform(fp)
pca = PCA(n_components=30, random_state=SEED).fit(Z)
S = pca.transform(Z)[:, :NPC]
evr = pca.explained_variance_ratio_

# identify the "pre-settlement" PC: largest share of squared loading on [t-10, t)
pre_mask = (off >= -10) & (off < 0)
share = (pca.components_[:NPC, pre_mask] ** 2).sum(1)
k_spike = int(np.argmax(share))
print("EVR first 10:", evr[:10].round(4), " spike PC:", k_spike + 1, "loading share on [t-10,t):", share[k_spike].round(3))

# ---- Fig: scree + loadings ----
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
ax[0].bar(np.arange(1, 31), evr * 100, color=CAT[0], width=0.7)
ax[0].plot(np.arange(1, 31), np.full(30, 100 / 120), color="k", ls=":", lw=1, label="1/120 (white noise)")
ax[0].set_xlabel("principal component"); ax[0].set_ylabel("% variance explained"); ax[0].legend(frameon=False)
for k, c in zip(range(3), CAT[:3]):
    ax[1].plot(off, pca.components_[k], color=c, lw=1.3, label=f"PC{k+1} ({evr[k]*100:.1f}%)")
ax[1].axvline(0, color="k", lw=0.6); ax[1].axhline(0, color="k", lw=0.4)
ax[1].set_xlabel("seconds relative to boundary $t$"); ax[1].set_ylabel("loading"); ax[1].legend(frameon=False, ncol=3, loc="upper left")
ax[1].grid(alpha=0.25, lw=0.5)
fig.tight_layout(); savefig(fig, "fig_pca")

# ---- PC score comparison by type x regime ----
f["pc_spike"] = np.abs(S[:, k_spike])
rows = []
for ty in TYPE_ORDER:
    for rg in ["pre", "post"]:
        v = f.loc[(f.type == ty) & (f.regime == rg), "pc_spike"]
        rows.append(dict(type=ty, regime=rg, mean=v.mean(), se=v.std() / np.sqrt(len(v))))
pcs = pd.DataFrame(rows)

# ---- clustering on top PCs of the |flow| (intensity) profiles ----
# Direction is symmetric (pushes can go either way), so clusters on signed
# profiles mostly split buy vs sell and isolate extreme events. We therefore
# cluster on the PCs of log(1+|flow|) profiles, which encode timing/intensity.
A = np.log1p(np.abs(fp))
ZA = StandardScaler().fit_transform(A)
pcaA = PCA(n_components=NPC, random_state=SEED).fit(ZA)
S_sign = S
S = pcaA.transform(ZA)
print("intensity PCA EVR:", pcaA.explained_variance_ratio_.round(3))
rs = np.random.default_rng(SEED)
sub = rs.choice(len(S), 20000, replace=False)
sil = {}
for k in range(2, 9):
    km = KMeans(k, n_init=5, random_state=SEED).fit(S[sub])
    sil[k] = silhouette_score(S[sub], km.labels_, sample_size=8000, random_state=SEED)
bic = {}
for k in range(1, 9):
    g = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2).fit(S[sub])
    bic[k] = g.bic(S[sub])
k_km = max(sil, key=sil.get); k_gm = min(bic, key=bic.get)
print("silhouette:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", k_km)
print("BIC:", {k: round(v) for k, v in bic.items()}, "-> k =", k_gm)
km = KMeans(k_km, n_init=10, random_state=SEED).fit(S)
gm = GaussianMixture(k_gm, covariance_type="full", random_state=SEED, n_init=2).fit(S)
f["km"] = km.labels_; f["gm"] = gm.predict(S)


def spike_score(lab):
    """cluster-mean |flow| in [t-10,t) relative to [t-60,t-30)."""
    out = {}
    for c in np.unique(lab):
        prof = np.abs(fp[lab == c]).mean(0)
        out[c] = np.abs(prof[pre_mask]).mean() / (np.abs(prof[:30]).mean() + 1e-9), np.abs(prof[pre_mask]).mean()
    return out


res = {}
for meth in ["km", "gm"]:
    sc = spike_score(f[meth].to_numpy())
    # spike clusters: cluster-mean |flow| in [t-10,t) at least 0.5 trailing-avg units AND 3x its own baseline
    spike_cl = [c for c, (r, a) in sc.items() if r > 2.5]
    if not spike_cl:  # fall back to the single most spiky cluster
        spike_cl = [max(sc, key=lambda c: sc[c][1])]
    res[meth] = (sc, spike_cl)
    f[f"{meth}_spike"] = f[meth].isin(spike_cl)
    print(meth, "cluster sizes", np.bincount(f[meth]), "spike clusters", spike_cl,
          {c: (round(r, 2), round(a, 2)) for c, (r, a) in sc.items()})

# ---- Fig: cluster mean profiles (k-means) ----
K = k_gm
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for c in range(K):
    prof = np.abs(fp[f.gm.to_numpy() == c]).mean(0)
    lab = f"{c} ({(f.gm == c).mean()*100:.0f}%)" + (" *" if c in res['gm'][1] else "")
    ax[0].plot(off, prof, color=CAT[c % 8], lw=1.6 if c in res['gm'][1] else 0.9, label=lab)
ax[0].axvline(0, color="k", lw=0.6); ax[0].set_xlabel("seconds relative to $t$"); ax[0].set_ylabel("mean |normalised flow|"); ax[0].set_yscale("log")
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
ax[0].yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4])); ax[0].yaxis.set_minor_locator(NullLocator()); ax[0].yaxis.set_major_formatter(ScalarFormatter())
ax[0].set_title(f"GMM cluster means (k={K}; * = spike cluster)"); ax[0].legend(frameon=False, fontsize=7.5, ncol=2, title="cluster (share)", title_fontsize=8)
# share of spike clusters by type x regime
share_tab = f.groupby(["type", "regime"])[["km_spike", "gm_spike"]].mean().unstack("regime") * 100
x = np.arange(len(TYPE_ORDER)); w = 0.2
for j, (meth, rg) in enumerate([("km_spike", "pre"), ("km_spike", "post"), ("gm_spike", "pre"), ("gm_spike", "post")]):
    vals = share_tab.loc[TYPE_ORDER, (meth, rg)].to_numpy()
    n = f.groupby("type").size().reindex(TYPE_ORDER).to_numpy() / 2
    ax[1].bar(x + (j - 1.5) * w, vals, w * 0.92, color=COLORS[rg], alpha=1.0 if meth == "km_spike" else 0.5,
              hatch=None if meth == "km_spike" else "//", edgecolor="white", lw=0.5,
              label=f"{'k-means' if meth=='km_spike' else 'GMM'}, {rg}")
ax[1].set_xticks(x, TYPE_ORDER); ax[1].set_ylabel("% events in spike cluster(s)")
ax[1].legend(frameon=False, fontsize=8, ncol=2); ax[1].set_title("Spike-cluster share by event type and regime")
fig.tight_layout(); savefig(fig, "fig_clusters")

# ---- table: PC score + spike shares ----
tab = pcs.pivot(index="type", columns="regime", values="mean").reindex(TYPE_ORDER)[["pre", "post"]]
tab.columns = [f"$|$PC{k_spike+1}$|$ {c}" for c in tab.columns]
for meth, nm in [("km_spike", "k-means"), ("gm_spike", "GMM")]:
    for rg in ["pre", "post"]:
        tab[f"{nm} % {rg}"] = share_tab.loc[TYPE_ORDER, (meth, rg)].to_numpy()
tab.index.name = None
tab.round(2).to_csv(TAB / "unsup_summary.csv")
tab.index = [i.replace("_", r"\_") for i in tab.index]
tab.columns = [c.replace("%", r"\%") for c in tab.columns]
(TAB / "unsup_summary.tex").write_text(tab.to_latex(float_format="%.2f", escape=False))
print(tab.round(2))
pd.Series({"k_km": k_km, "k_gm": k_gm, "spike_pc": k_spike + 1, "evr_spike": evr[k_spike],
           "evr10": evr[:10].sum(), **{f"sil{k}": v for k, v in sil.items()}}).to_csv(TAB / "unsup_meta.csv")
