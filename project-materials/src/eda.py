"""EDA: event counts, headline event-study figure, daily spike-intensity series,
empirical switch-date estimate."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from common import *

set_style()
f, fp, rp = load_events()
f["regime"] = f.regime.fillna("other")
W = 60
off = np.arange(-W, W)

# ---------- Table: events per type x regime ----------
cnt = pd.crosstab(f.type, f.regime).reindex(TYPE_ORDER)[["pre", "post"]]
days = f.groupby("regime").date.nunique()
cnt.loc["days"] = [days["pre"], days["post"]]
cnt.index = [i.replace("_", r"\_") for i in cnt.index]; cnt.index.name = None
cnt.columns = ["Pre (May 1--Jul 31)", "Post (Aug 22--Oct 31)"]
(TAB / "event_counts.tex").write_text(cnt.to_latex(escape=False))
print(cnt)

# ---------- winsorised profiles (0.1/99.9 pct, pooled) ----------
fpw = np.clip(fp, *np.quantile(fp, [0.001, 0.999]))
rpw = np.clip(rp, *np.quantile(rp, [0.001, 0.999]))
sgn = np.sign(f.nflow_10.to_numpy())             # direction of pre-settlement flow
aligned_ret = rpw * sgn[:, None]
absf = np.abs(fpw)


def mean_ci(a):
    m = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
    return m, m - 1.96 * se, m + 1.96 * se


# ---------- Headline figure ----------
types = ["5m_only", "15m", "hour", "placebo"]
titles = {"5m_only": "5-min only boundary", "15m": "15-min boundary",
          "hour": "Top of hour", "placebo": "Placebo (mid-window)"}
fig, ax = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey="row")
for j, ty in enumerate(types):
    for rg in ["pre", "post"]:
        idx = np.where((f.type == ty) & (f.regime == rg))[0]
        for r, arr in enumerate([absf[idx], aligned_ret[idx]]):
            m, lo, hi = mean_ci(arr)
            x = off + 0.5 if r == 0 else off + 1
            ax[r, j].plot(x, m, color=COLORS[rg], ls=LS[rg], lw=1.4, label=f"{rg}-TWAP")
            ax[r, j].fill_between(x, lo, hi, color=COLORS[rg], alpha=0.2, lw=0)
    ax[0, j].set_title(titles[ty])
    for r in range(2):
        ax[r, j].axvline(0, color="k", lw=0.6, alpha=0.6)
        ax[r, j].grid(alpha=0.25, lw=0.5)
    ax[1, j].axhline(0, color="k", lw=0.5, alpha=0.5)
    ax[1, j].set_xlabel("seconds relative to boundary $t$")
ax[0, 0].set_ylabel("mean |signed flow|\n(× trailing 30-min avg)")
ax[1, 0].set_ylabel("cum. return from $t$, bps\n(signed by pre-$t$ flow)")
ax[0, 0].legend(frameon=False, loc="upper left")
fig.tight_layout()
savefig(fig, "fig_event_study")

# zoomed version of the aligned return post-t for 5m_only vs placebo (reversal)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for j, ty in enumerate(["5m_only", "15m", "placebo"]):
    for rg in ["pre", "post"]:
        idx = np.where((f.type == ty) & (f.regime == rg))[0]
        a = aligned_ret[idx][:, W:]  # from t onward
        m, lo, hi = mean_ci(a)
        x = np.arange(1, W + 1)
        ax[j].plot(x, m, color=COLORS[rg], ls=LS[rg], lw=1.4, label=f"{rg}-TWAP")
        ax[j].fill_between(x, lo, hi, color=COLORS[rg], alpha=0.2, lw=0)
    ax[j].axhline(0, color="k", lw=0.5); ax[j].set_title(titles[ty]); ax[j].grid(alpha=0.25, lw=0.5)
    ax[j].set_xlabel("seconds after $t$")
ax[0].set_ylabel("cum. return after $t$, bps\n(+ = continuation of pre-$t$ flow)")
ax[0].legend(frameon=False)
fig.tight_layout(); savefig(fig, "fig_post_t_drift")

# ---------- Daily spike intensity ----------
grid = f[f.type.isin(["5m_only", "15m", "placebo"])].copy()
g_idx = grid.index.to_numpy()
base = absf[g_idx, :30].mean(1)
grid["diffuse"] = absf[g_idx, W - 10:W - 2].mean(1)          # [t-10, t-2)
grid["lastsec"] = absf[g_idx, W - 1]                          # second t-1
grid["base"] = base
grid["cls"] = np.where(grid.type == "placebo", "placebo", "grid")
daily = grid.groupby(["date", "cls"])[["diffuse", "lastsec", "base"]].mean()
daily["diffuse_r"] = daily.diffuse / daily.base
daily["lastsec_r"] = daily.lastsec / daily.base
daily = daily.reset_index()
daily.to_csv(TAB / "daily_spike.csv", index=False)

# empirical break: single mean-shift (least squares) in diffuse ratio, May-Oct, grid events
d = daily[(daily.cls == "grid") & (daily.date >= "2026-05-01")].sort_values("date")
y = d.diffuse_r.to_numpy(); dates = d.date.to_numpy()
sse = [((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum() for k in range(10, len(y) - 10)]
kb = int(np.argmin(sse)) + 10
brk_diffuse = pd.Timestamp(dates[kb]).date()
y2 = d.lastsec_r.to_numpy()
sse2 = [((y2[:k] - y2[:k].mean()) ** 2).sum() + ((y2[k:] - y2[k:].mean()) ** 2).sum() for k in range(10, len(y2) - 10)]
kb2 = int(np.argmin(sse2)) + 10
brk_last = pd.Timestamp(dates[kb2]).date()
print("Estimated break (diffuse):", brk_diffuse, " (last-second):", brk_last)
(TAB / "breaks.txt").write_text(f"diffuse {brk_diffuse}\nlastsec {brk_last}\n"
                                f"diffuse_pre_mean {y[:kb].mean():.3f} post_mean {y[kb:].mean():.3f}\n"
                                f"lastsec_pre_mean {y2[:kb2].mean():.3f} post_mean {y2[kb2:].mean():.3f}\n")

fig, ax = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
for r, (col, lab) in enumerate([("diffuse_r", "|flow| in $[t-10,t-2)$\n÷ baseline $[t-60,t-30)$"),
                                 ("lastsec_r", "|flow| in second $t-1$\n÷ baseline $[t-60,t-30)$")]):
    for cls, c, nm in [("grid", CAT[0], "5-min grid boundaries"), ("placebo", COLORS["other"], "placebo times")]:
        s = daily[daily.cls == cls].set_index("date")[col]
        ax[r].plot(s.index, s.values, color=c, lw=0.6, alpha=0.35)
        ax[r].plot(s.index, s.rolling(7, center=True).median(), color=c, lw=1.6, label=nm + " (7-day median)")
    ax[r].set_ylabel(lab); ax[r].axhline(1, color="k", lw=0.5)
    for dt, txt in [(LAUNCH_5M, "5m launch"), (TWAP_ANNOUNCE, "TWAP (30s)"), ("2026-08-14", "60s")]:
        ax[r].axvline(pd.Timestamp(dt), color="k", ls=":", lw=0.9)
    for a, b in [PRE, POST]:
        ax[r].axvspan(pd.Timestamp(a), pd.Timestamp(b), color="0.9", zorder=0)
    ax[r].grid(alpha=0.25, lw=0.5)
    ax[r].set_yscale("log")
ax[0].legend(frameon=False, loc="upper right")
ymax = ax[0].get_ylim()[1]
for dt, txt, ha in [(LAUNCH_5M, "5m launch", "center"), (TWAP_ANNOUNCE, "TWAP 30s ", "right"), ("2026-08-14", " TWAP 60s", "left")]:
    ax[0].text(pd.Timestamp(dt), ymax, txt, fontsize=8, ha=ha, va="bottom")
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
for a in ax:
    a.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4])); a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(ScalarFormatter())
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.tight_layout(); savefig(fig, "fig_daily_spike")

# ---------- summary numbers for the report ----------
rows = []
for ty in TYPE_ORDER:
    for rg in ["pre", "post"]:
        g = f[(f.type == ty) & (f.regime == rg)]
        idx = g.index.to_numpy()
        rows.append(dict(type=ty, regime=rg, n=len(g),
                         pre_diffuse=absf[idx, W - 10:W - 2].mean() / absf[idx, :30].mean(),
                         last_sec=absf[idx, W - 1].mean() / absf[idx, :30].mean(),
                         rev30=winsor(g.rev_30.to_numpy()).mean(),
                         corr=np.corrcoef(g.nflow_10.clip(-20, 20), winsor(-g.rev_30_flow * np.sign(g.nflow_10)))[0, 1]))
summ = pd.DataFrame(rows)
summ.to_csv(TAB / "eda_summary.csv", index=False)
print(summ.round(3))
