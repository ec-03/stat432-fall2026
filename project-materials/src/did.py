"""Difference-in-differences sanity check with day-clustered standard errors.

Main spec (5m_only + placebo events, pre and post regimes):
  fwd_30 = b0 + b1 x + b2 x*is5m + b3 x*pre + b4 x*is5m*pre + (is5m, pre, is5m*pre) + e
with x = imb_10 (signed taker imbalance over [t-10, t)). b4 < 0 means pre-settlement
flow is followed by reversal at 5-minute settlements only in the snapshot regime.
"""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from common import *


def fit(d, y, x, treated="5m_only"):
    d = d[d.type.isin([treated, "placebo"]) & d.regime.isin(["pre", "post"])].copy()
    d["is5m"] = (d.type == treated).astype(int); d["pre"] = (d.regime == "pre").astype(int)
    d["y"] = winsor(d[y].to_numpy()); d["x"] = d[x].clip(*d[x].quantile([0.001, 0.999]))
    m = smf.ols("y ~ x*is5m*pre", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.date)[0]})
    return m, len(d)


specs = [  # (label, shift, y, x, treated)
    ("Main", 0, "fwd_30", "imb_10", "5m_only"),
    ("60s horizon", 0, "fwd_60", "imb_10", "5m_only"),
    ("$x$ = norm. flow", 0, "fwd_30", "nflow_10", "5m_only"),
    ("Snapshot $-1$s", -1, "fwd_30", "imb_10", "5m_only"),
    ("Snapshot $+1$s", 1, "fwd_30", "imb_10", "5m_only"),
    ("Treated = 15m", 0, "fwd_30", "imb_10", "15m"),
    ("Treated = hour", 0, "fwd_30", "imb_10", "hour"),
]
cache = {}
cols, out = {}, []
for lab, sh, y, x, tr in specs:
    if sh not in cache:
        cache[sh] = load_events(sh)[0]
    m, n = fit(cache[sh], y, x, tr)
    terms = {"$x$": "x", "$x\\times$treated": "x:is5m", "$x\\times$pre": "x:pre", "$x\\times$treated$\\times$pre": "x:is5m:pre"}
    col = {}
    for k, v in terms.items():
        b, se, p = m.params[v], m.bse[v], m.pvalues[v]
        stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
        col[k] = f"{b:.2f}{stars}"; col[k + " se"] = f"({se:.2f})"
        out.append(dict(spec=lab, term=v, coef=b, se=se, p=p, n=n))
    col["$N$"] = f"{n:,}"
    cols[lab] = col
    print(f"{lab:22s} x:is5m:pre = {m.params['x:is5m:pre']:+.3f} (se {m.bse['x:is5m:pre']:.3f}, p={m.pvalues['x:is5m:pre']:.4f});  x:is5m = {m.params['x:is5m']:+.3f} (p={m.pvalues['x:is5m']:.3f}); x = {m.params['x']:+.3f}")
pd.DataFrame(out).to_csv(TAB / "did.csv", index=False)
tab = pd.DataFrame(cols)
tab.index = [("" if i.endswith(" se") else i) for i in tab.index]
(TAB / "did.tex").write_text(tab.to_latex(escape=False, column_format="l" + "c" * len(cols)))
