"""Shared paths, constants and helpers."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for p in (RAW, PROC, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 432
rng = np.random.default_rng(SEED)

# Sample windows (UTC dates, inclusive)
FULL_START, FULL_END = "2026-02-01", "2026-10-31"
PRE = ("2026-05-01", "2026-07-31")
POST = ("2026-08-22", "2026-10-31")
LAUNCH_5M = "2026-02-12"
TWAP_ANNOUNCE = "2026-08-07"

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore"]

TYPE_ORDER = ["5m_only", "15m", "hour", "placebo"]
COLORS = {"pre": "#257de0", "post": "#f47230", "other": "#9c9c9c"}
LS = {"pre": "-", "post": "--"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def regime_of(dates):
    """Map an array of datetime64/Timestamp dates to 'pre'/'post'/None."""
    import pandas as pd
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    out = np.full(len(d), None, dtype=object)
    out[np.asarray((d >= PRE[0]) & (d <= PRE[1]))] = "pre"
    out[np.asarray((d >= POST[0]) & (d <= POST[1]))] = "post"
    return out


def set_style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.dpi": 120, "savefig.bbox": "tight", "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    })


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.close(fig)


def load_events(shift=0):
    import pandas as pd
    suf = "" if shift == 0 else f"_shift{shift:+d}"
    f = pd.read_parquet(PROC / f"events{suf}.parquet")
    z = np.load(PROC / f"profiles{suf}.npz")
    return f, z["flow"], z["ret"]


def winsor(x, lo=0.001, hi=0.999, ref=None):
    ref = x if ref is None else ref
    a, b = np.nanquantile(ref, [lo, hi])
    return np.clip(x, a, b)


def to_tex(df, name, caption=None, label=None, **kw):
    s = df.to_latex(escape=True, **kw)
    (TAB / f"{name}.tex").write_text(s)
    return s
