"""Construct settlement-boundary events and features from 1s klines.

Alignment: kline with open_time = s covers [s, s+1). The settlement snapshot
at boundary t is taken as P_t := close of second t-1 (i.e. the last trade
price before t). `shift` moves this by +/-1s for robustness.

Outputs data/processed/events.parquet (features + responses, one row per
event) and data/processed/profiles.npz (120-dim flow and return profiles).
"""
import sys
import numpy as np, pandas as pd
from common import PROC, FULL_START, FULL_END, regime_of

W = 60          # profile half-width (s)
NORM = 1800     # trailing normalization window (s)


def load_seconds():
    files = sorted(PROC.glob("sec_2026-*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["sec", "close", "volume", "count", "flow", "flow_q"])
                    for f in files], ignore_index=True)
    df = df.sort_values("sec").reset_index(drop=True)
    assert (np.diff(df.sec.to_numpy()) == 1).all(), "seconds not contiguous"
    return df


def build(shift=0, save=True):
    df = load_seconds()
    sec0 = int(df.sec.iloc[0])
    close = df.close.to_numpy()
    logp = np.log(close)
    vol = df.volume.to_numpy()
    cnt = df["count"].to_numpy()
    flow = df.flow.to_numpy()
    absflow = np.abs(flow)
    r1 = np.diff(logp, prepend=logp[0])          # 1s log return of second i
    cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    C_abs, C_vol, C_flow, C_cnt, C_r2 = cs(absflow), cs(vol), cs(flow), cs(cnt), cs(r1 ** 2)

    def wsum(C, a, b):  # sum over seconds [a, b) (index space)
        return C[b] - C[a]

    # candidate boundaries on the 5-min grid and placebo at +150s
    n = len(df)
    first = ((sec0 + NORM + W) // 300 + 1) * 300
    t5 = np.arange(first, sec0 + n - W - 1, 300)
    tp = t5 + 150
    tp = tp[tp < sec0 + n - W - 1]
    T = np.concatenate([t5, tp])
    minute = (T % 3600) // 60
    is_grid = (T % 300) == 0
    etype = np.where(~is_grid, "placebo",
             np.where(minute == 0, "hour", np.where(minute % 15 == 0, "15m", "5m_only")))
    i = (T - sec0).astype(np.int64)            # index of second t

    # normalisation: trailing 30-min mean |flow| per second, strictly before t
    norm = wsum(C_abs, i - NORM, i) / NORM
    norm = np.where(norm > 0, norm, np.nan)
    volnorm = wsum(C_vol, i - NORM, i) / NORM

    # profiles: seconds [t-60, t+60)
    offs = np.arange(-W, W)
    idx = i[:, None] + offs[None, :]
    flow_prof = (flow[idx] / norm[:, None]).astype(np.float32)
    # price index for P_x := close of second x-1 (+shift)
    pidx = lambda x: x - 1 + shift
    P_t = logp[pidx(i)]
    ret_prof = ((logp[pidx(idx + 1)] - P_t[:, None]) * 1e4).astype(np.float32)  # cum. return to end of each second, bps

    bp = lambda a, b: (logp[pidx(b)] - logp[pidx(a)]) * 1e4
    feats = pd.DataFrame({
        "t": T, "type": etype,
        "date": pd.to_datetime(T, unit="s").normalize(),
    })
    for k in (5, 10, 30):
        v = wsum(C_vol, i - k, i)
        feats[f"imb_{k}"] = np.where(v > 0, wsum(C_flow, i - k, i) / np.where(v > 0, v, 1), 0.0)
        feats[f"nflow_{k}"] = wsum(C_flow, i - k, i) / norm / k
    feats["vol_spike_10"] = (wsum(C_vol, i - 10, i) / 10) / np.where(volnorm > 0, volnorm, np.nan)
    feats["ret_10"] = bp(i - 10, i)
    feats["ret_60"] = bp(i - 60, i)
    feats["rv_300"] = np.sqrt(wsum(C_r2, i - 300 + shift, i + shift)) * 1e4
    feats["count_10"] = np.log1p(wsum(C_cnt, i - 10, i))
    hod = (T % 86400) / 3600.0
    feats["hod_sin"] = np.sin(2 * np.pi * hod / 24)
    feats["hod_cos"] = np.cos(2 * np.pi * hod / 24)
    feats["dow"] = pd.to_datetime(T, unit="s").day_of_week
    feats["norm_absflow"] = norm
    # responses (from t onward)
    # direction of the pre-settlement move: sign of r_{t-10,t}; when that return is
    # exactly zero (~18% of events at 1s/0.01 tick resolution) fall back to the sign
    # of signed flow over [t-10,t), so the response is not mechanically zero.
    s10 = np.sign(feats["ret_10"].to_numpy())
    s10 = np.where(s10 == 0, np.sign(feats["nflow_10"].to_numpy()), s10)
    feats["pre_dir"] = s10
    for h in (30, 60):
        feats[f"fwd_{h}"] = bp(i, i + h)
        feats[f"rev_{h}"] = -s10 * bp(i, i + h)
    # alternative sign convention: sign of pre-settlement signed flow
    feats["rev_30_flow"] = -np.sign(feats["nflow_10"].to_numpy()) * bp(i, i + 30)
    feats["regime"] = regime_of(feats["date"])
    feats["absflow_pre5"] = np.abs(flow_prof[:, W - 5:W]).mean(1)
    feats["absflow_base"] = np.abs(flow_prof[:, :30]).mean(1)
    ok = np.isfinite(feats[["nflow_10", "vol_spike_10"]]).all(axis=1).to_numpy()
    feats, flow_prof, ret_prof = feats[ok].reset_index(drop=True), flow_prof[ok], ret_prof[ok]
    if save:
        suf = "" if shift == 0 else f"_shift{shift:+d}"
        feats.to_parquet(PROC / f"events{suf}.parquet", index=False)
        np.savez_compressed(PROC / f"profiles{suf}.npz", flow=flow_prof, ret=ret_prof, t=feats.t.to_numpy())
    return feats, flow_prof, ret_prof


if __name__ == "__main__":
    for s in ([0, -1, 1] if len(sys.argv) < 2 else [int(x) for x in sys.argv[1:]]):
        f, fp, rp = build(shift=s)
        print(f"shift={s}: {len(f)} events")
        print(pd.crosstab(f.type, f.regime.fillna("other")))
