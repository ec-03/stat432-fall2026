"""Download Binance spot BTCUSDT 1-second klines (data.binance.vision) and
convert to per-month parquet of per-second arrays.

Usage: python src/download_binance.py [START END]
"""
import sys, io, zipfile, hashlib, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from tqdm import tqdm
from common import RAW, PROC, KCOLS, FULL_START, FULL_END

BASE = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-{d}.zip"


def fetch(d):
    out = RAW / f"BTCUSDT-1s-{d}.zip"
    if out.exists() and out.stat().st_size > 0:
        return d, "cached"
    url = BASE.format(d=d)
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return d, "missing"
            r.raise_for_status()
            c = requests.get(url + ".CHECKSUM", timeout=30)
            if c.ok:
                want = c.text.split()[0]
                if hashlib.sha256(r.content).hexdigest() != want:
                    raise IOError("checksum mismatch")
            out.write_bytes(r.content)
            return d, "ok"
        except Exception as e:  # retry with backoff
            time.sleep(2 ** attempt)
    return d, "failed"


def load_day(d):
    """Return a DataFrame indexed by second (86,400 rows), gaps filled."""
    with zipfile.ZipFile(RAW / f"BTCUSDT-1s-{d}.zip") as z:
        name = z.namelist()[0]
        df = pd.read_csv(z.open(name), header=None, names=KCOLS)
    if not np.issubdtype(df["open_time"].dtype, np.number):  # stray header row
        df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()].astype({"open_time": "int64"})
    ot = df["open_time"].astype("int64").to_numpy()
    # detect timestamp unit from magnitude: ms ~1.7e12, us ~1.7e15
    unit = "us" if ot[0] > 1e14 else "ms"
    sec = ot // (1_000_000 if unit == "us" else 1000)
    day0 = int(pd.Timestamp(d, tz="UTC").timestamp())
    full = np.arange(day0, day0 + 86400)
    df = df.assign(sec=sec).drop_duplicates("sec").set_index("sec")
    n_raw = len(df)
    df = df.reindex(full)
    missing = df["close"].isna()
    # fill gaps: price carried forward, volumes zero
    df["close"] = df["close"].ffill().bfill()
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    for c in ["volume", "quote_volume", "count", "taker_buy_base", "taker_buy_quote"]:
        df[c] = df[c].fillna(0.0)
    out = pd.DataFrame({
        "sec": full.astype("int64"),
        "close": df["close"].astype("float64").to_numpy(),
        "volume": df["volume"].astype("float64").to_numpy(),
        "quote_volume": df["quote_volume"].astype("float64").to_numpy(),
        "count": df["count"].astype("float64").to_numpy(),
        "taker_buy_base": df["taker_buy_base"].astype("float64").to_numpy(),
        "taker_buy_quote": df["taker_buy_quote"].astype("float64").to_numpy(),
    })
    out["flow"] = 2 * out["taker_buy_base"] - out["volume"]
    out["flow_q"] = 2 * out["taker_buy_quote"] - out["quote_volume"]
    out["filled"] = missing.to_numpy()
    assert len(out) == 86400
    return out, unit, n_raw


def main(start=FULL_START, end=FULL_END):
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end)]
    with ThreadPoolExecutor(8) as ex:
        res = list(tqdm(ex.map(fetch, days), total=len(days), desc="download"))
    bad = [r for r in res if r[1] in ("missing", "failed")]
    if bad:
        print("WARNING: missing/failed days:", bad)
    good = [d for d, s in res if s in ("ok", "cached")]
    log = []
    by_month = {}
    for d in good:
        by_month.setdefault(d[:7], []).append(d)
    for m, ds in by_month.items():
        outp = PROC / f"sec_{m}.parquet"
        if outp.exists():
            continue
        parts = []
        for d in tqdm(ds, desc=m, leave=False):
            df, unit, n_raw = load_day(d)
            log.append((d, unit, n_raw, int(df["filled"].sum())))
            parts.append(df)
        pd.concat(parts).to_parquet(outp, index=False)
    if log:
        lg = pd.DataFrame(log, columns=["date", "ts_unit", "rows_raw", "seconds_filled"])
        p = PROC / "download_log.csv"
        if p.exists():
            lg = pd.concat([pd.read_csv(p), lg]).drop_duplicates("date")
        lg.sort_values("date").to_csv(p, index=False)
        print(lg.groupby("ts_unit").size(), "\nfilled seconds total:", lg.seconds_filled.sum(),
              "max/day:", lg.seconds_filled.max())


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) >= 3 else main()
