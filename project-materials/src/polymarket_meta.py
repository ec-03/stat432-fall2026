"""Optional: confirm the 5m/15m window schedule and settlement wording from Polymarket's Gamma API."""
import re, time, json
import pandas as pd, requests
from common import TAB, PROC

API = "https://gamma-api.polymarket.com/events?slug={}"
rows = []
dates = pd.date_range("2026-02-08", "2026-10-31", freq="7D") + pd.Timedelta(hours=14, minutes=35)
for d in dates:
    for kind, step in [("5m", 300), ("15m", 900)]:
        ts = int(d.timestamp()) // step * step
        slug = f"btc-updown-{kind}-{ts}"
        try:
            r = requests.get(API.format(slug), timeout=20).json()
        except Exception as e:
            r = []
        if not r:
            rows.append(dict(kind=kind, start=pd.to_datetime(ts, unit="s"), found=False)); continue
        ev = r[0]; m = (ev.get("markets") or [{}])[0]
        desc = ev.get("description", "") or ""
        twap = bool(re.search(r"TWAP|time-weighted|average", desc, re.I))
        end = pd.to_datetime(m.get("endDate") or ev.get("endDate"))
        rows.append(dict(kind=kind, start=pd.to_datetime(ts, unit="s"), found=True, title=ev.get("title"),
                         end=end, twap_wording=twap, outcome_prices=m.get("outcomePrices"),
                         window_s=(end.tz_localize(None) - pd.to_datetime(ts, unit="s")).total_seconds() if end is not None else None,
                         desc_snip=re.sub(r"\s+", " ", desc)[:400]))
        time.sleep(0.2)
df = pd.DataFrame(rows)
df.to_csv(TAB / "polymarket_meta.csv", index=False)
print(df[["kind", "start", "found", "window_s", "twap_wording", "outcome_prices"]].to_string())
