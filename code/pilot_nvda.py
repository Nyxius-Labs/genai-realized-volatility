"""Pilot: do Nvidia earnings days move the whole market more since ChatGPT?

Reaction day = next trading day after the Item 2.02 8-K (Nvidia reports after the close). The 8 Aug 2022 preliminary
announcement is dropped. Compares |SPY| and the slope of the market (and of non-tech stocks) on Nvidia's own move,
before and after 1 Dec 2022, with FOMC days as a benchmark.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/pilot_nvda.py
"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
days = mkt.dropna(subset=["spy"]).index
CUT = pd.Timestamp("2022-12-01")


def nextday(d):
    return days[days.searchsorted(pd.Timestamp(d) + pd.Timedelta(days=1))]


nv = pd.read_csv(ROOT / "data/events_nvda.csv")
nv = nv[nv.filing_date != "2022-08-08"]
ev = pd.DataFrame({"d": [nextday(x) for x in nv.filing_date]})
ev["nvda"] = R["NVDA"].reindex(ev.d).values
ev["spy"] = mkt.spy.reindex(ev.d).values
ev["post"] = ev.d >= CUT
t = pd.read_csv(ROOT / "data/tenk_counts.csv", dtype={"sic": str})
sic = t.drop_duplicates("ticker").set_index("ticker").sic.str[:2]
nontech = [c for c in R.columns if c in sic.index and sic[c] not in ("35", "36", "73")]
ev["nontech"] = R[nontech].mean(1).reindex(ev.d).values
base = mkt.spy.abs().reindex(days)
fo = pd.read_csv(ROOT / "data/events_fomc.csv")
fd = [d for d in pd.to_datetime(fo.date) if d in days and d >= pd.Timestamp("2020-11-01")]
win = days >= pd.Timestamp("2020-11-01")
print("mean |SPY| (pp), all days pre/post:", round(base[win & (days < CUT)].mean() * 100, 3), round(base[days >= CUT].mean() * 100, 3))
print("mean |SPY| (pp), FOMC days pre/post:", round(base.reindex([d for d in fd if d < CUT]).mean() * 100, 3),
      round(base.reindex([d for d in fd if d >= CUT]).mean() * 100, 3))
print((ev.set_index("d")[["nvda", "spy", "nontech"]] * 100).round(2).to_string())
for p in [False, True]:
    e = ev[ev.post == p]
    print(f"post={p} n={len(e)} mean|SPY|={e.spy.abs().mean() * 100:.2f} mean|NVDA|={e.nvda.abs().mean() * 100:.2f} "
          f"slope SPY~NVDA={np.polyfit(e.nvda, e.spy, 1)[0]:.3f} slope nontech~NVDA={np.polyfit(e.nvda, e.nontech, 1)[0]:.3f} "
          f"corr={e[['nvda', 'spy']].corr().iloc[0, 1]:.2f}")
