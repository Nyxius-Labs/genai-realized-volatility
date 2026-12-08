"""Checks on the rising beta of workforce-exposed firms.

Monthly within-month betas of each stock on four market proxies:
  spy : S&P 500 (value-weighted, increasingly concentrated in a few AI-linked megacaps)
  rsp : S&P 500 equal-weight ETF
  ew  : equal-weighted mean return of the 1,627 sample stocks
  ff  : Fama-French value-weighted market excess return (ends Sep 2026)
DiD of beta on workforce exposure x {Dec 2022-Nov 2024, Dec 2024-Nov 2026}, window Dec 2020-Nov 2026, firm + SIC2-month +
size-month FE, SE by firm. Also by sector splits.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/pilot_beta.py
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_workforce as W

ROOT = A.ROOT


def etf(t):
    r = json.loads((ROOT / "data/raw/daily" / f"{t}.json").read_text())["chart"]["result"][0]
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").normalize())
    return s.groupby(level=0).last().pct_change(fill_method=None)


def monthly_betas(R, m):
    ym = R.index.to_period("M")
    out = []
    for per, idx in pd.Series(np.arange(len(R)), index=ym).groupby(level=0):
        Y = R.iloc[idx.values].values; x = m.iloc[idx.values].values
        ok = ~np.isnan(x); Y, x = Y[ok], x[ok]
        if len(x) < 15:
            continue
        xm = x - x.mean()
        n = (~np.isnan(Y)).sum(0)
        Yd = np.where(np.isnan(Y), 0, Y - np.nanmean(Y, 0))
        b = (xm @ Yd) / (xm @ xm)
        out.append(pd.DataFrame({"ticker": R.columns, "month": str(per), "b": b, "n": n}))
    B = pd.concat(out)
    return B[B.n >= 15]


def main():
    f = A.firms()
    w = W.workforce(f)
    f = f.join(w[["firmgenaiexp_estz_total", "firmgenaiexp_estz_core"]], how="inner")
    f["wexp"] = (f.firmgenaiexp_estz_total - f.firmgenaiexp_estz_total.mean()) / f.firmgenaiexp_estz_total.std()
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    R = R[[c for c in R.columns if c in f.index]]
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    Rall = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    allf = A.firms()
    ew = Rall[[c for c in Rall.columns if c in allf.index]].mean(1)
    proxies = {"spy": mkt.spy.reindex(R.index), "rsp": etf("RSP").reindex(R.index), "ew": ew.reindex(R.index),
               "ff": (mkt.mktrf + mkt.rf).reindex(R.index)}
    res = []
    for name, m in proxies.items():
        B = monthly_betas(R, m)
        B = B.join(f[["wexp", "sic2", "sizeq", "tech", "fin"]], on="ticker")
        B["sic2m"] = B.sic2 + "_" + B.month
        B["sizem"] = B.sizeq.astype(str) + "_" + B.month
        lo, hi = B.b.quantile([0.005, 0.995]); B["b"] = B.b.clip(lo, hi)
        end = "2026-09" if name == "ff" else "2026-11"
        for lab, sub in [("all", B), ("drop tech", B[~B.tech]), ("drop financials", B[~B.fin])]:
            d = sub[(sub.month >= "2020-12") & (sub.month <= end)].copy()
            d["p1"] = d.wexp * ((d.month >= "2022-12") & (d.month <= "2024-11"))
            d["p2"] = d.wexp * (d.month >= "2024-12")
            r, n, G = A.fe_ols(d, "b", ["p1", "p2"], ["ticker", "sic2m", "sizem"], "ticker")
            res.append((name, lab, r.loc["p1", "b"], r.loc["p1", "se"], r.loc["p2", "b"], r.loc["p2", "se"], n, G))
        if name in ("spy", "rsp", "ew"):
            B["exp"] = B.wexp; B["beta"] = B.b
            e = A.event(B.dropna(subset=["exp"]), "beta")
            print(name, "event:", " ".join(f"{l}:{b:.3f}({s:.3f})" for l, b, s in zip(e.lab, e.b, e.se)))
            e.to_csv(ROOT / f"output/event_beta_{name}.csv")
    T = pd.DataFrame(res, columns=["proxy", "sample", "b_2023_24", "se1", "b_2025_26", "se2", "n", "firms"])
    print(T.to_string(float_format=lambda v: f"{v:.4f}"))
    T.to_csv(ROOT / "output/beta_checks.csv", index=False)
    # how concentrated is SPY's comovement: correlation of SPY with RSP by year
    c = pd.DataFrame(proxies).dropna()
    print("corr(SPY,RSP) and beta(SPY on RSP) by year:")
    for y, g in c.groupby(c.index.year):
        print(y, round(g.spy.corr(g.rsp), 3), round(np.polyfit(g.rsp, g.spy, 1)[0], 3))


if __name__ == "__main__":
    main()
