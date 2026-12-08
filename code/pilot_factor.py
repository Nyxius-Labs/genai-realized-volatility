"""Pilot A: did an 'AI factor' become a larger common source of stock risk after ChatGPT?

AI factor (two versions):
  F10K: each day, slope of firm returns on pre-ChatGPT AI exposure within SIC2 (controls log size), i.e. the return of a
        long-short exposure portfolio that is industry- and size-neutral.
  FETF: AIQ (Global X AI & Technology ETF) return, residual on SPY over the whole sample.
For each, by half-year: factor volatility, correlation with SPY, and the mean increase in R^2 when the factor is added to a
within-month market regression for each stock.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/pilot_factor.py
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A

ROOT = A.ROOT


def etf(t):
    r = json.loads((ROOT / "data/raw/daily" / f"{t}.json").read_text())["chart"]["result"][0]
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").normalize())
    return s.groupby(level=0).last().pct_change(fill_method=None)


def main():
    f = A.firms()
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    cols = [c for c in R.columns if c in f.index]
    R = R[cols]
    fx = f.loc[cols]
    sic = fx.sic2.values
    ex = (fx.exp - fx.exp.groupby(sic).transform("mean")).values
    ls = np.log(fx.mcap_2022_11); ls = (ls - ls.groupby(sic).transform("mean")).values
    Z = np.column_stack([ex, ls])
    fac = {}
    for day, row in R.iterrows():
        v = row.values; ok = ~np.isnan(v)
        if ok.sum() < 200:
            continue
        s = pd.Series(v[ok]); yd = (s - s.groupby(sic[ok]).transform("mean")).values
        fac[day] = np.linalg.lstsq(Z[ok], yd, rcond=None)[0][0]
    F = pd.DataFrame({"f10k": pd.Series(fac)})
    F["spy"] = mkt.spy
    a = etf("AIQ").reindex(F.index)
    ok = a.notna() & F.spy.notna()
    b = np.polyfit(F.spy[ok], a[ok], 1)
    F["fetf"] = a - np.polyval(b, F.spy)
    F = F.dropna()
    F.to_csv(ROOT / "output/ai_factors.csv")
    p = F.index.to_period("M")
    F["half"] = [f"{d.year}{'H1' if d.month <= 6 else 'H2'}" for d in F.index]
    print("Factor stats by half-year (annualized vol in %, corr with SPY)")
    g = F.groupby("half")
    print(pd.DataFrame({"vol_f10k": g.f10k.std() * np.sqrt(252) * 100, "corr_f10k": g.apply(lambda d: d.f10k.corr(d.spy)),
                        "vol_fetf": g.fetf.std() * np.sqrt(252) * 100, "corr_fetf": g.apply(lambda d: d.fetf.corr(d.spy)),
                        "vol_spy": g.spy.std() * np.sqrt(252) * 100}).round(2).to_string())

    # incremental R^2 by month, for all stocks in the sample
    out = []
    for per, idx in pd.Series(np.arange(len(F)), index=p).groupby(level=0):
        d = F.iloc[idx.values]
        Y = R.reindex(d.index).values
        for name in ["f10k", "fetf"]:
            X1 = np.column_stack([np.ones(len(d)), d.spy.values])
            X2 = np.column_stack([X1, d[name].values])
            r2 = []
            for j in range(Y.shape[1]):
                y = Y[:, j]; m = ~np.isnan(y)
                if m.sum() < 15:
                    continue
                yy = y[m]; tss = ((yy - yy.mean()) ** 2).sum()
                if tss == 0:
                    continue
                e1 = yy - X1[m] @ np.linalg.lstsq(X1[m], yy, rcond=None)[0]
                e2 = yy - X2[m] @ np.linalg.lstsq(X2[m], yy, rcond=None)[0]
                r2.append(((e1 ** 2).sum() - (e2 ** 2).sum()) / tss)
            out.append((str(per), name, np.mean(r2), np.median(r2)))
    O = pd.DataFrame(out, columns=["month", "factor", "mean_inc_r2", "med_inc_r2"])
    O.to_csv(ROOT / "output/ai_factor_r2.csv", index=False)
    O["half"] = [m[:4] + ("H1" if int(m[5:]) <= 6 else "H2") for m in O.month]
    print("\nMean incremental R^2 (pp) from adding the AI factor to a market model, by half-year")
    print((O.pivot_table(index="half", columns="factor", values="mean_inc_r2") * 100).round(2).to_string())


if __name__ == "__main__":
    main()
