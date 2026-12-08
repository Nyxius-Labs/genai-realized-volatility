"""Turn the Yahoo daily files into a daily return panel and a monthly volatility panel.

Inputs : data/raw/daily/*.json (fetch_prices.py), data/raw/F-F_Research_Data_Factors_daily.csv
Outputs: data/daily_returns.pkl  (date x ticker matrix of simple returns, total-return adjusted)
         data/market_daily.csv   (SPY return, VIX close, FF3 factors)
         data/monthly_vol.csv    (firm-month: total, systematic and idiosyncratic volatility, beta, n days)
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/build_panel.py
"""
import json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"


def series(t, field="adjclose"):
    try:
        r = json.loads((RAW / "daily" / f"{t}.json").read_text())["chart"]["result"][0]
        ts = pd.to_datetime(r["timestamp"], unit="s").normalize()
        v = r["indicators"]["adjclose"][0]["adjclose"] if field == "adjclose" else r["indicators"]["quote"][0][field]
        return pd.Series(v, index=ts, dtype="float64").groupby(level=0).last()
    except Exception:
        return None


def main():
    tick = [p.stem for p in (RAW / "daily").glob("*.json") if not p.stem.startswith("^")]
    px = {}
    for t in tick:
        s = series(t)
        if s is not None and s.notna().sum() > 250:
            px[t] = s
    P = pd.DataFrame(px).sort_index()
    P = P[P.index >= "2019-01-02"]
    R = P.pct_change(fill_method=None)
    # drop absurd prints (split errors in free data): |r| > 75% in a day, set to missing
    R = R.mask(R.abs() > 0.75)
    R.to_pickle(ROOT / "data/daily_returns.pkl")

    mkt = pd.DataFrame({"spy": R.pop("SPY") if "SPY" in R else series("SPY").pct_change(),
                        "vix": series("^VIX", "close")})
    ff = pd.read_csv(RAW / "F-F_Research_Data_Factors_daily.csv", skiprows=4, names=["d", "mktrf", "smb", "hml", "rf"])
    ff = ff[ff.d.astype(str).str.fullmatch(r"\d{8}")]
    ff.index = pd.to_datetime(ff.d.astype(str))
    mkt = mkt.join(ff[["mktrf", "smb", "hml", "rf"]].astype(float) / 100)
    mkt.to_csv(ROOT / "data/market_daily.csv")

    # monthly decomposition: within each month regress daily r_i on SPY (CAPM), as in Campbell et al. (2001)
    m = mkt.spy.reindex(R.index)
    ym = R.index.to_period("M")
    rows = []
    etfs = {"QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"}
    cols = [c for c in R.columns if c not in etfs]
    for per, idx in pd.Series(np.arange(len(R)), index=ym).groupby(level=0):
        Y = R.iloc[idx.values][cols].values
        x = m.iloc[idx.values].values
        ok_x = ~np.isnan(x)
        Y, x = Y[ok_x], x[ok_x]
        n = (~np.isnan(Y)).sum(0)
        xm = x - x.mean()
        Yd = Y - np.nanmean(Y, 0)
        Yz = np.where(np.isnan(Yd), 0, Yd)
        beta = (xm @ Yz) / (xm @ xm)
        res = Yz - np.outer(xm, beta)
        res[np.isnan(Y)] = np.nan
        tot = np.nanvar(Y, 0, ddof=1)
        idio = np.nanvar(res, 0, ddof=1)
        sysv = beta ** 2 * np.var(x, ddof=1)
        rows.append(pd.DataFrame({"ticker": cols, "month": str(per), "n": n, "rv": np.sqrt(252 * tot),
                                  "ivol": np.sqrt(252 * idio), "svol": np.sqrt(252 * sysv), "beta": beta,
                                  "ret": np.nansum(np.log1p(Y), 0)}))
    M = pd.concat(rows)
    M = M[M.n >= 15]
    M.to_csv(ROOT / "data/monthly_vol.csv", index=False)
    print(P.shape, M.shape, M.month.min(), M.month.max())


if __name__ == "__main__":
    main()
