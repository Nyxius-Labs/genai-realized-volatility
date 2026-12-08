"""Firm-quarter loadings on an AI factor, controlling for the market and the firm's own industry.

For each firm and calendar quarter (2020Q1-2026Q4), regress daily returns on
    SPY, the leave-one-out equal-weighted return of the firm's SIC2 industry, and an AI factor.
AI factors (each run separately):
    aiq : AIQ ETF return, residual on SPY (full-sample OLS)
    botz: BOTZ ETF return, residual on SPY
    f10k: industry- and size-neutral long-short return on pre-ChatGPT 10-K AI exposure (pilot_factor.py)
Writes data/aibeta.csv: ticker, quarter, factor, b_ai, t_ai, partial_r2, n.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/build_aibeta.py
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
    R = R[R.index >= "2020-01-01"]
    spy = mkt.spy.reindex(R.index)
    facs = {}
    for t in ["AIQ", "BOTZ"]:
        a = etf(t).reindex(R.index); ok = a.notna() & spy.notna()
        b = np.polyfit(spy[ok], a[ok], 1); facs[t.lower()] = a - np.polyval(b, spy)
    F = pd.read_csv(ROOT / "output/ai_factors.csv", index_col=0, parse_dates=True)
    facs["f10k"] = F.f10k.reindex(R.index)
    # leave-one-out industry return
    sic = f.loc[cols].sic2
    S = R.T.groupby(sic.values).transform("sum").T
    C = R.notna().astype(float).T.groupby(sic.values).transform("sum").T
    IND = (S - R.fillna(0)) / (C - R.notna()).replace(0, np.nan)
    q = R.index.to_period("Q")
    rows = []
    for per, idx in pd.Series(np.arange(len(R)), index=q).groupby(level=0):
        ii = idx.values
        Y = R.iloc[ii].values; I = IND.iloc[ii].values; m = spy.iloc[ii].values
        for name, fs in facs.items():
            x = fs.iloc[ii].values
            for j in range(Y.shape[1]):
                y = Y[:, j]; ok = ~np.isnan(y) & ~np.isnan(I[:, j]) & ~np.isnan(m) & ~np.isnan(x)
                if ok.sum() < 40:
                    continue
                X = np.column_stack([np.ones(ok.sum()), m[ok], I[ok, j], x[ok]])
                yy = y[ok]
                XtX = X.T @ X
                try:
                    inv = np.linalg.inv(XtX)
                except np.linalg.LinAlgError:
                    continue
                b = inv @ X.T @ yy; e = yy - X @ b
                s2 = e @ e / (len(yy) - 4)
                X0 = X[:, :3]; e0 = yy - X0 @ np.linalg.lstsq(X0, yy, rcond=None)[0]
                pr2 = 1 - (e @ e) / (e0 @ e0)
                rows.append((cols[j], str(per), name, b[3], b[3] / np.sqrt(s2 * inv[3, 3]), pr2, ok.sum()))
    D = pd.DataFrame(rows, columns=["ticker", "quarter", "factor", "b_ai", "t_ai", "partial_r2", "n"])
    D.to_csv(ROOT / "data/aibeta.csv", index=False)
    print(D.groupby(["factor"]).b_ai.describe())


if __name__ == "__main__":
    main()
