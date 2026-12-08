"""The cap-weighted market versus the typical stock.

1. Concentration return C = SPY - RSP (cap-weighted minus equal-weighted S&P 500). By year: its volatility, the
   correlation of SPY with RSP, and how much of C is explained by
     - TOP10: equal-weighted return of the 10 largest sample firms by market value on 30 Nov 2022 (fixed list)
     - AIQ residual (AI ETF return net of SPY).
2. Split SPY beta: regress each firm's monthly returns (daily within month) on RSP and C together. Beta on SPY rises for
   exposed firms; this shows whether the rise is loading on the typical stock (RSP) or on the concentration gap (C).
3. Cost of equity. Practitioner betas: 104 weekly returns ending 30 Nov 2022 and ending 25 Nov 2026, on SPY and on RSP.
   CAPM cost of equity = beta x 5.5% market risk premium (Damodaran-style assumption, stated in the paper as such).
   Change by workforce-exposure quintile; value-weighted dollar change = change x market value on 30 Nov 2022.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/concentration.py
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_workforce as W

ROOT = A.ROOT
OUT = ROOT / "output"
MRP = 0.055
NUM = {}


def etf(t):
    r = json.loads((ROOT / "data/raw/daily" / f"{t}.json").read_text())["chart"]["result"][0]
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").normalize())
    return s.groupby(level=0).last().pct_change(fill_method=None)


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = A.firms()
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    days = R.index
    spy, rsp = mkt.spy.reindex(days), etf("RSP").reindex(days)
    aiq = etf("AIQ").reindex(days)
    top10 = f.mcap_2022_11.sort_values(ascending=False).index[:10].tolist()
    print("TOP10 by value on 30 Nov 2022:", top10)
    T10 = R[top10].mean(1)
    C = spy - rsp
    D = pd.DataFrame({"spy": spy, "rsp": rsp, "C": C, "t10": T10, "aiq": aiq}).dropna()
    b = np.polyfit(D.spy, D.aiq, 1); D["aiqr"] = D.aiq - np.polyval(b, D.spy)
    rows = []
    for y, g in D.groupby(D.index.year):
        X = np.column_stack([np.ones(len(g)), g.t10 - g.rsp])
        e = g.C - X @ np.linalg.lstsq(X, g.C, rcond=None)[0]
        rows.append((y, g.spy.corr(g.rsp), g.C.std() * np.sqrt(252) * 100, g.rsp.std() * np.sqrt(252) * 100,
                     1 - e.var() / g.C.var(), g.C.corr(g.aiqr)))
    Y = pd.DataFrame(rows, columns=["year", "corr_spy_rsp", "vol_C", "vol_rsp", "r2_C_on_top10", "corr_C_aiqr"]).set_index("year")
    print(Y.round(3).to_string()); Y.to_csv(OUT / "concentration_by_year.csv")
    for k in [2019, 2022, 2026]:
        NUM[f"corrSR{k}"] = Y.loc[k, "corr_spy_rsp"]; NUM[f"volC{k}"] = Y.loc[k, "vol_C"]
    NUM["rtwoTop"] = Y.loc[2023:2026, "r2_C_on_top10"].mean()

    # rolling 63-day correlation for the figure
    roll = D.spy.rolling(63).corr(D.rsp)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(roll.index, roll, color="#1f4e79", lw=1); ax[0].axvline(pd.Timestamp("2022-11-30"), color="#c0392b", ls="--", lw=1)
    ax[0].set_title("Correlation of S&P 500 with its equal-weight version\n(63-day rolling)", fontsize=9)
    cum = (1 + D.C).cumprod() - 1
    ax[1].plot(cum.index, 100 * cum, color="#1f4e79", lw=1); ax[1].axvline(pd.Timestamp("2022-11-30"), color="#c0392b", ls="--", lw=1)
    ax[1].set_title("Cumulative return of cap-weighted minus equal-weighted\nS&P 500 (%)", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures/fig_concentration.png", dpi=200)

    # 2. split beta into RSP and C loadings, monthly, workforce exposure DiD
    w = W.workforce(f)
    g = f.join(w[["firmgenaiexp_estz_total"]], how="inner")
    g["wexp"] = (g.firmgenaiexp_estz_total - g.firmgenaiexp_estz_total.mean()) / g.firmgenaiexp_estz_total.std()
    Rg = R[[c for c in R.columns if c in g.index]]
    ym = days.to_period("M")
    out = []
    for per, idx in pd.Series(np.arange(len(days)), index=ym).groupby(level=0):
        ii = idx.values
        x1, x2 = rsp.iloc[ii].values, C.iloc[ii].values
        ok = ~np.isnan(x1) & ~np.isnan(x2)
        if ok.sum() < 15:
            continue
        X = np.column_stack([np.ones(ok.sum()), x1[ok], x2[ok]])
        Yv = Rg.iloc[ii].values[ok]
        for j in range(Yv.shape[1]):
            y = Yv[:, j]; m = ~np.isnan(y)
            if m.sum() < 15:
                continue
            bb = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
            out.append((Rg.columns[j], str(per), bb[1], bb[2]))
    B = pd.DataFrame(out, columns=["ticker", "month", "b_rsp", "b_c"]).join(g[["wexp", "sic2", "sizeq"]], on="ticker")
    B["sic2m"] = B.sic2 + "_" + B.month; B["sizem"] = B.sizeq.astype(str) + "_" + B.month
    d = B[(B.month >= "2020-12")].copy()
    d["p1"] = d.wexp * ((d.month >= "2022-12") & (d.month <= "2024-11")); d["p2"] = d.wexp * (d.month >= "2024-12")
    for y in ["b_rsp", "b_c"]:
        lo, hi = d[y].quantile([0.005, 0.995]); d[y] = d[y].clip(lo, hi)
        r, n, G = A.fe_ols(d, y, ["p1", "p2"], ["ticker", "sic2m", "sizem"], "ticker")
        print(y, r.round(4).to_string().replace("\n", " | "), n)
        NUM[f"{y.replace('_', '')}one"] = r.loc["p1", "b"]; NUM[f"{y.replace('_', '')}onese"] = r.loc["p1", "se"]
        NUM[f"{y.replace('_', '')}two"] = r.loc["p2", "b"]; NUM[f"{y.replace('_', '')}twose"] = r.loc["p2", "se"]
    # mean loading on C by exposure tercile and period (descriptive)
    d["per"] = np.where(d.month < "2022-12", "pre", np.where(d.month <= "2024-11", "2023-24", "2025-26"))
    d["terc"] = pd.qcut(d.wexp, 3, labels=["low", "mid", "high"])
    print(d.groupby(["terc", "per"], observed=True).b_c.mean().unstack().round(3).to_string())

    # 3. practitioner betas and cost of equity
    wk = (1 + R).resample("W-FRI").prod() - 1
    wspy = (1 + spy).resample("W-FRI").prod() - 1
    wrsp = (1 + rsp).resample("W-FRI").prod() - 1

    def betas(end, mk):
        e = pd.Timestamp(end); idx = wk.index[wk.index <= e][-104:]
        x = mk.reindex(idx).values; Ymat = wk.reindex(idx)
        out = {}
        for c in g.index:
            if c not in Ymat:
                continue
            y = Ymat[c].values; m = ~np.isnan(y) & ~np.isnan(x)
            if m.sum() < 80:
                continue
            out[c] = np.polyfit(x[m], y[m], 1)[0]
        return pd.Series(out)

    K = pd.DataFrame({"spy22": betas("2022-11-30", wspy), "spy26": betas("2026-11-27", wspy),
                      "rsp22": betas("2022-11-30", wrsp), "rsp26": betas("2026-11-27", wrsp)}).dropna()
    K = K.join(g[["wexp", "mcap_2022_11", "sic2"]])
    K["q"] = pd.qcut(K.wexp, 5, labels=[1, 2, 3, 4, 5])
    K["d_spy"] = K.spy26 - K.spy22; K["d_rsp"] = K.rsp26 - K.rsp22
    tab = K.groupby("q", observed=True)[["spy22", "spy26", "d_spy", "rsp22", "rsp26", "d_rsp"]].mean()
    tab["coe_change_bp"] = tab.d_spy * MRP * 1e4
    print(tab.round(3).to_string()); tab.to_csv(OUT / "cost_of_equity_by_quintile.csv")
    # within-industry slope of beta change on exposure
    for col in ["d_spy", "d_rsp"]:
        z = K.copy(); z[col] = z[col] - z.groupby("sic2")[col].transform("mean")
        z["e"] = z.wexp - z.groupby("sic2").wexp.transform("mean")
        bb = np.polyfit(z.e, z[col], 1)[0]
        res = z[col] - bb * z.e; se = np.sqrt(res.var() / ((z.e ** 2).sum()))
        print(col, "within-SIC2 slope per sd:", round(bb, 4), "se", round(se, 4))
        NUM[f"slope{col.replace('_', '')}"] = bb; NUM[f"slope{col.replace('_', '')}se"] = se
    gap5 = (tab.loc[5, "d_spy"] - tab.loc[1, "d_spy"])
    NUM["qgapdspy"] = gap5; NUM["qgapbp"] = gap5 * MRP * 1e4
    NUM["qgaprsp"] = tab.loc[5, "d_rsp"] - tab.loc[1, "d_rsp"]
    top = K[K.q == 5]
    NUM["topbn"] = (top.mcap_2022_11 * (top.d_spy - top.d_rsp) * MRP).sum() / 1e9
    print("Q5 vs Q1 gap in beta change on SPY:", round(gap5, 3), "->", round(gap5 * MRP * 1e4, 1), "bp;",
          "on RSP:", round(NUM["qgaprsp"], 3))
    print("Top-quintile firms: annual required return attributed to SPY-vs-RSP beta gap change, $bn:", round(NUM["topbn"], 1))
    import re
    nm = lambda k: re.sub(r"[^A-Za-z]", "", k)
    (OUT / "numbers_conc.tex").write_text("\n".join(f"\\newcommand{{\\{nm(k)}}}{{{v:.3f}}}" for k, v in NUM.items()) + "\n")


if __name__ == "__main__":
    main()
