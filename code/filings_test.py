"""Did ChatGPT speed up how prices absorb 10-K and 10-Q filings? Follows docs/plan_filings.md.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/filings_test.py
"""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
A.SAMPLE_V = ""  # filing-text tests stay on the original sample (10-Q/8-K texts were downloaded only for it)

ROOT = A.ROOT
OUT = ROOT / "output"


def events():
    f = A.firms()
    F = pd.read_csv(ROOT / "data/filings.csv", dtype={"items": str})
    F = F.drop_duplicates("accession")
    cik2t = f.reset_index().drop_duplicates("cik").set_index("cik").ticker
    F = F[F.cik.isin(cik2t.index)].copy()
    F["ticker"] = F.cik.map(cik2t)
    F["fd"] = pd.to_datetime(F.filing_date)
    earn = F[(F.form == "8-K") & F["items"].fillna("").str.contains("2.02")][["ticker", "fd"]]
    E = F[F.form.isin(["10-K", "10-Q"]) & (F.fd >= "2019-01-01") & (F.fd <= "2026-09-30")].copy()
    # drop filings with an earnings 8-K from -3 to +1 days
    m = E[["ticker", "fd", "accession"]].merge(earn, on="ticker", suffixes=("", "_e"))
    dd = (m.fd_e - m.fd).dt.days
    # dd = earnings 8-K date minus filing date; the plan drops filings with an earnings 8-K from 3 days before to 1 day
    # after (dd in [-3, 1]). The original code used [-1, 3] (sign reversed); fixed in the rigor audit, 2026-12-07.
    bad = set(m.loc[(dd >= -3) & (dd <= 1), "accession"])
    E["with_earn"] = E.accession.isin(bad)
    hh = E.accepted.str[11:16]
    E["late"] = hh >= "16:00"
    E["lsize"] = np.log(E["size"].astype(float))
    pre = E[E.fd < "2022-12-01"].groupby(["ticker", "form"]).lsize.mean().rename("lsize_pre")
    E = E.join(pre, on=["ticker", "form"])
    earn["late"] = False
    return E, earn, f


def cars(E, R, spy, lo=0, hi=1, lo2=2, hi2=20):
    days = R.index
    pos = {d: i for i, d in enumerate(days)}
    col = {c: j for j, c in enumerate(R.columns)}
    Rv, mv = R.values, spy.reindex(days).values
    out = []
    for r in E.itertuples():
        if r.ticker not in col:
            out.append((np.nan,) * 5); continue
        i0 = days.searchsorted(r.fd + pd.Timedelta(days=1) if r.late else r.fd)
        if i0 - 250 < 0 or i0 + hi2 >= len(days):
            out.append((np.nan,) * 5); continue
        y = Rv[:, col[r.ticker]]
        est = slice(i0 - 250, i0 - 30)
        ye, xe = y[est], mv[est]; ok = ~np.isnan(ye) & ~np.isnan(xe)
        if ok.sum() < 120:
            out.append((np.nan,) * 5); continue
        b = np.polyfit(xe[ok], ye[ok], 1)
        sd = np.std(ye[ok] - np.polyval(b, xe[ok]))
        ar = y[i0 + lo: i0 + hi2 + 1] - np.polyval(b, mv[i0 + lo: i0 + hi2 + 1])
        a1 = ar[: hi - lo + 1]; a2 = ar[lo2 - lo:]
        out.append((np.nansum(a1) * 100, np.nansum(a2) * 100, np.nanstd(a1) / sd if len(a1) > 1 else np.nan,
                    np.nanstd(a2) / sd, sd * 100))
    return pd.DataFrame(out, index=E.index, columns=["car01", "car220", "avol01", "avol220", "sd_est"])


def main():
    E, earn, f = events()
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    E = E.join(cars(E, R, mkt.spy)).dropna(subset=["car01", "car220"])
    E["post"] = (E.fd >= "2022-12-01").astype(float)
    E["acar01"] = E.car01.abs(); E["acar220"] = E.car220.abs()
    # scale by estimation-window sd so firms with different volatility are comparable
    E["sacar01"] = E.acar01 / E.sd_est; E["sacar220"] = E.acar220 / E.sd_est
    E["share01"] = E.car01 ** 2 / (E.car01 ** 2 + E.car220 ** 2 / 9.5)  # per-day-variance share of days 0-1
    E["month"] = E.fd.dt.to_period("M").astype(str)
    E["fm"] = E.form + "_" + E.month
    z = E.lsize_pre
    E["cx"] = (z - z.mean()) / z.std()
    E["cxpost"] = E.cx * E.post
    E["lsz"] = (E.lsize - E.lsize.mean()) / E.lsize.std()
    S = E[~E.with_earn].copy()
    print("events:", len(E), " without earnings 8-K nearby:", len(S), " 10-K:", int((S.form == "10-K").sum()),
          " 10-Q:", int((S.form == "10-Q").sum()))
    print("\nMeans by period (no-earnings filings):")
    print(S.groupby(["form", "post"])[["acar01", "acar220", "sacar01", "sacar220", "avol01", "avol220", "share01"]].mean().round(3).to_string())
    print("\nContinuation slope CAR[2,20] on CAR[0,1] (winsorized 1%):")
    for (fm, p), g in S.groupby(["form", "post"]):
        x = g.car01.clip(*g.car01.quantile([.01, .99])); y = g.car220.clip(*g.car220.quantile([.01, .99]))
        b = np.polyfit(x, y, 1)[0]; e = y - np.polyval(np.polyfit(x, y, 1), x)
        se = np.sqrt(e.var() / ((x - x.mean()) ** 2).sum())
        print(f"  {fm} post={int(p)}: {b:.3f} ({se:.3f}) n={len(g)}")
    res = []
    print("\nComplexity x Post (firm FE + form-month FE; SE by firm):")
    for y in ["sacar01", "sacar220", "avol01", "avol220", "share01"]:
        d = S.copy(); d[y] = d[y].clip(upper=d[y].quantile(0.99))
        r, n, G = A.fe_ols(d, y, ["cxpost", "lsz"], ["ticker", "fm"], "ticker")
        print(f"  {y}: cx x post {r.loc['cxpost', 'b']:.4f} ({r.loc['cxpost', 'se']:.4f})  n={n}")
        res.append(("main", y, r.loc["cxpost", "b"], r.loc["cxpost", "se"], n))
    # continuation x complexity x post
    d = S.copy()
    d["x"] = d.car01.clip(*d.car01.quantile([.01, .99])); d["y"] = d.car220.clip(*d.car220.quantile([.01, .99]))
    d["x_post"] = d.x * d.post; d["x_cx"] = d.x * d.cx; d["x_cx_post"] = d.x * d.cxpost
    r, n, G = A.fe_ols(d, "y", ["x", "x_post", "x_cx", "x_cx_post"], ["ticker", "fm"], "ticker")
    print("\nContinuation regression y=CAR[2,20]:", " ".join(f"{k}={v.b:.3f}({v.se:.3f})" for k, v in r.iterrows()))
    # placebo date
    P = S[S.fd < "2022-12-01"].copy(); P["post"] = (P.fd >= "2020-12-01").astype(float); P["cxpost"] = P.cx * P.post
    for y in ["sacar01", "sacar220"]:
        d = P.copy(); d[y] = d[y].clip(upper=d[y].quantile(0.99))
        r, n, G = A.fe_ols(d, y, ["cxpost", "lsz"], ["ticker", "fm"], "ticker")
        print(f"  placebo Dec2020 {y}: {r.loc['cxpost', 'b']:.4f} ({r.loc['cxpost', 'se']:.4f})")
        res.append(("placebo Dec2020", y, r.loc["cxpost", "b"], r.loc["cxpost", "se"], n))
    pd.DataFrame(res, columns=["spec", "y", "b", "se", "n"]).to_csv(OUT / "filings_test.csv", index=False)
    E.to_csv(OUT / "filing_events.csv", index=False)


if __name__ == "__main__":
    main()
