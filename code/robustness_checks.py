"""Checks added in the revision (2026-12-07). Not in the original analysis plan; reported as such in the paper.

1. Two-way (firm and month) clustered standard errors for the main estimates, main and extended windows.
2. Industry grain: no industry effects, SIC1, SIC2 (paper), SIC3 x month effects.
3. Exposure quintiles (against the bottom fifth) with a joint Wald test.
4. Exposure x linear month trend added (pre-trend-robust version), and alternative event dates.
5. Minimum detectable effects (80% power, 5% two-sided: 2.80 x s.e.).
6. Betas on four market proxies and the direct difference SPY - RSP, FF - RSP, both exposure measures.
7. All four named AI days from the plan, in standard deviations from the mean daily slope.
8. corr(SPY, RSP) by year; year-on-year change in firm volatility (the "typical change" benchmark).

Run: python3 code/robustness_checks.py
Writes output/robustness_checks.csv (one row per estimate) and output/robustness_numbers.json.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_workforce as W
import pilot_beta as PB

ROOT = A.ROOT
OUT = ROOT / "output"
ROWS = []
NUM = {}


def add(block, exposure, y, spec, b, se, n=None, G=None, extra=None):
    ROWS.append(dict(block=block, exposure=exposure, y=y, spec=spec, b=b, se=se, n=n, clusters=G, extra=extra))
    print(f"{block:10s} {exposure:4s} {y:6s} {spec:40s} {b: .4f} ({se:.4f})" + (f" [{extra}]" if extra else ""), flush=True)


def panel():
    f = A.firms()
    w = W.workforce(f)
    f = f.join(w[["firmgenaiexp_estz_total"]])
    f["wexp"] = np.nan
    m = f.firmgenaiexp_estz_total.notna()
    z = f.loc[m, "firmgenaiexp_estz_total"]
    f.loc[m, "wexp"] = (z - z.mean()) / z.std()
    f["wq"] = np.nan
    f.loc[m, "wq"] = pd.qcut(z, 5, labels=False) + 1
    M = pd.read_csv(ROOT / "data/monthly_vol.csv")
    M = M[M.ticker.isin(f.index)].copy()
    M = M.join(f[["exp", "wexp", "wq", "sic", "sic2", "sizeq", "tech", "fin"]], on="ticker")
    for c in ["rv", "ivol", "svol"]:
        M["l" + c] = np.log(M[c].clip(lower=1e-4))
    M["sic1"] = M.sic.fillna("").str[:1]
    M["sic3"] = M.sic.fillna("").str[:3]
    for g in ["sic1", "sic2", "sic3"]:
        M[g + "m"] = M[g] + "_" + M.month
    M["sizem"] = M.sizeq.astype(str) + "_" + M.month
    M["t"] = pd.PeriodIndex(M.month, freq="M").astype("int64")
    M["t"] = (M.t - M.t.mean()) / 12.0  # years
    return f, M


def main_checks(M):
    for ex in ["exp", "wexp"]:
        d0 = M.dropna(subset=[ex])
        lab = "10k" if ex == "exp" else "wf"
        for y in ["lrv", "livol", "lsvol", "beta"]:
            for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
                for cl, cn in [("ticker", "firm"), (("ticker", "month"), "firm+month"), ("sic2", "SIC2")]:
                    b, se, n, G = A.did(d0, y, expvar=ex, end=end, cluster=cl)
                    add("cluster", lab, y, f"{win} {cn}", b, se, n, G)
            # industry grain
            for nm, fes in [("none", ("ticker", "month", "sizem")), ("SIC1", ("ticker", "sic1m", "sizem")),
                            ("SIC2", ("ticker", "sic2m", "sizem")), ("SIC3", ("ticker", "sic3m", "sizem"))]:
                b, se, n, G = A.did(d0, y, expvar=ex, fes=fes)
                add("grain", lab, y, nm, b, se, n, G)
            # pre-trend-robust: add exposure x linear trend (estimated over the whole window)
            d = d0[(d0.month >= "2020-12") & (d0.month <= "2024-11")].copy()
            d["treat"] = d[ex] * (d.month >= "2022-12"); d["trend"] = d[ex] * d.t
            r, n, G = A.fe_ols(d, y, ["treat", "trend"], ["ticker", "sic2m", "sizem"], "ticker")
            add("trend", lab, y, "exposure x linear trend", r.loc["treat", "b"], r.loc["treat", "se"], n, G)
            # alternative event dates
            for post in ["2023-03", "2023-06"]:
                b, se, n, G = A.did(d0, y, expvar=ex, post=post)
                add("date", lab, y, f"Post from {post}", b, se, n, G)


def quintiles(M):
    d = M.dropna(subset=["wq"])
    for y in ["lrv", "livol", "beta"]:
        for win, (s, e, p) in {"main": ("2020-12", "2024-11", "2022-12"), "ext": ("2020-12", "2026-11", "2022-12"),
                               "placebo": ("2019-01", "2022-11", "2020-12")}.items():
            dd = d[(d.month >= s) & (d.month <= e)].copy()
            xs = []
            for q in [2, 3, 4, 5]:
                dd[f"q{q}"] = ((dd.wq == q) & (dd.month >= p)).astype(float); xs.append(f"q{q}")
            r, n, G = A.fe_ols(dd, y, xs, ["ticker", "sic2m", "sizem"], "ticker")
            # joint Wald test needs the covariance: recompute it here
            from scipy import stats
            D = A.demean(dd.dropna(subset=[y] + xs), [y] + xs, ["ticker", "sic2m", "sizem"])
            X, Y = D[xs].values, D[y].values
            inv = np.linalg.inv(X.T @ X); bb = inv @ X.T @ Y; u = Y - X @ bb
            g = dd.dropna(subset=[y] + xs).ticker.values
            S = np.zeros((4, 4))
            for _, idx in pd.Series(np.arange(len(g))).groupby(g):
                sv = X[idx.values].T @ u[idx.values]; S += np.outer(sv, sv)
            Gn = len(np.unique(g)); V = inv @ S @ inv * Gn / (Gn - 1)
            wald = float(bb @ np.linalg.solve(V, bb)); p_ = float(1 - stats.chi2.cdf(wald, 4))
            for q in xs:
                add("quintile", "wf", y, f"{win} {q} vs q1", r.loc[q, "b"], r.loc[q, "se"], n, G, extra=f"joint p={p_:.3f}")
            NUM[f"qjoint_{y}_{win}"] = p_


def betas(f):
    """Monthly betas of all sample firms on SPY, RSP, FF VW market and EW sample; DiD on exposure x period."""
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    R = R[[c for c in R.columns if c in f.index]]
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    ew = R.mean(1)
    proxies = {"spy": mkt.spy.reindex(R.index), "rsp": PB.etf("RSP").reindex(R.index),
               "ff": (mkt.mktrf + mkt.rf).reindex(R.index), "ew": ew}
    B = None
    for name, m in proxies.items():
        b = PB.monthly_betas(R, m).set_index(["ticker", "month"]).b.rename(name)
        B = b.to_frame() if B is None else B.join(b, how="outer")
    B = B.reset_index().join(f[["exp", "wexp", "sic2", "sizeq"]], on="ticker")
    B["sic2m"] = B.sic2 + "_" + B.month; B["sizem"] = B.sizeq.astype(str) + "_" + B.month
    B["spy_rsp"] = B.spy - B.rsp; B["ff_rsp"] = B.ff - B.rsp
    for c in ["spy", "rsp", "ff", "ew", "spy_rsp", "ff_rsp"]:  # same clipping rule as pilot_beta.py, per series
        lo, hi = B[c].quantile([0.005, 0.995]); B[c] = B[c].clip(lo, hi)
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        for c in ["spy", "rsp", "ff", "ew", "spy_rsp", "ff_rsp"]:
            end = "2026-09" if "ff" in c else "2026-11"
            d = B[(B.month >= "2020-12") & (B.month <= end)].dropna(subset=[ex, c]).copy()
            d["p1"] = d[ex] * ((d.month >= "2022-12") & (d.month <= "2024-11"))
            d["p2"] = d[ex] * (d.month >= "2024-12")
            for cl, cn in [("ticker", "firm"), (("ticker", "month"), "firm+month")]:
                r, n, G = A.fe_ols(d, c, ["p1", "p2"], ["ticker", "sic2m", "sizem"], cl)
                add("beta", lab, c, f"2023-24 {cn}", r.loc["p1", "b"], r.loc["p1", "se"], n, G)
                add("beta", lab, c, f"2025-26 {cn}", r.loc["p2", "b"], r.loc["p2", "se"], n, G)
    c = pd.DataFrame({k: v for k, v in proxies.items() if k in ("spy", "rsp")}).dropna()
    for yr, g in c.groupby(c.index.year):
        NUM[f"corr_spy_rsp_{yr}"] = float(g.spy.corr(g.rsp))
    NUM["corr_last_month"] = str(c.index.max().date())


def named_days():
    S = pd.read_csv(OUT / "daily_slopes.csv", index_col=0, parse_dates=True).dropna(subset=["slope", "vix"])
    s = S.slope * 100
    mu, sd = s.mean(), s.std()
    NUM.update(slope_mean=float(mu), slope_sd=float(sd))
    days = {"chatgpt": ("2022-11-30", "2022-12-09"), "gpt4": ("2023-03-14", "2023-03-15"),
            "nvidia": ("2023-05-25", "2023-05-25"), "deepseek": ("2025-01-27", "2025-01-27")}
    for k, (a, z) in days.items():
        v = float(s.loc[a:z].mean())
        NUM[f"named_{k}"] = v; NUM[f"named_{k}_z"] = float((v - mu) / sd)
        NUM[f"named_{k}_rank"] = int((s > v).sum() + 1) if a == z else None
    NUM["ndays"] = int(len(s))


def yoy(M):
    # mean absolute year-on-year change in a firm's mean log total volatility, raw and net of the market-wide year mean
    Y = M.assign(year=M.month.str[:4].astype(int)).groupby(["ticker", "year"]).lrv.mean().unstack()
    Y = Y[[c for c in Y.columns if c <= 2025]]
    D = Y.diff(axis=1).iloc[:, 1:]
    NUM["yoy_abs"] = float(D.abs().stack().mean())
    NUM["yoy_abs_net"] = float((D - D.mean()).abs().stack().mean())
    # cross-firm s.d. of log total volatility (pre-period mean)
    pre = M[(M.month >= "2020-12") & (M.month <= "2022-11")].groupby("ticker").lrv.mean()
    NUM["sd_lrv_cross"] = float(pre.std())


def stress():
    """Stress tests without the COVID months: pre-period from Dec 2020, and dropping 15 Feb - 30 Jun 2020."""
    S = pd.read_csv(OUT / "daily_slopes.csv", index_col=0, parse_dates=True).dropna(subset=["slope", "vix"])
    S["post"] = (S.index >= "2022-11-30").astype(float); S["hv"] = (S.vix >= 30).astype(float)
    S["aspy"] = S.spy.abs() * 100
    for nm, d in [("all", S), ("pre from Dec 2020", S[S.index >= "2020-12-01"]),
                  ("drop Feb-Jun 2020", S[(S.index < "2020-02-15") | (S.index > "2020-06-30")])]:
        b, se = A.nw(d.slope.values * 100, np.column_stack([d.aspy, d.post, d.aspy * d.post]))
        NUM[f"spyint_{nm}"] = [float(b[3]), float(se[3])]
        nhv = int((d.hv * (1 - d.post)).sum())
        if nhv >= 5:
            b2, se2 = A.nw(d.slope.values * 100, np.column_stack([d.hv, d.post, d.hv * d.post]))
            NUM[f"hvint_{nm}"] = [float(b2[3]), float(se2[3]), nhv]
        print(nm, NUM[f"spyint_{nm}"], NUM.get(f"hvint_{nm}"))


def fake_dates(M):
    """Placebo release dates: each month Jan 2020 - Dec 2021, 12 months either side (capped at Nov 2022)."""
    out = []
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        d0 = M.dropna(subset=[ex])
        for p in pd.period_range("2020-01", "2021-12", freq="M"):
            s_, e_ = str(p - 12), min(str(p + 11), "2022-11")
            for y in ["lrv", "beta"]:
                b, se, n, G = A.did(d0, y, expvar=ex, start=s_, end=e_, post=str(p))
                out.append((lab, y, str(p), b, se))
    F = pd.DataFrame(out, columns=["exposure", "y", "fake", "b", "se"])
    F.to_csv(OUT / "fake_dates.csv", index=False)
    for (ex, y), g in F.groupby(["exposure", "y"]):
        NUM[f"fake_{ex}_{y}"] = dict(sd_b=float(g.b.std()), mean_se=float(g.se.mean()),
                                     reject=float((g.b.abs() / g.se > 1.96).mean()), n=int(len(g)))
        print(ex, y, NUM[f"fake_{ex}_{y}"], flush=True)


def round2(f, M):
    """Round-2 checks: cap-weighted DiD, joint pre-trend tests, workforce pre-volatility control,
    and whether the SPY - RSP beta gap is predicted by unchanged pre-release loadings."""
    from scipy import stats
    # 1. weighted DiD (market-cap and sqrt market-cap weights)
    M = M.join(f[["mcap_2022_11"]], on="ticker")
    M["w_cap"] = M.mcap_2022_11 / 1e9; M["w_sqrt"] = np.sqrt(M.w_cap)
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        for wn in ["w_cap", "w_sqrt"]:
            for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
                d = M[(M.month >= "2020-12") & (M.month <= end)].dropna(subset=[ex]).copy()
                d["treat"] = d[ex] * (d.month >= "2022-12")
                r, n, G = A.fe_ols(d, "lrv", ["treat"], ["ticker", "sic2m", "sizem"], "ticker", weights=wn)
                add("weighted", lab, "lrv", f"{win} {wn}", r.loc["treat", "b"], r.loc["treat", "se"], n, G)
    # 1b. size splits and cap weights without the largest firms
    big = M.mcap_2022_11 >= 1e10
    rank = f.mcap_2022_11.rank(ascending=False); M["rank"] = M.ticker.map(rank)
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
            base = M[(M.month >= "2020-12") & (M.month <= end)].dropna(subset=[ex]).copy()
            base["treat"] = base[ex] * (base.month >= "2022-12")
            for nm, sub, wn in [("ge10bn", base[big.loc[base.index]], None), ("lt10bn", base[~big.loc[base.index]], None),
                                ("w_cap no top10", base[base["rank"] > 10], "w_cap"), ("w_cap no top20", base[base["rank"] > 20], "w_cap")]:
                r, n, G = A.fe_ols(sub, "lrv", ["treat"], ["ticker", "sic2m", "sizem"], "ticker", weights=wn)
                add("size", lab, "lrv", f"{win} {nm}", r.loc["treat", "b"], r.loc["treat", "se"], n, G)
    # 2. joint tests on event-study coefficients (pre-release half-years, and post-release)
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        d = M[(M.month >= "2019-06") & (M.month <= "2026-11")].dropna(subset=[ex]).copy()
        per = pd.PeriodIndex(d.month, freq="M")
        hy = np.where(per.month == 12, "Dec" + per.year.astype(str), np.where(per.month <= 5, "Dec" + (per.year - 1).astype(str), "Jun" + per.year.astype(str)))
        d["hy"] = hy
        levels = sorted(set(hy), key=lambda z: (int(z[3:]), 0 if z.startswith("Jun") else 1))
        xs = []
        for L in levels:
            if L == "Jun2022":
                continue
            d["e_" + L] = d[ex] * (d.hy == L); xs.append("e_" + L)
        order = {L: i for i, L in enumerate(levels)}
        for cl, cn in [("ticker", ""), (("ticker", "month"), "_tw")]:
          r, n, G, V = A.fe_ols(d, "lrv", xs, ["ticker", "sic2m", "sizem"], cl, ret_V=True)
          for nm, sel in [("pre", [x for x in xs if order[x[2:]] < order["Jun2022"]]), ("post", [x for x in xs if order[x[2:]] > order["Jun2022"]])]:
            idx = [xs.index(x) for x in sel]; bb = r.loc[sel, "b"].values; VV = V[np.ix_(idx, idx)]
            wald = float(bb @ np.linalg.solve(VV, bb)); NUM[f"evjoint_{lab}_{nm}{cn}"] = [wald, len(sel), float(1 - stats.chi2.cdf(wald, len(sel)))]
            print("event joint", lab, nm, cn, NUM[f"evjoint_{lab}_{nm}{cn}"], flush=True)
    # 3. workforce with pre-period volatility quintile x month
    pre = M[(M.month >= "2020-12") & (M.month < "2022-12")].groupby("ticker").lrv.mean()
    M["prevol_q"] = pd.qcut(M.ticker.map(pre), 5, labels=False).fillna(-1).astype(int).astype(str) + "_" + M.month
    d0 = M.dropna(subset=["wexp"])
    for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
        b, se, n, G = A.did(d0, "lrv", expvar="wexp", end=end, fes=("ticker", "sic2m", "sizem", "prevol_q"))
        add("prevol", "wf", "lrv", win, b, se, n, G)
    # 4. SPY - RSP gap under unchanged loadings
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl"); R = R[[c for c in R.columns if c in f.index]]
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    spy = mkt.spy.reindex(R.index); rsp = PB.etf("RSP").reindex(R.index); S = spy - rsp
    ok = spy.notna() & rsp.notna(); R, spy, rsp, S = R[ok], spy[ok], rsp[ok], S[ok]
    # pre-release loadings on RSP and the spread, Dec 2020 - Nov 2022 (firm-by-firm OLS with available days)
    pr = (R.index >= "2020-12-01") & (R.index < "2022-12-01")
    Xp = np.column_stack([np.ones(pr.sum()), rsp[pr].values, S[pr].values])
    load = {}
    for c in R.columns:
        y = R[c].values[pr]; m = ~np.isnan(y)
        if m.sum() >= 250:
            load[c] = np.linalg.lstsq(Xp[m], y[m], rcond=None)[0][1:]
    L = pd.DataFrame(load, index=["bR", "bS"]).T
    rows = []
    for per, g in pd.DataFrame({"spy": spy, "rsp": rsp, "S": S}).groupby(R.index.to_period("M")):
        if len(g) < 15:
            continue
        C = g.cov()
        bsyn_spy = (L.bR * C.loc["rsp", "spy"] + L.bS * C.loc["S", "spy"]) / C.loc["spy", "spy"]
        bsyn_rsp = (L.bR * C.loc["rsp", "rsp"] + L.bS * C.loc["S", "rsp"]) / C.loc["rsp", "rsp"]
        rows.append(pd.DataFrame({"ticker": L.index, "month": str(per), "syn_spy": bsyn_spy.values, "syn_diff": (bsyn_spy - bsyn_rsp).values}))
    Y = pd.concat(rows)
    # firms' own monthly loading on the spread, controlling for RSP
    own = []
    ym = R.index.to_period("M")
    for per, idx in pd.Series(np.arange(len(R)), index=ym).groupby(level=0):
        Yd = R.iloc[idx.values].values; X = np.column_stack([np.ones(len(idx)), rsp.iloc[idx.values].values, S.iloc[idx.values].values])
        if len(idx) < 15:
            continue
        good = ~np.isnan(Yd).any(0)
        bb = np.linalg.lstsq(X, np.nan_to_num(Yd), rcond=None)[0]
        own.append(pd.DataFrame({"ticker": R.columns[good], "month": str(per), "own_bS": bb[2][good]}))
    Y = Y.merge(pd.concat(own), on=["ticker", "month"], how="outer")
    Y = Y.join(f[["exp", "wexp", "sic2", "sizeq"]], on="ticker")
    Y["sic2m"] = Y.sic2 + "_" + Y.month; Y["sizem"] = Y.sizeq.astype(str) + "_" + Y.month
    for c in ["syn_spy", "syn_diff", "own_bS"]:
        lo, hi = Y[c].quantile([0.005, 0.995]); Y[c] = Y[c].clip(lo, hi)
    for ex, lab in [("exp", "10k"), ("wexp", "wf")]:
        NUM[f"corr_exp_preS_{lab}"] = float(L.join(f[[ex, "sic2"]]).dropna().assign(
            e=lambda z: z[ex] - z.groupby("sic2")[ex].transform("mean"), s=lambda z: z.bS - z.groupby("sic2").bS.transform("mean"))[["e", "s"]].corr().iloc[0, 1])
        for c in ["syn_spy", "syn_diff", "own_bS"]:
            d = Y[(Y.month >= "2020-12") & (Y.month <= "2026-11")].dropna(subset=[ex, c]).copy()
            d["p1"] = d[ex] * ((d.month >= "2022-12") & (d.month <= "2024-11")); d["p2"] = d[ex] * (d.month >= "2024-12")
            r, n, G = A.fe_ols(d, c, ["p1", "p2"], ["ticker", "sic2m", "sizem"], "ticker")
            add("fixedload", lab, c, "2023-24", r.loc["p1", "b"], r.loc["p1", "se"], n, G)
            add("fixedload", lab, c, "2025-26", r.loc["p2", "b"], r.loc["p2", "se"], n, G)


def main():
    f, M = panel()
    main_checks(M)
    quintiles(M)
    fake_dates(M)
    round2(f, M)
    yoy(M)
    named_days()
    stress()
    betas(f)
    T = pd.DataFrame(ROWS)
    T["mde80"] = 2.80 * T.se
    T.to_csv(OUT / "robustness_checks.csv", index=False)
    (OUT / "robustness_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(json.dumps(NUM, indent=1, default=float))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "round2":  # append round-2 rows to robustness_checks.csv
        NUM.update(json.loads((OUT / "robustness_numbers.json").read_text()))
        f_, M_ = panel(); round2(f_, M_)
        T0 = pd.read_csv(OUT / "robustness_checks.csv"); T0 = T0[~T0.block.isin(["weighted", "prevol", "fixedload", "size"])]
        T = pd.DataFrame(ROWS); T["mde80"] = 2.80 * T.se
        pd.concat([T0, T], ignore_index=True).to_csv(OUT / "robustness_checks.csv", index=False)
        (OUT / "robustness_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    elif len(sys.argv) > 1 and sys.argv[1] == "fake":
        NUM.update(json.loads((OUT / "robustness_numbers.json").read_text())); fake_dates(panel()[1])
        (OUT / "robustness_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    elif len(sys.argv) > 1 and sys.argv[1] == "stress":  # rerun only the stress block and merge into the json
        NUM.update(json.loads((OUT / "robustness_numbers.json").read_text())); stress()
        (OUT / "robustness_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    else:
        main()
