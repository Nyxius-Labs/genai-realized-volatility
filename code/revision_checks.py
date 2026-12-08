"""Post-hoc checks added on 2026-12-08 in answer to the BIG.AI referee report (see docs/amendment_2026-12-08_referee.md).
None of these is in the original analysis plan; all were run after every result in the paper had been seen.

1. Volatility split against the equal-weighted index: monthly systematic and idiosyncratic volatility of each firm
   against (a) the equal-weighted mean return of the sample firms and (b) the equal-weighted S&P 500 ETF (RSP), next to
   the existing split against SPY. Same DiD design as the paper (workforce exposure, firm + SIC2 x month + size x month).
2. Joint tests on the workforce event-study coefficients (log total volatility) with firm-clustered errors, plus
   wild-cluster restricted bootstrap (Rademacher, null imposed) clustered by firm and by month; a base-free test that the
   pre-release coefficients are equal to each other; wild-bootstrap p-values and percentile-t intervals for the headline
   DiD estimates (firm clusters and SIC2 clusters).
3. The Gandhi et al. (2026) design for realized volatility: firm + calendar-month effects only, January 2021 to
   December 2024, Post = year >= 2023, no controls; outcome log volatility and volatility in levels.
4. Relative-magnitudes sensitivity in the spirit of Rambachan and Roth (2023) for the average of the first four
   post-release half-year coefficients (Dec 2022 - Nov 2024). Simplified: identified-set bounds plus 1.96 s.e.,
   treating the largest pre-release change as known (no ARP conditional inference).
5. Measurement error: 2SLS of the workforce-exposure DiD with the 10-K measure as instrument (within SIC2 and without
   industry effects), and the within-SIC2 correlation of the two measures.
6. Workforce-unmatched firms: do they trend differently before the release? (all 1,678 firms, unmatched x post).

Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/revision_checks.py
Writes output/revision_checks.csv and output/revision_numbers.json.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_beta as PB
import rigor_checks as RC

ROOT = A.ROOT
OUT = ROOT / "output"
ROWS, NUM = [], {}
RNG = np.random.default_rng(20261208)
B = 1999


def add(block, y, spec, b, se, n=None, G=None, extra=None):
    ROWS.append(dict(block=block, y=y, spec=spec, b=b, se=se, n=n, clusters=G, extra=extra))
    print(f"{block:10s} {y:10s} {spec:42s} {b: .4f} ({se:.4f})" + (f" [{extra}]" if extra else ""), flush=True)


# ------------------------------------------------------------------ 1. decomposition against EW indexes
def split_against(R, m):
    ym = R.index.to_period("M")
    rows = []
    for per, idx in pd.Series(np.arange(len(R)), index=ym).groupby(level=0):
        Y = R.iloc[idx.values].values; x = m.iloc[idx.values].values
        ok = ~np.isnan(x); Y, x = Y[ok], x[ok]
        n = (~np.isnan(Y)).sum(0)
        xm = x - x.mean()
        Yz = np.where(np.isnan(Y), 0, Y - np.nanmean(Y, 0))
        beta = (xm @ Yz) / (xm @ xm)
        res = Yz - np.outer(xm, beta); res[np.isnan(Y)] = np.nan
        rows.append(pd.DataFrame({"ticker": R.columns, "month": str(per), "n": n,
                                  "ivol": np.sqrt(252 * np.nanvar(res, 0, ddof=1)),
                                  "svol": np.sqrt(252 * beta ** 2 * np.var(x, ddof=1))}))
    S = pd.concat(rows)
    return S[S.n >= 15].drop(columns="n")


def decomposition(f, M):
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    R = R[[c for c in R.columns if c in f.index]]
    proxies = {"ew": R.mean(1), "rsp": PB.etf("RSP").reindex(R.index)}
    for k, m in proxies.items():
        S = split_against(R, m).rename(columns={"ivol": f"ivol_{k}", "svol": f"svol_{k}"})
        M = M.merge(S, on=["ticker", "month"], how="left")
        for c in [f"ivol_{k}", f"svol_{k}"]:
            M["l" + c] = np.log(M[c].clip(lower=1e-4))
    d0 = M.dropna(subset=["wexp"])
    for y in ["lrv", "livol", "lsvol", "livol_ew", "lsvol_ew", "livol_rsp", "lsvol_rsp"]:
        for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
            b, se, n, G = A.did(d0, y, expvar="wexp", end=end)
            add("split", y, f"{win} SIC2", b, se, n, G)
        b, se, n, G = A.did(d0, y, expvar="wexp", fes=("ticker", "month", "sizem"))
        add("split", y, "main none", b, se, n, G)
    # share of total variance that is systematic, pre-release, by index
    pre = d0[(d0.month >= "2020-12") & (d0.month < "2022-12")]
    for k, (s, t) in {"spy": ("svol", "rv"), "ew": ("svol_ew", "rv"), "rsp": ("svol_rsp", "rv")}.items():
        NUM[f"sysshare_{k}"] = float((pre[s] ** 2).mean() / (pre[t] ** 2).mean())
    return M


# ------------------------------------------------------------------ helpers for bootstrap
def demeaned(d, y, xs, fes):
    d = d.dropna(subset=[y] + xs).copy()
    D = A.demean(d, [y] + xs, list(fes))
    return d, D[y].values, D[xs].values


def cluster_V(X, u, g, inv):
    sc = np.zeros((g.max() + 1, X.shape[1]))
    np.add.at(sc, g, X * u[:, None])
    G = sc.shape[0]
    return inv @ (sc.T @ sc) @ inv * G / (G - 1)


def wald(b, V, idx):
    bb = b[idx]; VV = V[np.ix_(idx, idx)]
    return float(bb @ np.linalg.solve(VV, bb))


def wild_joint(Y, X, g, idx, reps=B):
    """Wild-cluster restricted bootstrap (WCR, Rademacher) for H0: b[idx] = 0, cluster-robust Wald statistic."""
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ Y; u = Y - X @ b
    W0 = wald(b, cluster_V(X, u, g, inv), idx)
    keep = [j for j in range(X.shape[1]) if j not in idx]
    Xr = X[:, keep]
    br = np.linalg.lstsq(Xr, Y, rcond=None)[0]; fit = Xr @ br; ur = Y - fit
    G = g.max() + 1
    Ws = np.empty(reps)
    for r in range(reps):
        w = RNG.choice([-1.0, 1.0], size=G)[g]
        Ys = fit + ur * w
        bs = inv @ X.T @ Ys; us = Ys - X @ bs
        Ws[r] = wald(bs, cluster_V(X, us, g, inv), idx)
    return W0, float((1 + (Ws >= W0).sum()) / (reps + 1))


def wild_t(Y, X, g, j, reps=B):
    """Wild-cluster bootstrap for one coefficient: restricted p-value (WCR) and unrestricted percentile-t 95% CI (WCU)."""
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ Y; u = Y - X @ b
    se = np.sqrt(cluster_V(X, u, g, inv)[j, j]); t0 = b[j] / se
    keep = [k for k in range(X.shape[1]) if k != j]
    if keep:
        Xr = X[:, keep]; br = np.linalg.lstsq(Xr, Y, rcond=None)[0]; fit_r = Xr @ br
    else:
        fit_r = np.zeros_like(Y)
    ur = Y - fit_r; fit_u = X @ b
    G = g.max() + 1
    tr, tu = np.empty(reps), np.empty(reps)
    for r in range(reps):
        w = RNG.choice([-1.0, 1.0], size=G)[g]
        for fit, res, out, centre in [(fit_r, ur, tr, 0.0), (fit_u, u, tu, b[j])]:
            Ys = fit + res * w
            bs = inv @ X.T @ Ys; us = Ys - X @ bs
            out[r] = (bs[j] - centre) / np.sqrt(cluster_V(X, us, g, inv)[j, j])
    p = float((1 + (np.abs(tr) >= abs(t0)).sum()) / (reps + 1))
    q = np.quantile(np.abs(tu), 0.95)
    return b[j], se, p, (b[j] - q * se, b[j] + q * se)


def codes(s):
    return pd.factorize(s)[0]


# ------------------------------------------------------------------ 2. joint tests and wild bootstrap
def joint_tests(M):
    d = M[(M.month >= "2019-06") & (M.month <= "2026-11")].dropna(subset=["wexp"]).copy()
    per = pd.PeriodIndex(d.month, freq="M")
    hy = np.where(per.month == 12, "Dec" + per.year.astype(str),
                  np.where(per.month <= 5, "Dec" + (per.year - 1).astype(str), "Jun" + per.year.astype(str)))
    d["hy"] = hy
    levels = sorted(set(hy), key=lambda z: (int(z[3:]), 0 if z.startswith("Jun") else 1))
    xs = []
    for L in levels:
        if L != "Jun2022":
            d["e_" + L] = d.wexp * (d.hy == L); xs.append("e_" + L)
    order = {L: i for i, L in enumerate(levels)}
    pre = [i for i, x in enumerate(xs) if order[x[2:]] < order["Jun2022"]]
    post = [i for i, x in enumerate(xs) if order[x[2:]] > order["Jun2022"]]
    dd, Y, X = demeaned(d, "lrv", xs, ("ticker", "sic2m", "sizem"))
    inv = np.linalg.inv(X.T @ X); b = inv @ X.T @ Y; u = Y - X @ b
    gf, gm = codes(dd.ticker), codes(dd.month)
    Vf = cluster_V(X, u, gf, inv)
    for nm, idx in [("pre", pre), ("post", post)]:
        W = wald(b, Vf, idx); p = float(1 - stats.chi2.cdf(W, len(idx)))
        Wf, pf = wild_joint(Y, X, gf, idx)
        Wm, pm = wild_joint(Y, X, gm, idx)
        NUM[f"joint_{nm}"] = dict(chi2_firm=W, df=len(idx), p_firm=p, p_wild_firm=pf, p_wild_month=pm,
                                  chi2_month=Wm, G_firm=int(gf.max() + 1), G_month=int(gm.max() + 1))
        print("joint", nm, NUM[f"joint_{nm}"], flush=True)
    # base-free pre test: are the pre-release coefficients equal to each other? (contrasts with the first one)
    Cm = np.zeros((len(pre) - 1, len(xs)))
    for k in range(1, len(pre)):
        Cm[k - 1, pre[0]] = -1; Cm[k - 1, pre[k]] = 1
    cb = Cm @ b; W = float(cb @ np.linalg.solve(Cm @ Vf @ Cm.T, cb))
    NUM["joint_pre_equal"] = dict(chi2_firm=W, df=len(pre) - 1, p_firm=float(1 - stats.chi2.cdf(W, len(pre) - 1)))
    NUM["pre_mean"] = float(b[pre].mean()); NUM["post4_mean"] = float(b[post[:4]].mean())
    print("pre equal", NUM["joint_pre_equal"], flush=True)
    # 4. relative-magnitudes sensitivity for the average of the first four post coefficients
    pre_path = list(b[pre]) + [0.0]  # chronological, ending at the base (0)
    M0 = float(np.max(np.abs(np.diff(pre_path))))
    w = np.zeros(len(xs)); w[post[:4]] = 0.25
    th = float(w @ b); se = float(np.sqrt(w @ Vf @ w))
    tbar = np.mean([1, 2, 3, 4])
    rr = {}
    for Mbar in [0.0, 0.1, 0.25, 0.5, 1.0]:
        half = Mbar * M0 * tbar
        rr[str(Mbar)] = [th - half - 1.96 * se, th + half + 1.96 * se]
    # Mbar at which the robust interval's upper end reaches 2.6% and 7%
    for tgt in [0.026, 0.07]:
        rr[f"Mbar_upper_{tgt}"] = float((tgt - th - 1.96 * se) / (M0 * tbar))
    NUM["rr"] = dict(theta=th, se=se, M0=M0, tbar=tbar, bounds=rr)
    print("RR", NUM["rr"], flush=True)


def wild_did(M):
    d0 = M.dropna(subset=["wexp"])
    for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
        d = d0[(d0.month >= "2020-12") & (d0.month <= end)].copy()
        d["treat"] = d.wexp * (d.month >= "2022-12")
        dd, Y, X = demeaned(d, "lrv", ["treat"], ("ticker", "sic2m", "sizem"))
        for cl in ["ticker", "sic2"]:
            g = codes(dd[cl])
            b, se, p, ci = wild_t(Y, X, g, 0)
            NUM[f"wild_{win}_{cl}"] = dict(b=float(b), se=float(se), p=p, lo=float(ci[0]), hi=float(ci[1]), G=int(g.max() + 1))
            print("wild did", win, cl, NUM[f"wild_{win}_{cl}"], flush=True)


# ------------------------------------------------------------------ 3. Gandhi et al. design
def gandhi(M):
    d0 = M.dropna(subset=["wexp"])
    d = d0[(d0.month >= "2021-01") & (d0.month <= "2024-12")].copy()
    NUM["gandhi_mean_rv"] = float(d.rv.mean())
    for y in ["lrv", "rv", "livol", "lsvol"]:
        b, se, n, G = A.did(d, y, expvar="wexp", start="2021-01", end="2024-12", fes=("ticker", "month"), post="2023-01")
        add("gandhi", y, "firm+month, 2021-24, post>=2023", b, se, n, G)
        b, se, n, G = A.did(d, y, expvar="wexp", start="2021-01", end="2024-12", fes=("ticker", "sic2m", "sizem"), post="2023-01")
        add("gandhi", y, "SIC2xmonth+size, 2021-24, post>=2023", b, se, n, G)


# ------------------------------------------------------------------ 5. IV with the 10-K measure
def iv(M, f):
    g = f.dropna(subset=["wexp"])
    for nm, grp in [("all", None), ("SIC2", "sic2")]:
        a, c = g.wexp, g.exp
        if grp:
            a = a - a.groupby(g[grp]).transform("mean"); c = c - c.groupby(g[grp]).transform("mean")
        NUM[f"corr_measures_{nm}"] = float(a.corr(c))
    d0 = M.dropna(subset=["wexp", "exp"])
    for win, end in [("main", "2024-11"), ("ext", "2026-11")]:
        for spec, fes in [("SIC2", ("ticker", "sic2m", "sizem")), ("none", ("ticker", "month", "sizem"))]:
            d = d0[(d0.month >= "2020-12") & (d0.month <= end)].copy()
            post = (d.month >= "2022-12")
            d["x"] = d.wexp * post; d["z"] = d.exp * post
            dd = d.dropna(subset=["lrv"])
            D = A.demean(dd, ["lrv", "x", "z"], list(fes))
            y, x, z = D.lrv.values, D.x.values, D.z.values
            gi = codes(dd.ticker); G = gi.max() + 1
            # first stage
            pi = (z @ x) / (z @ z); v = x - pi * z
            s = np.bincount(gi, z * v); se_pi = np.sqrt((s @ s) / (z @ z) ** 2 * G / (G - 1))
            # reduced form and 2SLS
            bi = (z @ y) / (z @ x); u = y - bi * x
            s2 = np.bincount(gi, z * u); se_b = np.sqrt((s2 @ s2) / (z @ x) ** 2 * G / (G - 1))
            add("iv", "lrv", f"{win} {spec} 2SLS (z = 10-K)", bi, se_b, len(y), G,
                extra=f"first stage {pi:.3f} ({se_pi:.3f}), F={(pi / se_pi) ** 2:.1f}")
            NUM[f"iv_{win}_{spec}"] = dict(b=float(bi), se=float(se_b), pi=float(pi), pi_se=float(se_pi), F=float((pi / se_pi) ** 2))


# ------------------------------------------------------------------ 6. unmatched firms
def unmatched(M):
    M = M.copy(); M["unm"] = M.wexp.isna().astype(float)
    for nm, kw in [("main", {}), ("ext", dict(end="2026-11")), ("placebo Dec 2020", dict(start="2019-01", end="2022-11", post="2020-12"))]:
        b, se, n, G = A.did(M, "lrv", expvar="unm", **kw)
        add("unmatched", "lrv", nm, b, se, n, G)


def main():
    f, M = RC.panel()
    M = decomposition(f, M)
    joint_tests(M)
    wild_did(M)
    gandhi(M)
    iv(M, f)
    unmatched(M)
    T = pd.DataFrame(ROWS); T["p"] = 2 * (1 - stats.norm.cdf((T.b / T.se).abs()))
    T.to_csv(OUT / "revision_checks.csv", index=False)
    (OUT / "revision_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))


if __name__ == "__main__":
    main()
