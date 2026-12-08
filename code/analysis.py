"""Main analysis, following docs/analysis_plan.md.

Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/analysis.py
Needs data/monthly_vol.csv, data/daily_returns.pkl, data/market_daily.csv (build_panel.py) and
data/tenk_counts.csv (fetch_10k.py). Writes output/results.md, output/numbers.tex, output/tab_*.tex, figures/*.png.
"""
import pathlib, json
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
TERMS = ["artificial_intelligence", "machine_learning", "deep_learning", "neural_network", "nlp", "computer_vision",
         "llm", "generative_ai", "chatgpt"]
POST = "2022-12"
LOG = []
NUM = {}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ---------------------------------------------------------------- firms
SAMPLE_V = "_v2"  # rigor audit: repaired sample (code/fix_sample.py, code/fix_sample2.py); "" = original files


def firms():
    t = pd.read_csv(ROOT / f"data/tenk_counts{SAMPLE_V}.csv", dtype={"sic": str})
    t["mcap_2022_11"] = pd.to_numeric(t.mcap_2022_11, errors="coerce").astype(float)
    t["ai"] = t[TERMS].sum(1)
    t["aiint"] = 1e4 * t.ai / t.words.clip(lower=1)
    pre = t[t.which == "pre"].drop_duplicates("ticker").set_index("ticker")
    post = t[t.which == "post"].drop_duplicates("ticker").set_index("ticker")
    if "cik_now" not in pre:
        pre["cik_now"] = np.nan
    f = pre[["cik", "cik_now", "name", "sic", "mcap_2022_11", "words", "ai", "aiint", "filed", "generative_ai", "chatgpt"]].copy()
    f = f[f.words > 5000]
    mc = pd.read_csv(ROOT / f"data/mcap_2022_11{SAMPLE_V}.csv").drop_duplicates("ticker").set_index("ticker").mcap
    f["mcap_2022_11"] = mc.reindex(f.index)
    f = f[f.mcap_2022_11 >= 1e9]
    if SAMPLE_V:  # rigor audit: one row per company (e.g. UHAL and UHAL-B share CIK 4457); keep the larger listing
        f = f.sort_values("mcap_2022_11", ascending=False)
        f = f[~f.cik.duplicated()].sort_index()
    f["sic2"] = f.sic.fillna("").str[:2]
    f["x"] = np.log1p(f.aiint)
    f["exp"] = (f.x - f.x.mean()) / f.x.std()
    f["any"] = (f.ai > 0).astype(float)
    f["top"] = (f.aiint >= f.aiint.quantile(0.8)).astype(float)
    f["sizeq"] = pd.qcut(np.log(f.mcap_2022_11), 5, labels=False)
    f["tech"] = f.sic2.isin(["35", "36", "73"])
    f["fin"] = f.sic2.between("60", "67")
    f["aiint_post"] = post.aiint.reindex(f.index)
    f["genai_post"] = post.generative_ai.reindex(f.index) + post.chatgpt.reindex(f.index) + post.llm.reindex(f.index)
    return f


# ---------------------------------------------------------------- FE regression
def demean(df, cols, fes, tol=1e-8, it=200, w=None):
    X = df[cols].astype(float).copy()
    for _ in range(it):
        old = X.values.copy()
        for g in fes:
            if w is None:
                X = X - X.groupby(df[g].values).transform("mean")
            else:  # weighted group means
                XW = X.mul(w, axis=0)
                X = X - XW.groupby(df[g].values).transform("sum").div(pd.Series(w, index=X.index).groupby(df[g].values).transform("sum"), axis=0)
        if np.nanmax(np.abs(X.values - old)) < tol:
            break
    else:
        print(f"WARNING demean: no convergence after {it} iterations (max change {np.nanmax(np.abs(X.values - old)):.2e})", flush=True)
    return X


def fe_ols(df, y, xs, fes, cluster, weights=None, ret_V=False):
    d = df.dropna(subset=[y] + xs + ([weights] if weights else [])).copy()
    w = d[weights].values.astype(float) if weights else None
    D = demean(d, [y] + xs, fes, w=w)
    Y, X = D[y].values, D[xs].values
    ww = np.ones(len(Y)) if w is None else w
    XtX = X.T @ (X * ww[:, None])
    b = np.linalg.solve(XtX, X.T @ (Y * ww))
    u = Y - X @ b
    inv = np.linalg.inv(XtX)

    def vc(g):
        sc = pd.DataFrame(X * (u * ww)[:, None]).groupby(g).sum().values  # cluster score sums
        S = sc.T @ sc
        G = sc.shape[0]
        return inv @ S @ inv * G / (G - 1), G

    if isinstance(cluster, (list, tuple)):  # two-way (Cameron-Gelbach-Miller): V_a + V_b - V_ab
        a, c = cluster
        Va, Ga = vc(d[a].values); Vb, Gb = vc(d[c].values)
        Vab, _ = vc((d[a].astype(str) + "|" + d[c].astype(str)).values)
        V = Va + Vb - Vab
        G = min(Ga, Gb)
    else:
        V, G = vc(d[cluster].values)
    out = pd.DataFrame({"b": b, "se": np.sqrt(np.clip(np.diag(V), 0, None))}, index=xs)
    return (out, len(d), G, V) if ret_V else (out, len(d), G)


def did(M, y, expvar="exp", start="2020-12", end="2024-11", fes=("ticker", "sic2m", "sizem"), cluster="ticker", extra=(), post=POST):
    d = M[(M.month >= start) & (M.month <= end)].copy()
    d["treat"] = d[expvar] * (d.month >= post)
    xs = ["treat"] + list(extra)
    r, n, G = fe_ols(d, y, xs, list(fes), cluster)
    return r.loc["treat", "b"], r.loc["treat", "se"], n, G


def event(M, y, start="2019-06", end="2026-11"):
    d = M[(M.month >= start) & (M.month <= end)].copy()
    p = pd.PeriodIndex(d.month, freq="M")
    # name a half-year by its first month: Dec(y)-May(y+1) -> "Dec y"; Jun-Nov(y) -> "Jun y"
    lab = np.where(p.month == 12, "Dec" + p.year.astype(str), np.where(p.month <= 5, "Dec" + (p.year - 1).astype(str),
                                                                        "Jun" + p.year.astype(str)))
    d["hy"] = lab
    levels = sorted(set(lab), key=lambda s: (int(s[3:]), 0 if s.startswith("Jun") else 1))
    base = "Jun2022"
    xs = []
    for L in levels:
        if L == base:
            continue
        c = "e_" + L
        d[c] = d.exp * (d.hy == L)
        xs.append(c)
    r, n, G = fe_ols(d, y, xs, ["ticker", "sic2m", "sizem"], "ticker")
    r.loc["e_" + base] = [0.0, 0.0]
    r["lab"] = [i[2:] for i in r.index]
    r["order"] = r.lab.map({L: i for i, L in enumerate(levels)})
    return r.sort_values("order")


# ---------------------------------------------------------------- stress
def daily_slopes(f):
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    mkt = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    R = R[[c for c in R.columns if c in f.index]]
    A = R.abs()
    fx = f.loc[A.columns]
    # within-SIC2 demeaning of exposure and of |r| each day, with log size partialled out
    sic = fx.sic2.values
    ex = fx.exp - fx.exp.groupby(sic).transform("mean")
    ls = np.log(fx.mcap_2022_11); ls = ls - ls.groupby(sic).transform("mean")
    Z = np.column_stack([ex.values, ls.values])
    out = []
    for day, row in A.iterrows():
        v = row.values
        ok = ~np.isnan(v)
        if ok.sum() < 200:
            continue
        s = pd.Series(v[ok]); yd = (s - s.groupby(sic[ok]).transform("mean")).values
        z = Z[ok]
        b = np.linalg.lstsq(z, yd, rcond=None)[0]
        out.append((day, b[0], np.nanmean(v), ok.sum()))
    S = pd.DataFrame(out, columns=["date", "slope", "mean_abs", "n"]).set_index("date")
    S = S.join(mkt[["vix", "spy"]])
    return S


def nw(y, X, lags=10):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
    inv = np.linalg.inv(X.T @ X); S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1); G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None]); S += w * (G + G.T)
    return b, np.sqrt(np.diag(inv @ S @ inv))


# ---------------------------------------------------------------- main
def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = firms()
    M = pd.read_csv(ROOT / "data/monthly_vol.csv")
    M = M[M.ticker.isin(f.index)].copy()
    M = M.join(f[["exp", "any", "top", "sic2", "sizeq", "tech", "fin"]], on="ticker")
    for c in ["rv", "ivol", "svol"]:
        M["l" + c] = np.log(M[c].clip(lower=1e-4))
    M["sic2m"] = M.sic2 + "_" + M.month
    M["sizem"] = M.sizeq.astype(str) + "_" + M.month
    pre = M[(M.month >= "2020-12") & (M.month < POST)].groupby("ticker").lrv.mean()
    M["prevol_q"] = pd.qcut(M.ticker.map(pre), 5, labels=False).fillna(-1).astype(int).astype(str) + "_" + M.month
    f = f[f.index.isin(M.ticker.unique())]
    say(f"# Results (pilot run)\n\nFirms: {len(f)}; firm-months: {len(M)}; SIC2 industries: {f.sic2.nunique()}")
    say(f"AI-term intensity in pre-ChatGPT 10-K: share with any mention {f['any'].mean():.3f}; mean {f.aiint.mean():.2f} "
        f"per 10k words; p50 {f.aiint.median():.2f}; p90 {f.aiint.quantile(.9):.2f}")
    say("Mean intensity by SIC2 (top 10):\n" + f.groupby("sic2").aiint.agg(["mean", "count"]).sort_values("mean").tail(10).to_string())
    NUM.update(nfirms=len(f), nfm=len(M), shareany=100 * f["any"].mean())

    # --- main DiD table
    rows = []
    specs = [("Main", {}), ("Firm-clustered by SIC2", dict(cluster="sic2")),
             ("+ pre-vol quintile x month", dict(fes=("ticker", "sic2m", "sizem", "prevol_q"))),
             ("Extended to Nov 2026", dict(end="2026-11")),
             ("Any-mention exposure", dict(expvar="any")), ("Top-quintile exposure", dict(expvar="top"))]
    for y in ["lrv", "livol", "lsvol", "beta"]:
        for name, kw in specs:
            b, se, n, G = did(M, y, **kw)
            rows.append((y, name, b, se, n, G))
    for name, sub in [("Drop tech (SIC 35,36,73)", ~M.tech), ("Drop financials", ~M.fin)]:
        for y in ["lrv", "livol", "lsvol", "beta"]:
            b, se, n, G = did(M[sub], y)
            rows.append((y, name, b, se, n, G))
    # placebo: fake shock Nov 2020 using Dec 2018..Nov 2022 -> only pre data Jan2019-Nov2022
    for y in ["lrv", "livol", "lsvol", "beta"]:
        b, se, n, G = did(M, y, start="2019-01", end="2022-11", post="2020-12")
        rows.append((y, "Placebo date Dec 2020", b, se, n, G))
    T = pd.DataFrame(rows, columns=["y", "spec", "b", "se", "n", "clusters"])
    T["t"] = T.b / T.se
    say("\n## Exposure x Post (per 1 sd of exposure)\n" + T.to_string(float_format=lambda v: f"{v:.4f}"))
    T.to_csv(OUT / "did.csv", index=False)
    main_ = T[T.spec == "Main"].set_index("y")
    for y in ["lrv", "livol", "lsvol", "beta"]:
        NUM[f"b_{y}"] = main_.loc[y, "b"]; NUM[f"se_{y}"] = main_.loc[y, "se"]; NUM[f"t_{y}"] = main_.loc[y, "t"]
    ext = T[T.spec == "Extended to Nov 2026"].set_index("y")
    for y in ["lrv", "livol", "lsvol", "beta"]:
        NUM[f"bext_{y}"] = ext.loc[y, "b"]; NUM[f"text_{y}"] = ext.loc[y, "t"]

    # --- event studies
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    ES = {}
    for k, (y, ttl) in enumerate([("livol", "Idiosyncratic volatility (log)"), ("beta", "Market beta")]):
        e = event(M, y); ES[y] = e
        xx = np.arange(len(e))
        ax[k].axhline(0, color="#888", lw=0.8)
        ax[k].axvline(list(e.lab).index("Dec2022") - 0.5, color="#c0392b", lw=1, ls="--")
        ax[k].errorbar(xx, e.b, yerr=1.96 * e.se, fmt="o", color="#1f4e79", ms=4, capsize=2)
        ax[k].set_xticks(xx); ax[k].set_xticklabels([s[:3] + " " + s[5:] for s in e.lab], rotation=70, fontsize=7)
        ax[k].set_title(ttl, fontsize=10)
    ax[0].set_ylabel("Coefficient on AI exposure (per 1 sd)")
    fig.tight_layout(); fig.savefig(FIG / "fig_event.png", dpi=200)
    for y, e in ES.items():
        say(f"\n## Event study {y} (half-years; Jun2022 omitted)\n" + e[["lab", "b", "se"]].to_string(float_format=lambda v: f"{v:.4f}"))
        e.to_csv(OUT / f"event_{y}.csv")
    e = event(M, "lrv"); say("\n## Event study lrv\n" + e[["lab", "b", "se"]].to_string(float_format=lambda v: f"{v:.4f}"))
    e.to_csv(OUT / "event_lrv.csv")
    e = event(M, "lsvol"); e.to_csv(OUT / "event_lsvol.csv")
    say("\n## Event study lsvol\n" + e[["lab", "b", "se"]].to_string(float_format=lambda v: f"{v:.4f}"))

    # --- stress
    S = daily_slopes(f)
    S.to_csv(OUT / "daily_slopes.csv")
    S["post"] = (S.index >= "2022-11-30").astype(float)
    S["hv"] = (S.vix >= 30).astype(float)
    S = S.dropna(subset=["slope", "vix"])
    b, se = nw(S.slope.values * 100, np.column_stack([S.hv, S.post, S.hv * S.post]))
    say("\n## Daily slope of |r| (pp) on exposure, within SIC2: const, HighVIX, Post, HighVIX x Post\n"
        + " ".join(f"{x:.4f} ({s:.4f})" for x, s in zip(b, se)))
    say(f"Days: {len(S)}; high-VIX days pre {int((S.hv * (1 - S.post)).sum())}, post {int((S.hv * S.post).sum())}")
    NUM.update(st_const=b[0], st_hv=b[1], st_post=b[2], st_int=b[3], st_int_se=se[3], st_post_se=se[2],
               hv_pre=int((S.hv * (1 - S.post)).sum()), hv_post=int((S.hv * S.post).sum()))
    # continuous: slope on SPY |return|
    b2, se2 = nw(S.slope.values * 100, np.column_stack([S.spy.abs() * 100, S.post, S.spy.abs() * 100 * S.post]))
    say("Slope on |SPY| (pp per pp), Post, |SPY| x Post: " + " ".join(f"{x:.4f} ({s:.4f})" for x, s in zip(b2, se2)))
    NUM.update(spy_int=b2[3], spy_int_se=se2[3], spy_base=b2[1])
    # named days
    named = {"ChatGPT release 30 Nov-9 Dec 2022": ("2022-11-30", "2022-12-09"), "GPT-4 14 Mar 2023": ("2023-03-14", "2023-03-15"),
             "Nvidia guidance 25 May 2023": ("2023-05-25", "2023-05-25"), "Yen carry 5 Aug 2024": ("2024-08-05", "2024-08-05"),
             "DeepSeek 27 Jan 2025": ("2025-01-27", "2025-01-27"), "Tariffs 3-9 Apr 2025": ("2025-04-03", "2025-04-09"),
             "COVID 9-23 Mar 2020": ("2020-03-09", "2020-03-23")}
    say("\n## Named days: mean daily slope (pp of |r| per sd exposure), mean |SPY| (pp), VIX")
    sd = S.slope.std() * 100
    for k, (a, z) in named.items():
        w = S.loc[a:z]
        say(f"{k}: slope {100 * w.slope.mean():.3f}  (daily sd of slope {sd:.3f}); |SPY| {100 * w.spy.abs().mean():.2f}; VIX {w.vix.mean():.1f}")
        NUM["named_" + k.split()[0].lower()] = 100 * w.slope.mean()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    sm = (S.slope * 100).rolling(21, min_periods=10).mean()
    ax.plot(S.index, sm, color="#1f4e79", lw=1)
    ax.axhline(0, color="#888", lw=0.8); ax.axvline(pd.Timestamp("2022-11-30"), color="#c0392b", ls="--", lw=1)
    ax.set_ylabel("|return| gap per 1 sd exposure\n(pp, 21-day mean)"); fig.tight_layout(); fig.savefig(FIG / "fig_daily_gap.png", dpi=200)

    (OUT / "results.md").write_text("\n".join(LOG) + "\n")
    import re
    nm = lambda k: re.sub(r"[^A-Za-z]", "", k)
    tex = "\n".join(f"\\newcommand{{\\{nm(k)}}}{{{v:.3f}}}" if isinstance(v, float) else
                    f"\\newcommand{{\\{nm(k)}}}{{{v}}}" for k, v in NUM.items())
    (OUT / "numbers.tex").write_text(tex + "\n")
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))


if __name__ == "__main__":
    main()
