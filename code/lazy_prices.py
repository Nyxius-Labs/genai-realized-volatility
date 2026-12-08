"""Lazy prices before vs after ChatGPT. Follows docs/plan_lazy_prices.md.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/lazy_prices.py [10-K|both]
"""
import gzip, json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
A.SAMPLE_V = ""  # filing-text tests stay on the original sample (10-Q/8-K texts were downloaded only for it)

ROOT = A.ROOT
WC = ROOT / "data/raw/wordcounts2"
OUT = ROOT / "output"


def load(acc):
    p = WC / f"{acc}.json.gz"
    if not p.exists():
        return None
    return json.loads(gzip.decompress(p.read_bytes()))


IDF = {}


def build_idf(accs, n=3000):
    import random
    random.seed(0); docs = 0; df = {}
    for acc in random.sample(list(accs), min(n, len(accs))):
        d = load(acc)
        if not d:
            continue
        docs += 1
        for k in d:
            df[k] = df.get(k, 0) + 1
    IDF.update({k: np.log(docs / v) for k, v in df.items() if v < 0.95 * docs})  # drops words in almost every filing


def cosine(a, b, w=None):
    if not a or not b:
        return np.nan
    if w is not None:
        a = {k: v * w[k] for k, v in a.items() if k in w}; b = {k: v * w[k] for k, v in b.items() if k in w}
        if not a or not b:
            return np.nan
    num = sum(v * b.get(k, 0) for k, v in a.items())
    return num / (np.sqrt(sum(v * v for v in a.values())) * np.sqrt(sum(v * v for v in b.values())))


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A | B else np.nan


def similarities(forms):
    f = A.firms()
    cik2t = f.reset_index().drop_duplicates("cik").set_index("cik").ticker
    F = pd.read_csv(ROOT / "data/filings.csv").drop_duplicates("accession")
    F = F[F.form.isin(forms) & F.cik.isin(cik2t.index)].copy()
    F["fd"] = pd.to_datetime(F.filing_date)
    F = F.sort_values(["cik", "form", "fd"])
    build_idf(F.accession)
    rows = []
    for (cik, fm), g in F.groupby(["cik", "form"]):
        g = g.reset_index(drop=True)
        cache = {}
        for i in range(len(g)):
            d = g.fd[i]
            prev = g[(g.fd <= d - pd.Timedelta(days=330)) & (g.fd >= d - pd.Timedelta(days=400))]
            if prev.empty:
                continue
            j = prev.index[-1]
            for k in (i, j):
                if k not in cache:
                    cache[k] = load(g.accession[k])
            a, b = cache[i], cache[j]
            if not a or not b:
                continue
            rows.append((cik2t[cik], fm, d, cosine(a, b), cosine(a, b, IDF), jaccard(a, b),
                         np.log(sum(a.values()) + 1), np.log(sum(b.values()) + 1)))
    S = pd.DataFrame(rows, columns=["ticker", "form", "fd", "sim_tf", "sim", "sim_jac", "lwords", "lwords_prev"])
    S.to_csv(OUT / "similarity.csv", index=False)
    return S, f


def monthly_returns():
    R = pd.read_pickle(ROOT / "data/daily_returns.pkl")
    M = (1 + R).resample("ME").prod(min_count=10) - 1
    mk = pd.read_csv(ROOT / "data/market_daily.csv", index_col=0, parse_dates=True)
    fac = ((1 + mk[["mktrf", "smb", "hml", "rf"]] / (100 if mk.mktrf.abs().max() > 1 else 1)).resample("ME").prod() - 1)
    return M, fac


def hac(y, X, lags=6):
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1); G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += w * (G + G.T)
    return b, np.sqrt(np.diag(XtXi @ S @ XtXi))


def main():
    measure = sys.argv[2] if len(sys.argv) > 2 else "sim"
    forms = ["10-K", "10-Q"] if (len(sys.argv) > 1 and sys.argv[1] == "both") else ["10-K"]
    if len(sys.argv) > 3 and sys.argv[3] == "cached":  # reuse output/similarity.csv (rigor audit)
        S = pd.read_csv(OUT / "similarity.csv", parse_dates=["fd"]); S = S[S.form.isin(forms)]; f = A.firms()
    else:
        S, f = similarities(forms)
    S["sim"] = S[measure]
    print("measure:", measure)
    print("pairs:", len(S), S.groupby(S.fd.dt.year).sim.agg(["count", "mean", "median"]).round(3).to_string())
    M, fac = monthly_returns()
    months = M.index
    S["me"] = S.fd + pd.offsets.MonthEnd(0)
    port = []
    for t in months[:-1]:
        cur = S[(S.me <= t) & (S.me > t - pd.DateOffset(months=3 if "10-Q" in forms else 12))]
        cur = cur.sort_values("fd").groupby("ticker").tail(1)
        cur = cur[cur.ticker.isin(M.columns)]
        if len(cur) < 100:
            continue
        cur["q"] = pd.qcut(cur.sim.rank(method="first"), 5, labels=False) + 1
        nxt = months[months.get_loc(t) + 1]
        r = M.loc[nxt, cur.ticker].values
        cur["r"] = r; cur = cur.dropna(subset=["r"])
        cur["w"] = f.mcap_2022_11.reindex(cur.ticker).values
        ew = cur.groupby("q").r.mean()
        vw = cur.groupby("q").apply(lambda g: np.average(g.r, weights=g.w), include_groups=False)
        port.append((nxt, ew[5] - ew[1], vw[5] - vw[1], ew[1], ew[5], len(cur)))
    P = pd.DataFrame(port, columns=["month", "ls_ew", "ls_vw", "q1", "q5", "n"]).set_index("month")
    P = P.join(fac)
    P["post"] = (P.index >= "2022-12-31").astype(float)
    P.to_csv(OUT / ("lazy_prices_portfolios.csv" if measure == "sim_tf" else f"lazy_prices_portfolios_{measure}.csv"))
    print("\nmonths:", len(P), "pre", int((P.post == 0).sum()), "post", int(P.post.sum()), " mean firms", int(P.n.mean()))
    for col in ["ls_ew", "ls_vw"]:
        for name, cols in [("raw", []), ("CAPM", ["mktrf"]), ("FF3", ["mktrf", "smb", "hml"])]:
            Q = P.dropna(subset=cols + [col]); X = Q[cols].values if cols else None
            res = []
            for p in (0, 1):
                g = Q[Q.post == p]
                b, se = hac(g[col].values * 100, None if X is None else X[Q.post.values == p])
                res.append(f"{'pre' if p == 0 else 'post'} {b[0]:.3f} ({se[0]:.3f})")
            Xd = np.column_stack([Q.post.values] + ([] if X is None else [X, X * Q.post.values[:, None]]))
            b, se = hac(Q[col].values * 100, Xd)
            print(f"{col} {name:4s} monthly % : " + "; ".join(res) + f"; post-pre {b[1]:.3f} ({se[1]:.3f})")


if __name__ == "__main__":
    main()
