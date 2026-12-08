"""Bad news and filing length before vs after ChatGPT. Follows docs/plan_obfuscation.md.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/obfuscation.py
"""
import gzip, json, pathlib, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
A.SAMPLE_V = ""  # filing-text tests stay on the original sample (10-Q/8-K texts were downloaded only for it)

ROOT = A.ROOT
WC = ROOT / "data/raw/wordcounts2"
OUT = ROOT / "output"
VOW = re.compile(r"[aeiouy]+")


def syll(w):
    n = len(VOW.findall(w))
    if w.endswith("e") and n > 1 and not w.endswith("le"):
        n -= 1
    return max(n, 1)


def text_stats(acc, cache={}):
    p = WC / f"{acc}.json.gz"
    if not p.exists():
        return (np.nan, np.nan)
    d = json.loads(gzip.decompress(p.read_bytes()))
    n = sum(d.values())
    if n < 500:
        return (np.nan, np.nan)
    cx = 0
    for w, c in d.items():
        s = cache.get(w)
        if s is None:
            s = cache[w] = syll(w)
        if s >= 3:
            cx += c
    return (np.log(n), cx / n)


def build():
    f = A.firms()
    cik2t = f.reset_index().drop_duplicates("cik").set_index("cik").ticker
    F = pd.read_csv(ROOT / "data/filings.csv").drop_duplicates("accession")
    F = F[F.form.isin(["10-K", "10-Q"]) & F.cik.isin(cik2t.index) & (F.filing_date >= "2019-01-01")].copy()
    X = pd.read_csv(ROOT / "data/filing_facts.csv").drop_duplicates("accession")
    F = F.merge(X[["accession", "ni", "assets", "ni_prev_year"]], on="accession", how="inner")
    st = [text_stats(a) for a in F.accession]
    F["lwords"] = [s[0] for s in st]; F["cxshare"] = [s[1] for s in st]
    F = F.dropna(subset=["lwords", "ni", "assets"])
    F = F[F.assets > 0]
    F["ticker"] = F.cik.map(cik2t)
    F["fd"] = pd.to_datetime(F.filing_date)
    F["q"] = F.fd.dt.to_period("Q").astype(str)
    F["fq"] = F.form + "_" + F.q
    F["ff"] = F.ticker + "_" + F.form
    F["post"] = (F.fd >= "2022-12-01").astype(float)
    F["loss"] = (F.ni < 0).astype(float)
    F["dni"] = ((F.ni - F.ni_prev_year) / F.assets).clip(-0.2, 0.2)
    F["decline"] = (F.ni < F.ni_prev_year).astype(float).where(F.ni_prev_year.notna())
    F["lassets"] = np.log(F.assets)
    F = F.sort_values(["ff", "fd"])
    # year-over-year change in length vs same form ~1 year earlier
    F["dlwords"] = np.nan
    for k, g in F.groupby("ff"):
        for i, r in g.iterrows():
            prev = g[(g.fd <= r.fd - pd.Timedelta(days=330)) & (g.fd >= r.fd - pd.Timedelta(days=400))]
            if len(prev):
                F.at[i, "dlwords"] = r.lwords - prev.lwords.iloc[-1]
    F.to_csv(OUT / "obfuscation_panel.csv", index=False)
    return F


def reg(D, y, xs, fes=("ff", "fq")):
    d = D.dropna(subset=[y] + xs).copy()
    r, n, G = A.fe_ols(d, y, xs, list(fes), "ticker")
    return r, n, G


def main():
    p = OUT / "obfuscation_panel.csv"
    F = pd.read_csv(p, parse_dates=["fd"]) if (len(sys.argv) > 1 and sys.argv[1] == "cached") else build()
    print("filings:", len(F), " firms:", F.ticker.nunique(), " loss share:", round(F.loss.mean(), 3))
    print(F.groupby([F.fd.dt.year, "loss"]).lwords.mean().unstack().round(3).to_string())
    F["loss_post"] = F.loss * F.post; F["dni_post"] = F.dni * F.post; F["dec_post"] = F.decline * F.post
    out = []
    for name, D in [("all", F), ("10-K", F[F.form == "10-K"]), ("10-Q", F[F.form == "10-Q"])]:
        for y in ["lwords", "cxshare"]:
            r, n, G = reg(D, y, ["loss", "loss_post", "lassets"])
            out.append((name, y, "loss", r.loc["loss", "b"], r.loc["loss", "se"], r.loc["loss_post", "b"], r.loc["loss_post", "se"], n))
            r, n, G = reg(D, y, ["dni", "dni_post", "lassets"])
            out.append((name, y, "dni", r.loc["dni", "b"], r.loc["dni", "se"], r.loc["dni_post", "b"], r.loc["dni_post", "se"], n))
        r, n, G = reg(D, "dlwords", ["decline", "dec_post", "lassets"], fes=("fq",))
        out.append((name, "dlwords", "decline", r.loc["decline", "b"], r.loc["decline", "se"], r.loc["dec_post", "b"], r.loc["dec_post", "se"], n))
        r, n, G = reg(D, "dlwords", ["dni", "dni_post", "lassets"], fes=("fq",))
        out.append((name, "dlwords", "dni", r.loc["dni", "b"], r.loc["dni", "se"], r.loc["dni_post", "b"], r.loc["dni_post", "se"], n))
    T = pd.DataFrame(out, columns=["sample", "y", "news", "b_news", "se_news", "b_news_post", "se_news_post", "n"])
    print(T.round(4).to_string()); T.to_csv(OUT / "obfuscation.csv", index=False)
    # placebo
    P = F[F.fd < "2022-12-01"].copy(); P["pp"] = (P.fd >= "2020-12-01").astype(float)
    P["loss_pp"] = P.loss * P.pp; P["dni_pp"] = P.dni * P.pp
    extra = []
    for y in ["lwords", "dlwords"]:
        fes = ("ff", "fq") if y == "lwords" else ("fq",)
        r, n, G = reg(P, y, ["loss", "loss_pp", "lassets"], fes)
        print(f"placebo Dec2020 {y}: loss x pp {r.loc['loss_pp', 'b']:.4f} ({r.loc['loss_pp', 'se']:.4f})")
        extra.append(("placebo Dec2020", y, r.loc["loss_pp", "b"], r.loc["loss_pp", "se"], n))
    # by year: loss x year (2022 base) in levels with firm-form FE
    for yr in range(2019, 2027):
        F[f"l{yr}"] = F.loss * (F.fd.dt.year == yr)
    xs = ["loss"] + [f"l{yr}" for yr in range(2019, 2027) if yr != 2022] + ["lassets"]
    r, n, G = reg(F, "lwords", xs)
    print("loss x year (base 2022):", " ".join(f"{k[1:]}:{v.b:.3f}({v.se:.3f})" for k, v in r.iterrows() if k.startswith("l2")))
    extra += [(f"loss x {k[1:]}", "lwords", v.b, v.se, n) for k, v in r.iterrows() if k.startswith("l2")]
    pd.DataFrame(extra, columns=["spec", "y", "b", "se", "n"]).to_csv(OUT / "obfuscation_extra.csv", index=False)


if __name__ == "__main__":
    main()
