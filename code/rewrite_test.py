"""Did AI-exposed firms rewrite their filings more after ChatGPT? change = 1 - tf-idf cosine similarity to the same form
a year earlier (output/similarity.csv from lazy_prices.py both). DiD on workforce exposure (Eisfeldt et al.) and 10-K
AI-term exposure; firm x form FE and form x quarter x SIC2 FE; SE by firm.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/rewrite_test.py"""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A, pilot_workforce as W
A.SAMPLE_V = ""  # filing-text tests stay on the original sample (10-Q/8-K texts were downloaded only for it)
f = A.firms(); w = W.workforce(f)
S = pd.read_csv(A.ROOT / "output/similarity.csv", parse_dates=["fd"])
S = S.join(f[["exp", "sic2"]], on="ticker").join(w[["firmgenaiexp_estz_total"]], on="ticker")
S["wexp"] = (S.firmgenaiexp_estz_total - S.firmgenaiexp_estz_total.mean()) / S.firmgenaiexp_estz_total.std()
for c in ["sim", "sim_jac"]:
    S["chg_" + c] = 1 - S[c]
S["post"] = (S.fd >= "2022-12-01").astype(float)
S["q"] = S.fd.dt.to_period("Q").astype(str)
S["ff"] = S.ticker + "_" + S.form; S["fqs"] = S.form + "_" + S.q + "_" + S.sic2.astype(str); S["fq"] = S.form + "_" + S.q
for e in ["wexp", "exp"]:
    S[e + "_post"] = S[e] * S.post
    for yr in range(2019, 2027):
        S[f"{e}_{yr}"] = S[e] * (S.fd.dt.year == yr)
for y in ["chg_sim", "chg_sim_jac"]:
    S[y] = S[y].clip(upper=S[y].quantile(0.99))
    for e in ["wexp", "exp"]:
        for fes, nm in [(["ff", "fqs"], "within SIC2"), (["ff", "fq"], "no ind")]:
            for frm in ["both", "10-K"]:
                d = S.dropna(subset=[y, e]); d = d if frm == "both" else d[d.form == "10-K"]
                r, n, G = A.fe_ols(d, y, [e + "_post"], fes, "ticker")
                print(f"{y:12s} {e:5s} {nm:11s} {frm:5s}: {r.iloc[0].b:.4f} ({r.iloc[0].se:.4f}) n={n} mean={d[y].mean():.4f}")
        d = S.dropna(subset=[y, e])
        xs = [f"{e}_{yr}" for yr in range(2019, 2027) if yr != 2022]
        r, n, G = A.fe_ols(d, y, xs, ["ff", "fqs"], "ticker")
        print("   by year:", " ".join(f"{k[-4:]}:{v.b:.4f}({v.se:.4f})" for k, v in r.iterrows()))
