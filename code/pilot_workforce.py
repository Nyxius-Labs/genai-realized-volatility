"""Pilot W: same volatility design as analysis.py, with workforce generative-AI exposure
(Eisfeldt, Schubert, Taska, Zhang 2026; firm scores from artificialminushuman.com, keyed by GVKEY; linked to CIK with
farr::gvkey_ciks, CRAN, MIT licence).

Exposure: z-score of firmgenaiexp_estz_total (and of the core-task part) across matched sample firms.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/pilot_workforce.py
"""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A

ROOT = A.ROOT


def workforce(f):
    e = pd.read_csv(ROOT / "data/raw/genaiexp_estz_firmscores.csv", dtype={"gvkey": str})
    e["gvkey"] = e.gvkey.str.zfill(6)
    L = pd.read_csv(ROOT / "data/gvkey_cik.csv", dtype={"gvkey": str})
    L["gvkey"] = L.gvkey.str.zfill(6)
    day = (pd.Timestamp("2022-11-30") - pd.Timestamp("1970-01-01")).days
    L = L[(L.first_date.fillna(0) <= day) & (L.last_date.fillna(1e9) >= day)]
    L = L.drop_duplicates(["gvkey", "cik"])
    m = e.merge(L[["gvkey", "cik"]], on="gvkey").drop_duplicates("cik")
    m["cik"] = m.cik.astype(int)
    x = f.reset_index()[["ticker", "cik"]].merge(m, on="cik", how="inner").drop_duplicates("ticker").set_index("ticker")
    if "cik_now" in f:  # rigor audit: reorganized firms whose new CIK was already the active link on 30 Nov 2022
        g = f[~f.index.isin(x.index) & f.cik_now.notna()].reset_index()[["ticker", "cik_now"]]
        g["cik"] = g.cik_now.astype(int)
        y = g[["ticker", "cik"]].merge(m, on="cik", how="inner").drop_duplicates("ticker").set_index("ticker")
        x = pd.concat([x, y])
    return x


def main():
    f = A.firms()
    w = workforce(f)
    f = f.join(w[["firmgenaiexp_estz_total", "firmgenaiexp_estz_core", "firmgenaiexp_estz_supplemental"]], how="inner")
    for c, n in [("firmgenaiexp_estz_total", "wexp"), ("firmgenaiexp_estz_core", "wcore")]:
        f[n] = (f[c] - f[c].mean()) / f[c].std()
    f["wtop"] = (f.firmgenaiexp_estz_total >= f.firmgenaiexp_estz_total.quantile(0.8)).astype(float)
    print("matched firms:", len(f), "corr(workforce exp, 10-K exp):", round(f.wexp.corr(f.exp), 3))
    # share of exposure variance within SIC2
    within = f.wexp - f.wexp.groupby(f.sic2).transform("mean")
    print("share of workforce-exposure variance within SIC2:", round(within.var() / f.wexp.var(), 3))
    M = pd.read_csv(ROOT / "data/monthly_vol.csv")
    M = M[M.ticker.isin(f.index)].copy()
    M = M.join(f[["wexp", "wcore", "wtop", "exp", "sic2", "sizeq", "tech"]], on="ticker")
    for c in ["rv", "ivol", "svol"]:
        M["l" + c] = np.log(M[c].clip(lower=1e-4))
    M["sic2m"] = M.sic2 + "_" + M.month
    M["sizem"] = M.sizeq.astype(str) + "_" + M.month
    rows = []
    for y in ["lrv", "livol", "lsvol", "beta"]:
        for name, kw in [("within SIC2", {}), ("no industry FE", dict(fes=("ticker", "month", "sizem"))),
                         ("core tasks", dict(expvar="wcore")), ("top quintile", dict(expvar="wtop")),
                         ("extended to Nov 2026", dict(end="2026-11")),
                         ("placebo Dec 2020", dict(start="2019-01", end="2022-11", post="2020-12"))]:
            b, se, n, G = A.did(M, y, **({"expvar": "wexp"} | kw))
            rows.append((y, name, b, se, b / se, n, G))
        b, se, n, G = A.did(M[~M.tech], y, expvar="wexp")
        rows.append((y, "drop tech", b, se, b / se, n, G))
    T = pd.DataFrame(rows, columns=["y", "spec", "b", "se", "t", "n", "firms"])
    print(T.to_string(float_format=lambda v: f"{v:.4f}"))
    T.to_csv(ROOT / "output/did_workforce.csv", index=False)
    M["exp"] = M.wexp
    for y in ["lrv", "livol", "beta"]:
        e = A.event(M, y)
        print(y, " ".join(f"{l}:{b:.3f}({s:.3f})" for l, b, s in zip(e.lab, e.b, e.se)))
        e.to_csv(ROOT / f"output/event_workforce_{y}.csv")


if __name__ == "__main__":
    main()
