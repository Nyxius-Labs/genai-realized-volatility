"""Offline check of the sample-coverage bug (rigor audit, 2026-12-07).

fetch_10k.py searched only the 'recent' block of each firm's SEC submissions, so frequent filers whose 'recent' block
starts after Nov 2022 lost their pre-ChatGPT 10-K and were dropped. Some submissions requests failed outright.
A full repair needs SEC access (code/fix_sample.py). Offline, this script:
1. counts $1bn+ firms (by CIK) in data/mcap_2022_11.csv with no pre-period 10-K row, and why;
2. adds the dropped firms whose cached submissions file gives an SIC code to the workforce-exposure sample (the workforce
   measure needs no 10-K text), and reruns the main workforce estimates on the enlarged sample.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/coverage_check.py
Writes output/coverage_check.csv and output/coverage_check.json.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
A.SAMPLE_V = ""  # this check documents the ORIGINAL sample; code/coverage_v2.py covers the repaired one
import pilot_workforce as W

ROOT = A.ROOT
RAW = ROOT / "data/raw"


def main():
    f = A.firms()
    mc = pd.read_csv(ROOT / "data/mcap_2022_11.csv", keep_default_na=False, na_values=[""])
    big = mc[mc.mcap >= 1e9].sort_values("mcap", ascending=False).drop_duplicates("cik")
    t = pd.read_csv(ROOT / "data/tenk_counts.csv", dtype={"sic": str})
    pre = set(t[t.which == "pre"].cik)
    miss = big[~big.cik.isin(pre)].copy()
    miss["has_subs"] = [(RAW / "submissions" / f"{c}.json").exists() for c in miss.cik]
    info = {"big_ciks": int(len(big)), "missing_pre": int(len(miss)), "missing_with_subs": int(miss.has_subs.sum()),
            "missing_mcap_median_bn": float(miss.mcap.median() / 1e9), "kept_mcap_median_bn": float(big[big.cik.isin(pre)].mcap.median() / 1e9),
            "missing_top20": ", ".join(miss.ticker.head(20))}
    # SIC and 10-K status for dropped firms with a cached submissions file
    add = []
    for _, r in miss[miss.has_subs].iterrows():
        s = json.loads((RAW / "submissions" / f"{r.cik}.json").read_text())
        rec = s["filings"]["recent"]
        start = min(rec["filingDate"]) if rec["filingDate"] else ""
        tenk = any(fm == "10-K" for fm in rec["form"])
        older = len(s["filings"].get("files", [])) > 0  # older filings exist on further pages
        add.append(dict(ticker=r.ticker, cik=r.cik, sic=str(s.get("sic", "")), mcap_2022_11=r.mcap, recent_start=start, files10k=tenk, older=older))
    add = pd.DataFrame(add)
    info["recent_starts_after_2021_10k"] = int(((add.sic != "") & add.files10k & (add.recent_start > "2021-12-01")).sum())
    add = add[(add.sic != "") & add.files10k & (add.recent_start > "2021-12-01") & add.older]  # truncated 10-K filers
    info["added_truncated_10k_filers"] = int(len(add))
    info["added_list"] = ", ".join(add.sort_values("mcap_2022_11", ascending=False).ticker)
    add = add.set_index("ticker")
    add["sic2"] = add.sic.str[:2]
    g = pd.concat([f[["cik", "sic", "sic2", "mcap_2022_11"]].assign(added=0),
                   add[["cik", "sic", "sic2", "mcap_2022_11"]].assign(added=1)])
    g = g[~g.index.duplicated()]
    g["tech"] = g.sic2.isin(["35", "36", "73"])
    w = W.workforce(g)
    g = g.join(w[["firmgenaiexp_estz_total"]], how="inner")
    g["wexp"] = (g.firmgenaiexp_estz_total - g.firmgenaiexp_estz_total.mean()) / g.firmgenaiexp_estz_total.std()
    g["sizeq"] = pd.qcut(np.log(g.mcap_2022_11), 5, labels=False)
    info["wf_firms_enlarged"] = int(len(g)); info["wf_added_with_score"] = int(g.added.sum())
    # all missing $1bn registrants that would have a workforce score, and their market value
    allm = miss.set_index("ticker")[["cik", "mcap"]].rename(columns={"mcap": "mcap_2022_11"})
    allm = allm[~allm.index.duplicated()]
    try:
        wm = W.workforce(allm.assign(sic="", sic2="", tech=False))
        sc = allm.join(wm[["firmgenaiexp_estz_total"]], how="inner")
        wk = f.join(W.workforce(f)[["firmgenaiexp_estz_total"]], how="inner")
        info["missing_with_wf_score"] = int(len(sc)); info["missing_wf_mcap_tn"] = float(sc.mcap_2022_11.sum() / 1e12)
        info["kept_wf_mcap_tn"] = float(wk.mcap_2022_11.sum() / 1e12)
        info["missing_wf_mcap_share"] = info["missing_wf_mcap_tn"] / (info["missing_wf_mcap_tn"] + info["kept_wf_mcap_tn"])
    except Exception as e:
        print("scored-missing count failed:", e)
    M = pd.read_csv(ROOT / "data/monthly_vol.csv")
    M = M[M.ticker.isin(g.index)].join(g[["wexp", "sic2", "sizeq", "tech", "added"]], on="ticker")
    for c in ["rv", "ivol", "svol"]:
        M["l" + c] = np.log(M[c].clip(lower=1e-4))
    M["sic2m"] = M.sic2 + "_" + M.month; M["sizem"] = M.sizeq.astype(str) + "_" + M.month
    rows = []
    for y in ["lrv", "livol", "lsvol", "beta"]:
        for nm, kw in [("main", {}), ("extended", dict(end="2026-11")), ("no industry FE", dict(fes=("ticker", "month", "sizem")))]:
            b, se, n, G = A.did(M, y, expvar="wexp", **kw)
            rows.append((y, nm, b, se, n, G))
            print(y, nm, round(b, 4), round(se, 4), n, G, flush=True)
    pd.DataFrame(rows, columns=["y", "spec", "b", "se", "n", "firms"]).to_csv(ROOT / "output/coverage_check.csv", index=False)
    (ROOT / "output/coverage_check.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
