"""Coverage of the repaired sample (rigor audit, 2026-12-07).

After code/fix_sample.py and code/fix_sample2.py, count the $1bn+ registrants (by current CIK) that still have no
pre-release 10-K and say why, using output/fix_sample2_diagnosis.csv and the cached submissions; and measure how much
workforce-scored market value is still missing. Writes output/coverage_v2.json.
"""
import json, pathlib, sys
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_workforce as W

ROOT = A.ROOT; RAW = ROOT / "data/raw"


def main():
    f = A.firms()
    m = json.loads((RAW / "company_tickers_2026-12-07.json").read_text())
    cikmap = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in m.values()}
    tick = (RAW / "price_universe.txt").read_text().split()
    D = pd.read_csv(ROOT / "data/mcap_2022_11_v2.csv", keep_default_na=False, na_values=[""])
    T = pd.read_csv(ROOT / "data/tenk_counts_v2.csv", dtype={"sic": str}, keep_default_na=False, na_values=[""])
    O = pd.read_csv(ROOT / "data/tenk_counts.csv", dtype={"sic": str}, keep_default_na=False, na_values=[""])
    mc = D.drop_duplicates("ticker").set_index("ticker").mcap.to_dict()
    pre_t = set(T[T.which == "pre"].ticker); pre_c = set(T[T.which == "pre"].cik)
    G = pd.read_csv(ROOT / "output/fix_sample2_diagnosis.csv")
    G = G[G.step == "10k"].drop_duplicates("ticker", keep="last").set_index("ticker").result
    seen, rows = set(), []
    for t in tick:
        if t not in cikmap or mc.get(t, 0) < 1e9 or cikmap[t] in seen:
            continue
        seen.add(cikmap[t])
        if t in pre_t or cikmap[t] in pre_c:
            continue
        r = str(G.get(t, "not attempted"))
        cat = ("foreign filer (20-F/40-F)" if r.startswith("foreign") else
               "current CIK belongs to a later merger or de-SPAC (2022 firm differs)" if r.startswith("predecessor rejected") else
               "no 10-K filed in window (new registrant, spin-off or fiscal-year timing)" if r.startswith("no 10-K") else r)
        rows.append(dict(ticker=t, cik=cikmap[t], mcap=mc[t], why=cat))
    R = pd.DataFrame(rows)
    info = {"big_ciks": len(seen), "with_pre": len(seen) - len(R), "missing": len(R),
            "missing_by_reason": R.why.value_counts().to_dict()}
    A.SAMPLE_V = ""; f0 = A.firms(); A.SAMPLE_V = "_v2"
    info["firms_original"] = int(len(f0)); info["firms_repaired"] = int(len(f))
    added = f.index.difference(f0.index)
    info["firms_added"] = int(len(added))
    info["added_top"] = ", ".join(f.loc[added].sort_values("mcap_2022_11", ascending=False).index[:25])
    info["added_mcap_tn"] = float(f.loc[added].mcap_2022_11.sum() / 1e12); info["sample_mcap_tn"] = float(f.mcap_2022_11.sum() / 1e12)
    nf = R[~R.why.str.startswith("foreign")]
    info["missing_nonforeign"] = int(len(nf)); info["missing_nonforeign_list"] = ", ".join(nf.sort_values("mcap", ascending=False).ticker)
    # $1bn-priced tickers that still have no market value because shares are reported only by class
    info["no_mcap_multiclass_examples"] = "V, BRK-A/BRK-B, COKE"
    w = W.workforce(f)
    info["wf_firms"] = int(len(w))
    (ROOT / "output/coverage_v2.json").write_text(json.dumps(info, indent=1, default=str))
    R.to_csv(ROOT / "output/coverage_v2_missing.csv", index=False)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
