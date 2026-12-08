"""Pilot B: when a firm first mentions generative AI in an SEC filing, does its stock start moving with AI stocks?

Treatment date: first 10-K, 10-Q or 8-K (any exhibit) in SEC full-text search that contains "generative AI",
"generative artificial intelligence", "large language model(s)", "ChatGPT" or "GenAI" (data/efts_hits.csv).
Outcome: firm-quarter loading on an AI factor (AIQ residual on SPY), controlling for SPY and the firm's leave-one-out SIC2
industry return (data/aibeta.csv); also the partial R^2 of the AI factor.
Design: stacked event study. For each first-mention quarter c (2023Q1-2025Q4), treated = firms first mentioning in c;
controls = firms not mentioning before c+5 (or never). Window: quarters -4..+4. FE: firm x stack, SIC2 x quarter x stack.
SE clustered by firm.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/pilot_talk.py
"""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
A.SAMPLE_V = ""  # filing-text tests stay on the original sample (10-Q/8-K texts were downloaded only for it)

ROOT = A.ROOT


def first_mentions(f):
    h = pd.read_csv(ROOT / "data/efts_hits.csv")
    h = h.drop_duplicates(["cik", "adsh", "doc", "term"])
    h["file_date"] = pd.to_datetime(h.file_date)
    h["periodic"] = h.root_form.isin(["10-K", "10-Q"])
    cik2t = f.reset_index().drop_duplicates("cik").set_index("cik").ticker
    h = h[h.cik.isin(cik2t.index)]
    h["ticker"] = h.cik.map(cik2t)
    g = h.sort_values("file_date").groupby("ticker")
    fm = pd.DataFrame({"first": g.file_date.first(), "first_form": g.root_form.first(),
                       "first_periodic": h[h.periodic].groupby("ticker").file_date.min(),
                       "first_8k": h[~h.periodic].groupby("ticker").file_date.min(),
                       "n_docs": g.size()})
    return fm


def stacked(D, fm, y, lo=-4, hi=4, cohorts=None):
    q = pd.PeriodIndex(D.quarter, freq="Q")
    D = D.assign(qi=q.year * 4 + q.quarter - 1)
    fq = fm["first"].dt.to_period("Q")
    fqi = (fq.dt.year * 4 + fq.dt.quarter - 1)
    stacks = []
    for c in cohorts:
        treat = fqi[fqi == c].index
        ctrl = set(D.ticker.unique()) - set(fqi[fqi < c + hi + 1].index)
        d = D[(D.qi >= c + lo) & (D.qi <= c + hi) & (D.ticker.isin(set(treat) | ctrl))].copy()
        d["rel"] = np.where(d.ticker.isin(treat), d.qi - c, -99)
        d["stack"] = c
        stacks.append(d)
    S = pd.concat(stacks)
    S["fs"] = S.ticker + "_" + S["stack"].astype(str)
    S["iqs"] = S.sic2 + "_" + S.qi.astype(str) + "_" + S["stack"].astype(str)
    xs = []
    for k in range(lo, hi + 1):
        if k == -1:
            continue
        S[f"r{k}"] = (S.rel == k).astype(float); xs.append(f"r{k}")
    r, n, G = A.fe_ols(S, y, xs, ["fs", "iqs"], "ticker")
    S["postd"] = ((S.rel >= 0) & (S.rel != -99)).astype(float)
    S["pred"] = ((S.rel < -1) & (S.rel != -99)).astype(float)
    r2, _, _ = A.fe_ols(S, y, ["postd", "pred"], ["fs", "iqs"], "ticker")
    return r, r2, n, G, S.loc[S.rel != -99, "ticker"].nunique()


def main():
    f = A.firms()
    fm = first_mentions(f)
    print("firms in sample:", len(f), " with any genAI mention by Nov 2026:", len(fm))
    print("first mention by year:\n", fm["first"].dt.year.value_counts().sort_index().to_string())
    print("first mention form:\n", fm.first_form.value_counts().to_string())
    D = pd.read_csv(ROOT / "data/aibeta.csv")
    D = D.join(f[["sic2", "exp"]], on="ticker")
    for fac in ["aiq", "botz"]:
        d = D[D.factor == fac].copy()
        lo_, hi_ = d.b_ai.quantile([0.01, 0.99]); d["b"] = d.b_ai.clip(lo_, hi_)
        d["pr2"] = d.partial_r2 * 100
        cohorts = list(range(2023 * 4, 2026 * 4))  # 2023Q1..2025Q4
        for y in ["b", "pr2"]:
            r, r2, n, G, nt = stacked(d, fm, y, cohorts=cohorts)
            print(f"\n{fac} {y}: n={n} firms={G} treated firms={nt}")
            print("event-time:", " ".join(f"{k[1:]}:{v.b:.3f}({v.se:.3f})" for k, v in r.iterrows()))
            print("post (0..4) vs -1:", f"{r2.loc['postd', 'b']:.3f} ({r2.loc['postd', 'se']:.3f});",
                  "pre (-4..-2) vs -1:", f"{r2.loc['pred', 'b']:.3f} ({r2.loc['pred', 'se']:.3f})")
    fm.to_csv(ROOT / "output/first_mentions.csv")


if __name__ == "__main__":
    main()
