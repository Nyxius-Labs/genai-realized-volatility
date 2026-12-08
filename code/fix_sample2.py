"""Second sample repair (rigor audit, 2026-12-07), run after code/fix_sample.py.

fix_sample.py repaired firms whose pre-release 10-K was on an older submissions page. Its log showed two causes it
could not fix (diagnosis in output/fix_sample2_diagnosis.csv):

1. Successor CIKs. The ticker file of 2026-12-07 maps some tickers to a CIK created after November 2022 by a
   reorganization (new holding company, redomicile, spin-merger): Exxon Mobil (XOM -> ExxonMobil Holdings), BlackRock,
   Ferguson, Bunge, Howard Hughes, HF Sinclair, QuidelOrtho, Apollo, DraftKings, Sinclair ... The new CIK has no 2022
   share count and no 2022 10-K. Fix: use the CIK that filed for the same company in 2022. The predecessor is found
   from the farr GVKEY-CIK link table (another CIK of the same GVKEY whose link covers part of Dec 2021 - Nov 2022);
   two firms not in that table are mapped by hand (XOM -> 34088, SBGI -> 912752) and every mapping is checked by
   printing the predecessor's SEC name.
2. Multi-class firms (Visa, Berkshire Hathaway, Coca-Cola Consolidated, ...). They report shares outstanding by class,
   which the SEC company-concept API drops, so no share count near October 2022 was found. Fix: use the firm's
   weighted-average diluted (else basic) shares for a quarter ending within 200 days of 31 Oct 2022 from the full
   company-facts file, times the traded class's price (Berkshire would be priced with BRK-A). These are
   approximations, flagged in the `source` column. In the 7 Dec 2026 run no such facts existed for Visa, Berkshire
   Hathaway or Coca-Cola Consolidated, so those three remain without a market value and outside the sample.

Foreign private issuers that file 20-F or 40-F (Toyota, HSBC, ASML, Novartis, ...) have no 10-K and stay out by design,
as do firms that first registered after November 2022 or only filed registration statements in the window.

Appends rows (added=2) to data/mcap_2022_11_v2.csv and data/tenk_counts_v2.csv. The 10-K rows keep the ticker and
record the 2022 CIK in `cik` (so the workforce link, which is dated 30 Nov 2022, matches) and the current CIK in
`cik_now`.
Run: SEC_UA="$(cat ~/.config/sec_ua)" PYTHONPATH=~/economics/pilots/.pylib python3 code/fix_sample2.py
"""
import gzip, json, re, sys
import pandas as pd

sys.argv = sys.argv[:1]
import fix_sample as FS  # exits unless SEC_UA is set

ROOT, RAW = FS.ROOT, FS.RAW
LO, HI = 18962, 19325  # 2021-12-01 .. 2022-11-30 in days since 1970
HAND = {"XOM": 34088, "SBGI": 912752}


def facts(c):
    p = RAW / "companyfacts_full_v2" / f"{c}.json.gz"
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        raw = FS.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json")
        if raw is None:
            return None
        p.write_bytes(gzip.compress(raw or b"{}"))
    try:
        return json.loads(gzip.decompress(p.read_bytes()))
    except Exception:
        return None


def wa_shares(c):
    """Weighted-average diluted (else basic) shares for a quarter ending near Oct 2022 (non-dimensional facts)."""
    F = facts(c)
    if not F:
        return None, None
    g = F.get("facts", {}).get("us-gaap", {})
    for tag, lab in [("WeightedAverageNumberOfDilutedSharesOutstanding", "wa_diluted"),
                     ("WeightedAverageNumberOfSharesOutstandingBasic", "wa_basic")]:
        u = g.get(tag, {}).get("units", {}).get("shares", [])
        df = pd.DataFrame(u)
        if df.empty or "start" not in df:
            continue
        df["end"] = pd.to_datetime(df.end); df["start"] = pd.to_datetime(df.start)
        df = df[((df.end - df.start).dt.days < 100) & ((df.end - pd.Timestamp("2022-10-31")).abs().dt.days <= 200)]
        if len(df):
            df["gap"] = (df.end - pd.Timestamp("2022-10-31")).abs().dt.days
            return float(df.sort_values(["gap", "filed"]).iloc[0].val), lab
    return None, None


STOP = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "holdings", "holding", "group", "the",
        "global", "sa", "nv", "lp", "llc", "trust", "fund", "de", "new", "and", "of"}
NAMEOK = {"DINO"}  # HollyFrontier -> HF Sinclair (verified: same company, 2022 holding-company reorganization)


def same_firm(a, b, t=""):
    """Rough check that two SEC names belong to one company (guards against noisy GVKEY-CIK links)."""
    if t in NAMEOK:
        return True
    norm = lambda x: re.sub(r"[^a-z0-9 ]", " ", str(x).lower())
    ta = {w for w in norm(a).split() if w not in STOP}; tb = {w for w in norm(b).split() if w not in STOP}
    ja, jb = "".join(norm(a).split()), "".join(norm(b).split())
    return bool(ta & tb) or (len(ja) >= 5 and ja[:5] == jb[:5])


def name_of(c):
    s = FS.all_filings(c)
    return (s or {}).get("name", "?"), s


def main():
    m = json.loads((RAW / "company_tickers_2026-12-07.json").read_text())
    cikmap = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in m.values()}
    tick = (RAW / "price_universe.txt").read_text().split()
    D = pd.read_csv(ROOT / "data/mcap_2022_11_v2.csv", keep_default_na=False, na_values=[""])
    T = pd.read_csv(ROOT / "data/tenk_counts_v2.csv", dtype={"sic": str}, keep_default_na=False, na_values=[""])
    L = pd.read_csv(ROOT / "data/gvkey_cik.csv", dtype={"gvkey": str})
    frames = [FS.frame("shares_2022q3"), FS.frame("shares_CY2022Q2I"), FS.frame("shares_CY2022Q4I")]
    fname = {}
    for nm in ["shares_2022q3", "shares_CY2022Q2I", "shares_CY2022Q4I"]:
        for d in json.loads((RAW / f"{nm}.json").read_text())["data"]:
            fname.setdefault(d["cik"], d.get("entityName", ""))
    title = {v["ticker"].replace(".", "-"): v["title"] for v in m.values()}

    def pred(t):
        if t in HAND:
            return HAND[t]
        c = cikmap.get(t)
        g = L[L.cik == c].gvkey.unique()
        o = L[L.gvkey.isin(g) & (L.cik != c) & (L.first_date.fillna(0) <= HI) & (L.last_date.fillna(1e9) >= LO)]
        o = o.sort_values("last_date", ascending=False)
        return int(o.cik.iloc[0]) if len(o) else None

    have = set(D.ticker)
    pre_ciks = set(T[T.which == "pre"].cik)
    diag, mrows = [], []
    # ---- market values for tickers that have a 2022 price but no market value
    for t in tick:
        if t in have or t not in cikmap:
            continue
        px = FS.raw_close(t)
        if px is None:
            continue
        c = cikmap[t]; pc = pred(t) or c
        if pc != c and pc in fname and not same_firm(title.get(t, ""), fname[pc], t):
            diag.append(dict(step="mcap", ticker=t, cik_now=c, cik_2022=pc, result="predecessor rejected: " + fname[pc]))
            pc = c
        sh, src = None, None
        for k, fr in enumerate(frames):
            if pc in fr:
                sh, src = fr[pc], ["Q3", "Q2", "Q4"][k]; break
        if sh is None and pc != c:
            sh = FS.concept_shares(pc, "dei", "EntityCommonStockSharesOutstanding"); src = "facts_pred"
        if not sh:
            sh, src = wa_shares(pc)
            if sh and pc == 1067983:  # Berkshire: Class A equivalents, price with BRK-A
                px = FS.raw_close("BRK-A") or px
        if sh and sh > 1e10:
            sh, src = None, None  # implausible count (same rule as mcap.py)
        if sh:
            mrows.append(dict(ticker=t, cik=pc, raw_close=px, shares=sh, source=f"{src}" + ("_pred" if pc != c else ""),
                              mcap=px * sh, added=2))
        diag.append(dict(step="mcap", ticker=t, cik_now=c, cik_2022=pc, result=src or "none", mcap=(px * sh) if sh else None))
    M = pd.DataFrame(mrows)
    D2 = pd.concat([D, M], ignore_index=True)
    D2.to_csv(ROOT / "data/mcap_2022_11_v2.csv", index=False)
    FS.say("fix2 mcap: added", len(M), "rows;", int((M.mcap >= 1e9).sum()) if len(M) else 0, ">= $1bn:",
           ", ".join(M.sort_values("mcap", ascending=False).ticker.head(30)) if len(M) else "")
    # ---- pre and post 10-Ks for $1bn+ tickers without a pre row, via the 2022 CIK
    mc = D2.drop_duplicates("ticker").set_index("ticker").mcap.to_dict()
    cik22 = D2.drop_duplicates("ticker").set_index("ticker").cik.to_dict()
    seen, rows = set(), []
    for t in tick:
        if t not in cikmap or mc.get(t, 0) < 1e9:
            continue
        c = cikmap[t]
        if c in seen:
            continue
        seen.add(c)
        if c in pre_ciks or T[(T.ticker == t) & (T.which == "pre")].shape[0]:
            continue
        pc = pred(t) or int(cik22.get(t, c))
        if pc in pre_ciks:
            continue
        nm, sub = name_of(pc)
        if sub is not None and pc != c and not same_firm(title.get(t, ""), nm, t):
            diag.append(dict(step="10k", ticker=t, cik_now=c, cik_2022=pc, name_2022=nm, result="predecessor rejected"))
            continue
        if sub is None:
            diag.append(dict(step="10k", ticker=t, cik_now=c, cik_2022=pc, result="fetch failed")); continue
        f = sub["filings"]
        forms = {f["form"][j] for j in range(len(f["form"])) if "2021-12-01" <= f["filingDate"][j] <= "2022-11-29"}
        got = []
        for which, (a, b) in FS.WINDOWS.items():
            cc = pc if which == "pre" else c  # post-release 10-K may come from the new CIK
            s2 = sub if cc == pc else FS.all_filings(cc)
            if s2 is None:
                continue
            g = s2["filings"]
            cand = [(g["filingDate"][j], g["accessionNumber"][j], g["primaryDocument"][j], g["reportDate"][j])
                    for j in range(len(g["form"])) if g["form"][j] == "10-K" and a <= g["filingDate"][j] <= b]
            if not cand:
                continue
            d, acc, doc, rep = max(cand)
            raw = FS.get(f"https://www.sec.gov/Archives/edgar/data/{cc}/{acc.replace('-', '')}/{doc}")
            if not raw:
                continue
            s = FS.text_of(raw)
            p = FS.TXT / f"{t}_{which}.txt.gz"
            if not p.exists():
                p.write_bytes(gzip.compress(s.encode()))
            low = s.lower()
            row = dict(ticker=t, cik=pc, name=nm, sic=sub.get("sic", ""), mcap_2022_11=round(mc[t]), which=which, filed=d,
                       report_date=rep, accession=acc, words=len(s.split()), ai_caps=len(re.findall(FS.AI_CAPS, s)),
                       added=2, cik_now=c)
            row.update({k: len(re.findall(v, low)) for k, v in FS.TERMS.items()})
            rows.append(row); got.append(which)
        res = "pre 10-K added" if "pre" in got else ("foreign 20-F/40-F" if forms & {"20-F", "40-F"} else
                                                    "no 10-K in window: " + ",".join(sorted(forms))[:60])
        diag.append(dict(step="10k", ticker=t, cik_now=c, cik_2022=pc, name_2022=nm, result=res, mcap=mc[t]))
    N = pd.DataFrame(rows)
    T2 = pd.concat([T, N], ignore_index=True)
    T2.to_csv(ROOT / "data/tenk_counts_v2.csv", index=False)
    G = pd.DataFrame(diag)
    G.to_csv(ROOT / "output/fix_sample2_diagnosis.csv", index=False)
    FS.say("fix2 10-K: added pre rows", int((N.which == "pre").sum()) if len(N) else 0)
    FS.say(G[G.step == "10k"].result.str.split(":").str[0].value_counts().to_string())
    FS.say("predecessor mappings used:\n" + G[(G.cik_now != G.cik_2022) & G.cik_2022.notna()]
           .drop_duplicates("ticker")[["ticker", "cik_now", "cik_2022"]].to_string())
    FS.say(G[G.step == "10k"][["ticker", "cik_2022", "name_2022", "result"]].head(60).to_string())


if __name__ == "__main__":
    main()
