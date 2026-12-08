"""Repair the firm sample (rigor audit, 2026-12-07).

Two bugs dropped large firms from the original sample:
1. fetch_10k.py looked for the pre-ChatGPT 10-K only in submissions["filings"]["recent"], which holds about the last
   1,000 filings. For frequent filers (Alphabet, Walmart, Salesforce, Netflix, ...) "recent" starts in 2023, so the
   Dec 2021 - Nov 2022 10-K was never found and the firm was dropped silently. Some submissions requests also failed
   (JPMorgan, Meta, Bank of America, ...) and were skipped without a retry.
2. mcap.py cached failed share-count requests as empty files and skipped tickers it could not map, so some large firms
   (Exxon, Visa, Berkshire, ...) never got a market value.

This script keeps every row the original pipeline produced and adds what was missed:
- market values for universe tickers without one (same rules as mcap.py: SEC frames, then company concept);
- the pre and post 10-Ks for every $1bn+ CIK without a pre row, searching the full filing history (recent + older pages).
It writes data/mcap_2022_11_v2.csv and data/tenk_counts_v2.csv; the originals are left untouched.
Needs network access to SEC EDGAR with a declared User-Agent: SEC_UA='Name email'.
Run: SEC_UA="$(cat ~/.config/sec_ua)" PYTHONPATH=~/economics/pilots/.pylib python3 code/fix_sample.py
"""
import gzip, json, os, pathlib, re, sys, time, urllib.request, urllib.error
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
UA = os.environ.get("SEC_UA", "")
if "@" not in UA:
    sys.exit("Set SEC_UA to 'Name email' (SEC fair-access policy requires a declared User-Agent).")
sys.path.insert(0, str(ROOT / "code"))
SUBS = RAW / "submissions_full"; SUBS.mkdir(exist_ok=True)
CC = RAW / "companyfacts_shares_v2"; CC.mkdir(exist_ok=True)
TXT = RAW / "10k"
WINDOWS = {"pre": ("2021-12-01", "2022-11-29"), "post": ("2023-12-01", "2024-11-29")}
TERMS = {
    "artificial_intelligence": r"artificial[\s-]+intelligence",
    "machine_learning": r"machine[\s-]+learning",
    "deep_learning": r"deep[\s-]+learning",
    "neural_network": r"neural[\s-]+networks?",
    "nlp": r"natural[\s-]+language[\s-]+processing",
    "computer_vision": r"computer[\s-]+vision",
    "llm": r"large[\s-]+language[\s-]+models?",
    "generative_ai": r"generative[\s-]+(?:ai|artificial[\s-]+intelligence)|\bgen[\s-]?ai\b",
    "chatgpt": r"chatgpt|\bgpt-[345]",
}  # identical to fetch_10k.py
AI_CAPS = r"\bAI\b"
LOG = open(ROOT / "output/fix_sample.log", "a")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def get(url, tries=5):
    for k in range(tries):
        try:
            time.sleep(0.13)
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            time.sleep(2 + 4 * k)
        except Exception:
            time.sleep(2 + 4 * k)
    return None  # failure (not cached)


def text_of(raw):  # identical to fetch_10k.py
    import html
    s = raw.decode("utf8", "replace")
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", s)
    s = html.unescape(re.sub(r"(?s)<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s)


def concept_shares(c, tax, tag):
    p = CC / f"{c}_{tax}_{tag}.json"
    if not p.exists():
        raw = get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{c:010d}/{tax}/{tag}.json")
        if raw is None:
            return None
        p.write_bytes(raw or b"{}")
    try:
        u = json.loads(p.read_text())["units"]["shares"]
    except Exception:
        return None
    df = pd.DataFrame(u)
    if df.empty:
        return None
    df["end"] = pd.to_datetime(df["end"])
    df["gap"] = (df.end - pd.Timestamp("2022-10-31")).abs().dt.days
    df = df[df.gap <= 200]
    if df.empty:
        return None
    best = df.sort_values(["gap", "filed"]).iloc[0]
    if tag != "EntityCommonStockSharesOutstanding":
        return float(best.val)
    same = df[(df.end == best.end) & (df.accn == best.accn)].drop_duplicates("val")
    return float(same.val.sum())


DAY = "2022-11-30"


# copied from mcap.py (offline helpers)
def raw_close(t, day=DAY):
    try:
        r = json.loads((RAW / "daily" / f"{t}.json").read_text())["chart"]["result"][0]
    except Exception:
        return None
    if "timestamp" not in r:
        return None
    ts, c = r["timestamp"], r["indicators"]["quote"][0]["close"]
    best, bts = None, None
    for x, y in zip(ts, c):
        if y is not None and time.strftime("%Y-%m-%d", time.gmtime(x)) <= day:
            best, bts = y, x
    if best is None:
        return None
    for s in r.get("events", {}).get("splits", {}).values():
        if s["date"] > bts and s.get("denominator"):
            best *= s["numerator"] / s["denominator"]
    return best


def frame(name):
    out = {}
    for d in json.loads((RAW / f"{name}.json").read_text())["data"]:
        out[d["cik"]] = out.get(d["cik"], 0) + d["val"]
    return out


def fix_mcap(cikmap, tick):
    old = pd.read_csv(ROOT / "data/mcap_2022_11.csv", keep_default_na=False, na_values=[""])
    have = set(old.ticker)
    frames = [frame("shares_2022q3"), frame("shares_CY2022Q2I"), frame("shares_CY2022Q4I")]
    rows = []
    miss = [t for t in tick if t not in have and t in cikmap]
    say("mcap: universe", len(tick), "with row", len(have), "missing with CIK", len(miss))
    for i, t in enumerate(miss):
        c = cikmap[t]; p = raw_close(t)
        if p is None:
            continue
        sh, src = None, None
        for k, fr in enumerate(frames):
            if c in fr:
                sh, src = fr[c], ["Q3", "Q2", "Q4"][k]; break
        if p * (sh or 0) < 1e9 and sh is not None:
            rows.append((t, c, p, sh, src, p * sh)); continue
        if sh is None:
            sh, src = concept_shares(c, "dei", "EntityCommonStockSharesOutstanding"), "facts"
        if not sh:
            sh, src = concept_shares(c, "us-gaap", "CommonStockSharesOutstanding"), "gaap"
        if not sh and t != "BRK-B":
            sh, src = concept_shares(c, "us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"), "gaap_wa"
        if sh:
            rows.append((t, c, p, sh, src, p * sh))
        if i % 200 == 0:
            say("  mcap", i, "of", len(miss))
    new = pd.DataFrame(rows, columns=old.columns)
    D = pd.concat([old.assign(added=0), new.assign(added=1)], ignore_index=True)
    D.to_csv(ROOT / "data/mcap_2022_11_v2.csv", index=False)
    say("mcap: added", len(new), "rows;", int((new.mcap >= 1e9).sum()), ">= $1bn:",
        ", ".join(new.sort_values("mcap", ascending=False).ticker.head(25)))
    return D


def all_filings(c):
    p = SUBS / f"{c}.json"
    if p.exists():
        return json.loads(p.read_text())
    raw = get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
    if not raw:
        return None
    sub = json.loads(raw)
    f = sub["filings"]["recent"]
    keep = {k: list(f[k]) for k in ["form", "filingDate", "accessionNumber", "primaryDocument", "reportDate"]}
    for page in sub["filings"].get("files", []):
        if page.get("filingTo", "9999") < "2021-06-01":
            continue
        r2 = get(f"https://data.sec.gov/submissions/{page['name']}")
        if not r2:
            return None
        g = json.loads(r2)
        for k in keep:
            keep[k] += list(g[k])
    out = dict(name=sub.get("name", ""), sic=sub.get("sic", ""), filings=keep)
    p.write_text(json.dumps(out))
    return out


def fix_tenk(D, cikmap, tick):
    old = pd.read_csv(ROOT / "data/tenk_counts.csv", dtype={"sic": str}, keep_default_na=False, na_values=[""])
    pre_ciks = set(old[old.which == "pre"].cik)
    mc = D.drop_duplicates("ticker").set_index("ticker").mcap.to_dict()
    todo, seen = [], set()
    for t in tick:  # same order and CIK de-duplication as fetch_10k.py
        if t not in cikmap or cikmap[t] in seen or mc.get(t, 0) < 1e9:
            continue
        seen.add(cikmap[t])
        if cikmap[t] not in pre_ciks:
            todo.append((t, cikmap[t], mc[t]))
    say("10-K: $1bn+ CIKs", len(seen), "with pre row", len(seen & pre_ciks), "to repair", len(todo))
    rows, fails = [], []
    for i, (t, c, px) in enumerate(todo):
        sub = all_filings(c)
        if sub is None:
            fails.append(t); continue
        f = sub["filings"]
        for which, (a, b) in WINDOWS.items():
            cand = [(f["filingDate"][j], f["accessionNumber"][j], f["primaryDocument"][j], f["reportDate"][j])
                    for j in range(len(f["form"])) if f["form"][j] == "10-K" and a <= f["filingDate"][j] <= b]
            if not cand:
                continue
            d, acc, doc, rep = max(cand)
            prev = old[(old.cik == c) & (old.which == which)]
            if len(prev):  # keep the original row (e.g. a post row already found)
                rows.append(prev.iloc[0].to_dict()); continue
            raw = get(f"https://www.sec.gov/Archives/edgar/data/{c}/{acc.replace('-', '')}/{doc}")
            if not raw:
                fails.append(f"{t}:{which}"); continue
            s = text_of(raw)
            p = TXT / f"{t}_{which}.txt.gz"
            if not p.exists():
                p.write_bytes(gzip.compress(s.encode()))
            low = s.lower()
            row = dict(ticker=t, cik=c, name=sub["name"], sic=sub["sic"], mcap_2022_11=round(px), which=which, filed=d,
                       report_date=rep, accession=acc, words=len(s.split()), ai_caps=len(re.findall(AI_CAPS, s)))
            row.update({k: len(re.findall(v, low)) for k, v in TERMS.items()})
            rows.append(row)
        if i % 25 == 0:
            say("  10-K", i, "of", len(todo))
    new = pd.DataFrame(rows)
    keep_old = old[~old.cik.isin(new.cik.unique())] if len(new) else old
    T = pd.concat([keep_old.assign(added=0), new.assign(added=1)], ignore_index=True)
    T.to_csv(ROOT / "data/tenk_counts_v2.csv", index=False)
    say("10-K: added pre rows", int(((new.which == "pre")).sum()) if len(new) else 0, "; failures", len(fails), fails[:40])


def main():
    p = RAW / "company_tickers_2026-12-07.json"
    if not p.exists():
        p.write_bytes(get("https://www.sec.gov/files/company_tickers.json"))
    m = json.loads(p.read_text())
    cikmap = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in m.values()}
    tick = (RAW / "price_universe.txt").read_text().split()
    D = fix_mcap(cikmap, tick)
    fix_tenk(D, cikmap, tick)


if __name__ == "__main__":
    main()
