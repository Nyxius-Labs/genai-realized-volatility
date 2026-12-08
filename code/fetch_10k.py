"""Download 10-K filings from SEC EDGAR and count AI terms.

SEC asks automated clients to send a User-Agent with a contact e-mail. This script reads it from the file
~/.config/sec_ua (one line, e.g. "Firstname Lastname you@example.com") and never prints it.

For every stock in data/raw/price_universe.txt worth at least $1bn on 30 Nov 2022, it keeps:
  pre  = latest 10-K filed 2021-12-01 .. 2022-11-29 (before ChatGPT's release on 30 Nov 2022)
  post = latest 10-K filed 2023-12-01 .. 2024-11-29 (one year after)
It writes data/tenk_counts.csv (term counts, word totals, SIC, filing dates) and gzipped text in data/raw/10k/.
Run: python3 code/fetch_10k.py     (one to two hours; safe to rerun, it resumes)
"""
import csv, gzip, html, json, pathlib, re, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TXT = RAW / "10k"; TXT.mkdir(parents=True, exist_ok=True)
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
if "@" not in UA:
    sys.exit("~/.config/sec_ua must hold 'Name email'")
WINDOWS = {"pre": ("2021-12-01", "2022-11-29"), "post": ("2023-12-01", "2024-11-29")}
MIN_MCAP = 1e9

# Term list fixed before any outcome was computed.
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
}
AI_CAPS = r"\bAI\b"  # counted case-sensitively and kept separate, because of false positives


def get(url, tries=4):
    for k in range(tries):
        try:
            time.sleep(0.6)
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 + 5 * k)
        except Exception:
            time.sleep(3 + 5 * k)
    return None


def text_of(raw):
    s = raw.decode("utf8", "replace")
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", s)
    s = html.unescape(re.sub(r"(?s)<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s)


def close_on(t, day="2022-11-30"):
    try:
        r = json.loads((RAW / "daily" / f"{t}.json").read_text())["chart"]["result"][0]
        ts, c = r["timestamp"], r["indicators"]["quote"][0]["close"]
    except Exception:
        return None
    best = None
    for x, y in zip(ts, c):
        if y is not None and time.strftime("%Y-%m-%d", time.gmtime(x)) <= day:
            best = y
    return best


def main():
    tick = (RAW / "price_universe.txt").read_text().split()
    m = json.loads(get("https://www.sec.gov/files/company_tickers.json"))
    cik = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in m.values()}
    import pandas as pd
    mc = pd.read_csv(ROOT / "data/mcap_2022_11.csv").set_index("ticker").mcap.to_dict()
    out = ROOT / "data/tenk_counts.csv"
    done = set()
    if out.exists():
        done = {r["ticker"] for r in csv.DictReader(open(out))}
    cols = ["ticker", "cik", "name", "sic", "mcap_2022_11", "which", "filed", "report_date", "accession", "words",
            "ai_caps"] + list(TERMS)
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols)
    if not done:
        w.writeheader()
    todo, seen_cik = [], set()
    for t in tick:
        if t in done or t not in cik or cik[t] in seen_cik:
            continue
        c = cik[t]
        if mc.get(t, 0) < MIN_MCAP:
            continue
        seen_cik.add(c)
        todo.append((t, c, mc[t]))
    print(len(todo), "firms to fetch", flush=True)

    def one(job):
        t, c, px = job
        sub = get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
        if not sub:
            return []
        sub = json.loads(sub)
        f = sub["filings"]["recent"]
        out_rows = []
        for which, (a, b) in WINDOWS.items():
            rows = [(f["filingDate"][i], f["accessionNumber"][i], f["primaryDocument"][i], f["reportDate"][i])
                    for i in range(len(f["form"])) if f["form"][i] == "10-K" and a <= f["filingDate"][i] <= b]
            if not rows:
                continue
            d, acc, doc, rep = max(rows)
            raw = get(f"https://www.sec.gov/Archives/edgar/data/{c}/{acc.replace('-', '')}/{doc}")
            if not raw:
                continue
            s = text_of(raw)
            (TXT / f"{t}_{which}.txt.gz").write_bytes(gzip.compress(s.encode()))
            low = s.lower()
            row = dict(ticker=t, cik=c, name=sub.get("name", ""), sic=sub.get("sic", ""),
                       mcap_2022_11=round(px), which=which, filed=d, report_date=rep, accession=acc,
                       words=len(s.split()), ai_caps=len(re.findall(AI_CAPS, s)))
            row.update({k: len(re.findall(v, low)) for k, v in TERMS.items()})
            out_rows.append(row)
        return out_rows

    from concurrent.futures import ThreadPoolExecutor
    n = 0
    with ThreadPoolExecutor(max_workers=5) as ex:
        for rows in ex.map(one, todo):
            for row in rows:
                w.writerow(row)
            fh.flush()
            n += 1
            if n % 100 == 0:
                print(n, flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
