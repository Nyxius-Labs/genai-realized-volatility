"""Word counts of the main document of each original 10-K (and optionally 10-Q) filed 2018-01..2026-10 by sample firms.

Stores gzipped JSON {word: count} per accession in data/raw/wordcounts/. Text: HTML tags and entities removed,
lowercase, letter-only tokens of length >= 2. Resumable.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/fetch_docs.py [10-K|10-Q|both]
"""
import gzip, html, json, pathlib, re, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
OUT = ROOT / "data/raw/wordcounts2"; OUT.mkdir(parents=True, exist_ok=True)
HIDDEN = re.compile(r"(?is)<ix:header>.*?</ix:header>|<div[^>]*display:\s*none[^>]*>.*?</div>")
TAG = re.compile(r"(?is)<(script|style).*?</\1>|<[^>]+>")
TOK = re.compile(r"[a-z]{2,}")


def get(url):
    for k in range(4):
        try:
            time.sleep(0.55)
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120) as r:
                return r.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 + 5 * k)
        except Exception:
            time.sleep(3 + 5 * k)
    return None


def one(row):
    cik, acc, doc = row
    p = OUT / f"{acc}.json.gz"
    if p.exists():
        return 1
    txt = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}")
    if txt is None:
        return 0
    t = html.unescape(TAG.sub(" ", HIDDEN.sub(" ", txt))).lower()  # inline XBRL hidden header removed first
    c = Counter(TOK.findall(t))
    p.write_bytes(gzip.compress(json.dumps(c).encode()))
    return 1


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "10-K"
    forms = ["10-K", "10-Q"] if which == "both" else [which]
    F = pd.read_csv(ROOT / "data/filings.csv").drop_duplicates("accession")
    F = F[F.form.isin(forms) & (F.filing_date >= "2018-01-01") & (F.filing_date <= "2026-10-31") & F.doc.notna()]
    rows = list(F[["cik", "accession", "doc"]].itertuples(index=False, name=None))
    print(len(rows), "documents", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for k, ok in enumerate(ex.map(one, rows)):
            done += ok
            if k % 500 == 0:
                print(k, done, flush=True)
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
