"""Filing histories (2018-2026) for every sample firm from SEC submissions JSON, including older pages.

Keeps 10-K, 10-Q (and amendments flagged) and 8-K. For each filing: form, filing date, acceptance time, report date,
accession, primary document, size in bytes, 8-K items.
Writes data/filings.csv. Reads the SEC contact User-Agent from ~/.config/sec_ua.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/fetch_filings.py
"""
import csv, json, pathlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
CACHE = ROOT / "data/raw/submissions"; CACHE.mkdir(parents=True, exist_ok=True)
KEEP = {"10-K", "10-Q", "8-K", "10-K/A", "10-Q/A"}


def get(url, p):
    if p.exists():
        return json.loads(p.read_text())
    for k in range(4):
        try:
            time.sleep(0.6)
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                b = r.read(); p.write_bytes(b); return json.loads(b)
        except Exception:
            time.sleep(3 + 4 * k)
    return None


def rows_of(block, cik):
    out = []
    for i in range(len(block["form"])):
        fm = block["form"][i]
        if fm not in KEEP or block["filingDate"][i] < "2018-01-01":
            continue
        out.append([cik, fm, block["filingDate"][i], block["acceptanceDateTime"][i], block["reportDate"][i],
                    block["accessionNumber"][i], block["primaryDocument"][i], block["size"][i], block["items"][i]])
    return out


def one(cik):
    s = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", CACHE / f"{cik}.json")
    if not s:
        return []
    rows = rows_of(s["filings"]["recent"], cik)
    for f in s["filings"].get("files", []):
        if f.get("filingTo", "") < "2018-01-01":
            continue
        b = get(f"https://data.sec.gov/submissions/{f['name']}", CACHE / f["name"])
        if b:
            rows += rows_of(b, cik)
    return rows


def main():
    t = pd.read_csv(ROOT / "data/tenk_counts.csv")
    ciks = sorted(set(t.cik.astype(int)))
    print(len(ciks), "firms", flush=True)
    with open(ROOT / "data/filings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cik", "form", "filing_date", "accepted", "report_date", "accession", "doc", "size", "items"])
        with ThreadPoolExecutor(max_workers=5) as ex:
            for k, rows in enumerate(ex.map(one, ciks)):
                w.writerows(rows)
                if k % 200 == 0:
                    print(k, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
