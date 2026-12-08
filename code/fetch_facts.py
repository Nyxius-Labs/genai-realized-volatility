"""Quarterly and annual earnings and assets per filing, from SEC XBRL company facts (free).

For each sample CIK: us-gaap NetIncomeLoss (fallback ProfitLoss), Assets. Keeps facts keyed by accession number (the
filing that reported them), so each 10-K/10-Q gets its own period's net income (the value with the latest period end
and, for 10-Qs, a ~3-month duration; for 10-Ks a ~12-month duration) and total assets.
Writes data/filing_facts.csv (accession, cik, form, end, ni, assets, ni_prev_year).
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/fetch_facts.py
"""
import gzip, json, pathlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
CACHE = ROOT / "data/raw/companyfacts"; CACHE.mkdir(parents=True, exist_ok=True)


def get(cik):
    p = CACHE / f"{cik}.json.gz"
    if p.exists():
        return json.loads(gzip.decompress(p.read_bytes()))
    for k in range(4):
        try:
            time.sleep(0.6)
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120) as r:
                b = r.read()
            d = json.loads(b)
            keep = {t: d["facts"].get("us-gaap", {}).get(t) for t in ["NetIncomeLoss", "ProfitLoss", "Assets"]}
            p.write_bytes(gzip.compress(json.dumps(keep).encode()))
            return keep
        except urllib.error.HTTPError as e:
            if e.code == 404:
                p.write_bytes(gzip.compress(b"{}")); return {}
            time.sleep(3 + 4 * k)
        except Exception:
            time.sleep(3 + 4 * k)
    return {}


def rows(cik):
    d = get(cik)
    out = []
    ni = (d.get("NetIncomeLoss") or d.get("ProfitLoss") or {}).get("units", {}).get("USD", [])
    at = (d.get("Assets") or {}).get("units", {}).get("USD", [])
    N = pd.DataFrame(ni); A = pd.DataFrame(at)
    if N.empty:
        return out
    N = N[N.form.isin(["10-K", "10-Q"]) & N.start.notna()].copy()
    N["dur"] = (pd.to_datetime(N.end) - pd.to_datetime(N.start)).dt.days
    for acc, g in N.groupby("accn"):
        fm = g.form.iloc[0]
        g = g[(g.dur.between(80, 100)) if fm == "10-Q" else (g.dur.between(350, 380))]
        if g.empty:
            continue
        g = g.sort_values("end")
        cur = g.iloc[-1]
        prev = g[pd.to_datetime(g.end).between(pd.to_datetime(cur.end) - pd.Timedelta(days=380),
                                                 pd.to_datetime(cur.end) - pd.Timedelta(days=350))]
        a = A[(A.accn == acc) & (A.end == cur.end)].val if not A.empty else []
        out.append((acc, cik, fm, cur.end, cur.val, float(a.iloc[0]) if len(a) else None,
                    float(prev.val.iloc[-1]) if len(prev) else None))
    return out


def main():
    F = pd.read_csv(ROOT / "data/filings.csv")
    ciks = sorted(set(F.cik.astype(int)))
    print(len(ciks), "firms", flush=True)
    allr = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        for k, r in enumerate(ex.map(rows, ciks)):
            allr += r
            if k % 300 == 0:
                print(k, len(allr), flush=True)
    D = pd.DataFrame(allr, columns=["accession", "cik", "form", "end", "ni", "assets", "ni_prev_year"])
    D.to_csv(ROOT / "data/filing_facts.csv", index=False)
    print("done", len(D), flush=True)


if __name__ == "__main__":
    main()
