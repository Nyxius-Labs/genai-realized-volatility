"""Market value on 30 Nov 2022 with the actual (not split-adjusted) price.

Yahoo's 'close' is adjusted for later splits. The price actually traded on day t is close_t times the product of
numerator/denominator over all splits after t.
Shares: SEC dei EntityCommonStockSharesOutstanding. First the CY2022Q3 instant frame, then Q2 and Q4 (summed over share
classes per CIK). Firms missing from all three (frames drop multi-class filers such as Alphabet and Meta) get the
company-facts value: all classes reported with the same period end, the end closest to 31 Oct 2022 within 200 days.
Writes data/mcap_2022_11.csv (ticker, cik, raw_close, shares, source, mcap).
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/mcap.py
"""
import json, pathlib, time, urllib.request
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DAY = "2022-11-30"
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()


def get(url):
    for k in range(4):
        try:
            time.sleep(0.15)
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 + 3 * k)
        except Exception:
            time.sleep(2 + 3 * k)
    return None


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


def companyfacts_shares(c, tax="dei", tag="EntityCommonStockSharesOutstanding"):
    cache = RAW / "companyfacts_shares"; cache.mkdir(exist_ok=True)
    p = cache / (f"{c}.json" if tag == "EntityCommonStockSharesOutstanding" else f"{c}_{tag}.json")
    if not p.exists():
        raw = get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{c:010d}/{tax}/{tag}.json")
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
        return float(best.val)  # totals: one value (avoid adding quarter and year-to-date figures)
    same = df[(df.end == best.end) & (df.accn == best.accn)].drop_duplicates("val")
    return float(same.val.sum())


def main():
    m = json.loads(get("https://www.sec.gov/files/company_tickers.json"))
    cik = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in m.values()}
    tick = (RAW / "price_universe.txt").read_text().split()
    frames = [frame("shares_2022q3"), frame("shares_CY2022Q2I"), frame("shares_CY2022Q4I")]
    rows = []
    for t in tick:
        c = cik.get(t)
        if c is None:
            continue
        p = raw_close(t)
        if p is None:
            continue
        sh, src = None, None
        for k, fr in enumerate(frames):
            if c in fr:
                sh, src = fr[c], ["Q3", "Q2", "Q4"][k]; break
        if sh is None:
            sh = companyfacts_shares(c); src = "facts"
        if sh and sh > 1e10 and t not in ("AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "NVDA", "TSLA", "BAC", "T", "PFE", "F", "INTC", "CSCO", "WFC", "KO"):
            alt = companyfacts_shares(c, "us-gaap", "CommonStockSharesOutstanding")
            sh, src = (alt, "gaap_check") if alt else (None, None)  # implausible dei count
        if not sh:
            sh = companyfacts_shares(c, "us-gaap", "CommonStockSharesOutstanding"); src = "gaap"
        if not sh and t != "BRK-B":  # BRK reports weighted shares in Class A equivalents
            sh = companyfacts_shares(c, "us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"); src = "gaap_wa"
        if not sh:
            continue
        rows.append((t, c, p, sh, src, p * sh))
    D = pd.DataFrame(rows, columns=["ticker", "cik", "raw_close", "shares", "source", "mcap"])
    D.to_csv(ROOT / "data/mcap_2022_11.csv", index=False)
    print(len(D), "with mcap;", int((D.mcap >= 1e9).sum()), ">= $1bn;", D.source.value_counts().to_dict())
    print(D.sort_values("mcap", ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
