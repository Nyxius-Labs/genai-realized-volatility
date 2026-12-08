"""Download daily prices (2019-01-01 to 2026-12-01) from Yahoo Finance's public chart endpoint.

Universe: common stocks currently listed on NYSE, NYSE American or Nasdaq (Nasdaq Trader symbol directories),
plus SPY, ^VIX and sector ETFs. Writes data/raw/daily/<TICKER>.json. Safe to rerun: skips files already present.
Run: python3 code/fetch_prices.py
"""
import json, pathlib, re, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = RAW / "daily"; OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research-pilot/0.1)"}
P1, P2 = 1546300800, 1764547200  # 2019-01-01, 2025-12-01 placeholder overwritten below
P2 = 1796083200  # 2026-12-01
BENCH = ["SPY", "^VIX", "QQQ", "IWM", "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
BAD = re.compile(r"(?i)\bwarrants?\b|\brights?\b|\bunits?\b|preferred|depositary|\bADS\b|\bADR\b|\bnotes\b|debenture|%|\bETN\b|\bfund\b")


def universe():
    tick = []
    for line in (RAW / "nasdaqlisted.txt").read_text().splitlines()[1:]:
        f = line.split("|")
        if len(f) < 8 or f[3] != "N" or f[6] != "N" or BAD.search(f[1]):
            continue
        tick.append(f[0])
    for line in (RAW / "otherlisted.txt").read_text().splitlines()[1:]:
        f = line.split("|")
        if len(f) < 8 or f[2] not in ("N", "A") or f[4] != "N" or f[6] != "N" or BAD.search(f[1]):
            continue
        if "Common" not in f[1] and "Class" not in f[1] and "Ordinary" not in f[1] and "Inc" not in f[1]:
            continue
        tick.append(f[0])
    tick = sorted({t.replace(".", "-") for t in tick if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", t)})
    return tick


def get(t):
    p = OUT / f"{t}.json"
    if p.exists():
        return
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(t)}"
           f"?period1={P1}&period2={P2}&interval=1d&events=div%2Csplit")
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                p.write_bytes(r.read()); time.sleep(0.25); return
        except urllib.error.HTTPError as e:
            if e.code == 404:
                p.write_text("{}"); return
            time.sleep(2 + 4 * k)
        except Exception:
            time.sleep(2 + 4 * k)
    print("FAILED", t, flush=True)


if __name__ == "__main__":
    u = universe()
    (RAW / "price_universe.txt").write_text("\n".join(u))
    print(len(u), "tickers", flush=True)
    for i, t in enumerate(BENCH + u):
        get(t)
        if i % 250 == 0:
            print(i, t, flush=True)
    (RAW / "PRICES_DOWNLOADED_AT.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
