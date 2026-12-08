"""Event dates for the 'AI news as macro news' pilot.

- Nvidia earnings: 8-K filings with Item 2.02 from SEC submissions (CIK 1045810). Nvidia reports after the close, so the
  market's reaction day is the next trading day.
- FOMC decision days: scraped from federalreserve.gov (calendar page, plus historical pages for 2019-2020).
Writes data/events_nvda.csv and data/events_fomc.csv.
Run: python3 code/fetch_events.py
"""
import csv, json, pathlib, re, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()


def get(url, ua):
    time.sleep(0.3)
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": ua}), timeout=60).read()


def nvda():
    sub = json.loads(get("https://data.sec.gov/submissions/CIK0001045810.json", UA))
    f = sub["filings"]["recent"]
    rows = [(f["filingDate"][i], f["acceptanceDateTime"][i]) for i in range(len(f["form"]))
            if f["form"][i] == "8-K" and "2.02" in f["items"][i] and f["filingDate"][i] >= "2019-01-01"]
    with open(ROOT / "data/events_nvda.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filing_date", "accepted"]); w.writerows(sorted(rows))
    print("nvda", len(rows))


def fomc():
    ua = "Mozilla/5.0 (research-pilot)"
    pages = ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"] + \
            [f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" for y in (2019, 2020)]
    dates = set()
    for u in pages:
        try:
            s = get(u, ua).decode("utf8", "replace")
        except Exception as e:
            print("fail", u, e); continue
        # statements are linked as monetaryYYYYMMDDa.htm (press release on the decision day)
        for m in re.finditer(r"monetary(20\d\d)(\d\d)(\d\d)a\d?\.htm", s):
            dates.add(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    with open(ROOT / "data/events_fomc.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["date"]); w.writerows([[d] for d in sorted(dates) if d >= "2019-01-01"])
    print("fomc", len(dates))


if __name__ == "__main__":
    nvda(); fomc()
