"""List every 10-K, 10-Q and 8-K (with exhibits) that mentions generative-AI terms, Jan 2022 to Nov 2026, from SEC
full-text search. Used to date each firm's first generative-AI mention.

Reads the SEC contact User-Agent from ~/.config/sec_ua. Writes data/efts_hits.csv (one row per hit document).
Run: python3 code/fetch_efts.py     (resumes by skipping windows already saved)
"""
import csv, datetime as dt, json, pathlib, time, urllib.parse, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
TERMS = ['"generative AI"', '"generative artificial intelligence"', '"large language model"', '"large language models"',
         'ChatGPT', 'GenAI']
FORMS = "10-K,10-Q,8-K"
OUT = ROOT / "data/efts_hits.csv"
DONE = ROOT / "data/efts_done.txt"


def get(params):
    url = "https://efts.sec.gov/LATEST/search-index?" + urllib.parse.urlencode(params)
    for k in range(5):
        try:
            time.sleep(0.2)
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(3 + 5 * k)
    return None


def windows(a, b, days):
    d = a
    while d <= b:
        e = min(d + dt.timedelta(days=days - 1), b)
        yield d, e
        d = e + dt.timedelta(days=1)


def run_window(term, a, b, w):
    p = {"q": term, "forms": FORMS, "startdt": a.isoformat(), "enddt": b.isoformat()}
    r = get(p)
    if r is None:
        print("FAILED", term, a, flush=True); return False
    tot = r["hits"]["total"]["value"]
    if tot >= 9900 and (b - a).days > 0:  # too many for paging: split
        mid = a + (b - a) // 2
        return run_window(term, a, mid, w) and run_window(term, mid + dt.timedelta(days=1), b, w)
    n = 0
    while True:
        for h in r["hits"]["hits"]:
            s = h["_source"]
            for c in s.get("ciks", []):
                w.writerow([term, int(c), s.get("file_date"), s.get("form"), s.get("root_forms", [""])[0], s.get("adsh"),
                            h["_id"].split(":")[-1], ";".join(s.get("sics", []))])
            n += 1
        if n >= tot or not r["hits"]["hits"]:
            return True
        p["from"] = n
        r = get(p)
        if r is None:
            print("FAILED page", term, a, n, flush=True); return False


def main():
    done = set(DONE.read_text().split("\n")) if DONE.exists() else set()
    new = not OUT.exists()
    fh = open(OUT, "a", newline=""); w = csv.writer(fh)
    if new:
        w.writerow(["term", "cik", "file_date", "form", "root_form", "adsh", "doc", "sic"])
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    class Locked:
        def writerow(self, row):
            with lock:
                w.writerow(row)

    lw = Locked()

    def one(job):
        term, a, b = job
        if run_window(term, a, b, lw):
            with lock:
                fh.flush()
                with open(DONE, "a") as d:
                    d.write(f"{term}|{a}\n")

    jobs = [(t, a, b) for t in TERMS for a, b in windows(dt.date(2022, 1, 1), dt.date(2026, 11, 30), 14)
            if f"{t}|{a}" not in done]
    print(len(jobs), "windows to fetch", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, jobs))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
