"""Probe SEC full-text search (efts) once and print the structure of a hit."""
import json, pathlib, urllib.parse, urllib.request

UA = (pathlib.Path.home() / ".config/sec_ua").read_text().strip()
import sys
a, b, frm = sys.argv[1], sys.argv[2], sys.argv[3]
q = urllib.parse.urlencode({"q": '"generative AI"', "forms": "10-K,10-Q,8-K", "startdt": a, "enddt": b, "from": frm})
req = urllib.request.Request("https://efts.sec.gov/LATEST/search-index?" + q, headers={"User-Agent": UA})
r = json.loads(urllib.request.urlopen(req, timeout=60).read())
print(list(r.keys()))
h = r["hits"]
print(h["total"])
print(json.dumps(h["hits"][0], indent=0)[:1500])
