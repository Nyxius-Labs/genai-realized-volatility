"""Print Google Drive file ids and readable text near 'firm' from a saved Google Sites page.
Usage: python3 code/find_links.py FILE"""
import re, sys, html

s = open(sys.argv[1], encoding="utf8", errors="replace").read()
s2 = s.replace("\\/", "/").replace("\\u003d", "=").replace("\\u0026", "&")
ids = set(re.findall(r"file/d/([A-Za-z0-9_-]{20,})", s2)) | set(re.findall(r"[?&]id=([A-Za-z0-9_-]{20,})", s2))
for i in sorted(ids):
    print("id", i)
t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<script.*?</script>", " ", s))))
for m in re.finditer(r"(?i)firm[- ]level|exposure|generative", t):
    print("...", t[max(0, m.start() - 200): m.end() + 200])
