"""Convert farr's gvkey_ciks.rda (CRAN package farr, MIT) to data/gvkey_cik.csv.
Run: PYTHONPATH=<dir with rdata>:~/economics/pilots/.pylib python3 code/convert_gvkey_cik.py PATH/TO/gvkey_ciks.rda
"""
import pathlib, sys
import rdata

ROOT = pathlib.Path(__file__).resolve().parents[1]
d = rdata.read_rda(sys.argv[1])
df = d["gvkey_ciks"]
print(df.shape, list(df.columns)); print(df.head())
df.to_csv(ROOT / "data/gvkey_cik.csv", index=False)
