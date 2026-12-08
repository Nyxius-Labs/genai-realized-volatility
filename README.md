# Generative AI and the realized risk of exposed stocks

Code, outputs and papers for Brandon Yee and Jacob Crainic, "Generative AI and the Realized Risk of Exposed Stocks" (Nyx(ius) Labs).

After ChatGPT's release, option prices implied that stocks of firms with workforces exposed to generative AI would get riskier. We check that against realized volatility for 1,289 US firms worth at least $1 billion in November 2022, through November 2026.

## Main results

- In a design matched to the options study (firm and month effects, 2021 to 2024), realized volatility rose 1.1 points per standard deviation of exposure, 3.2% of its mean, against 2.1 points and 7% implied. This comparison is post hoc and the two samples differ, so the ratio of roughly one half (0.36 to 0.52 depending on the measure) is rough. There is no option data in this repository.
- Within two-digit industries no rise is detected: 0.0% (95% interval -1.3% to 1.2%) over the first two years and 0.3% (-1.1% to 1.6%) through 2026.
- Pre-release coefficients are jointly non-zero, so the inference rests on a relative-magnitudes check (Rambachan and Roth): a 7% rise in the two-year average is excluded (upper 97.5% bound) only if post-release departures from parallel trends stay below 1.2 times the largest pre-release swing, and a 2.6% rise only below 0.4 times. The check is simplified and post hoc.
- Systematic volatility rose against the cap-weighted S&P 500 but not against an equal-weighted index; the S&P 500 result is consistent with a change in the index (no formal test; the equal-weighted index is built from the sample firms). Idiosyncratic volatility is flat within industries.

The bound describes the typical matched, mid-sized firm. It does not cover the largest firms, differences between industries, foreign filers, three multi-class firms or firms delisted by 2026. See the paper for the full list of limits.

## Layout

| Path | Contents |
|---|---|
| `abstract/` | The three-page extended abstract (`main.pdf`) with its figure data |
| `paper/` | The full paper (`main.tex`, `main.pdf`); `numbers.tex` holds every number the text cites, written by `code/paper_exhibits.py` |
| `code/` | Panel builder, SEC fetchers, sample repair, analysis, checks, and the script that writes the paper's numbers, tables and figures |
| `output/` | Estimates written by the code (CSV, JSON, LaTeX macros), so the paper's numbers can be checked without the raw data |
| `docs/` | Analysis plan, filing-text plans, and dated amendments |
| `figures/` | Figures used in the text |

## Pre-specification

`docs/analysis_plan.md` was written on 2026-12-04 before any regression was run, in a local git repository (commit 292ccec). It was not filed with an outside registry, and the git history is not published here, so the timestamp cannot be verified from this repository. The workforce-exposure measure, most robustness checks and everything marked post hoc were added after results were seen. `docs/analysis_plan_amendment_2026-12-07.md` and `docs/amendment_2026-12-08_additions.md` record every departure and addition, and the original plan is unchanged. `docs/plan_lazy_prices.md` and `docs/plan_obfuscation.md` were committed together with their results, so they carry no pre-specification claim. They refer to scoop-check notes that are not published.

## Reproducing

The raw data are not redistributed. Estimates in `output/` and numbers in `paper/numbers.tex` come from the code below.

1. Python 3.13 with numpy, pandas and scipy (no pinned versions; `rdata` only for `convert_gvkey_cik.py`).
2. Prices: `code/fetch_prices.py` downloads daily prices from Yahoo Finance's unofficial chart endpoint. Yahoo's terms do not allow redistribution, and a refetch will not match the original pull exactly.
3. SEC filings: `code/fetch_10k.py`, `fix_sample.py`, `fix_sample2.py`, `fetch_docs.py`, `fetch_facts.py` and `fetch_filings.py` need a declared User-Agent in `~/.config/sec_ua` (one line, name and e-mail), as the SEC's fair-access policy requires. Fetching the 10-Ks takes hours.
4. Workforce exposure: download the firm-level scores from Eisfeldt, Schubert, Zhang and Taska, "Generative AI and Firm Values" (Journal of Finance, 2026), and save as `data/raw/genaiexp_estz_firmscores.csv` (keyed by GVKEY). The GVKEY-CIK link table comes from the `farr` R package (`code/convert_gvkey_cik.py`).
5. Fama-French daily factors from Kenneth French's data library, and index constituents as in `code/build_panel.py`.
6. Run order: `build_panel.py`, `fetch_10k.py`, `mcap.py`, `fix_sample.py`, `fix_sample2.py`, `analysis.py`, `pilot_workforce.py`, `pilot_beta.py`, `build_aibeta.py`, `pilot_talk.py`, `lazy_prices.py`, `obfuscation.py`, `robustness_checks.py`, `revision_checks.py`, `paper_exhibits.py`. There is no single entry point.

`code/paper_exhibits.py` rebuilds `paper/numbers.tex`, the tables and the figures from the files in `output/`. It also imports the analysis modules, which read `data/`.

Scripts named `pilot_*` are exploratory scripts that the paper's checks build on; they carry no pre-specification claim.

## Compiling

`tectonic main.tex` in `paper/` or `abstract/`. The abstract compiles to exactly three pages under XeTeX (tectonic) and runs longer under pdfLaTeX.

## Status

Working paper, December 2026. Numbers were rechecked against the outputs in this repository before release; errors are possible and reports are welcome.
