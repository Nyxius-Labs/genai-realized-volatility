# Amendment to docs/analysis_plan.md (written 2026-12-07, during a revision)

The original plan is unchanged. This note records where the executed analysis departs from it, why, and what had been
seen when each change was made. All results named here had already been seen when this note was written.

1. Sample rule not met. The plan requires every common stock worth at least $1bn on 30 Nov 2022 with a 10-K filed
   1 Dec 2021 - 29 Nov 2022. code/fetch_10k.py looked for the 10-K only in the "recent" block of each firm's SEC
   submissions (about the last 1,000 filings) and skipped failed requests without retrying. Frequent filers whose
   "recent" block starts after Nov 2022 (Alphabet, Walmart, Salesforce, Netflix, ...) and some firms whose request
   failed (JPMorgan, Meta, Bank of America, ...) were dropped. 242 of 1,856 $1bn+ registrants have no pre-period 10-K
   row; some are foreign filers that the rule excludes anyway; at least 51 are truncated US 10-K filers.
   code/fix_sample.py repairs this but needs SEC access with a declared User-Agent; it has not been run.
   code/coverage_check.py adds back the 25 dropped firms that can be placed offline in the workforce sample: the main
   workforce estimate is unchanged (0.0%, s.e. 0.7).
2. Standard errors. The plan names firm clustering, also by SIC2. The paper adds two-way (firm and month) clustering,
   because placebo dates showed that firm clustering understates uncertainty for the 10-K measure.
3. Secondary regressors. The any-mention dummy is reported in the appendix (total vol -0.5%, s.e. 1.7; beta 0.049,
   s.e. 0.022).
4. Named days. All four planned AI news days are now reported (earlier drafts reported two).
5. Stress test. Reported as planned, plus a version with the pre-period starting Dec 2020, because the planned estimate
   on |SPY| comes from the COVID months.
6. Additions not in the plan (all seen before being added): workforce exposure (Eisfeldt et al.), betas on RSP, the
   equal-weighted sample and the Fama-French market and their differences, AI-talk event study, rewriting test,
   industry-grain checks, exposure quintiles, linear-trend version, alternative event dates, placebo-date scatter.
7. Filing plans: docs/plan_lazy_prices.md and plan_obfuscation.md were committed together with their results, so the
   "written before outcomes" claim cannot be verified from git; docs/plan_filings.md was committed with its code on
   4 Dec 2026 and first run on 7 Dec 2026. Not reported: lazy-prices CAPM alphas (printed by the code), filing-length split
   by size, filing-speed continuation slopes, earnings-day placebo and split by form (the main placebo fails). The lazy-prices FF5 alphas and
   firm-level check were not run. The filing-speed test was first run in a later pass; its earnings-window filter had a
   sign error (dropped [-1, +3] days instead of [-3, +1]) that was fixed before the reported run.
8. Sample repair (later on 7 Dec 2026). The plan's sample rule ($1bn+ on 30 Nov 2022 with a 10-K filed Dec 2021 - Nov
   2022) is unchanged; its implementation is corrected. code/fix_sample.py searches each firm's full SEC filing history
   and retries failed requests; code/fix_sample2.py uses the 2022 CIK for firms that later moved to a new CIK and the
   weighted-average share count for multi-class firms. analysis.firms() reads data/tenk_counts_v2.csv and
   data/mcap_2022_11_v2.csv (64 firms added, among them GOOG, XOM, WMT, JPM, META). Still out: foreign 20-F/40-F
   filers (by design), firms with no 10-K in the window, tickers whose current CIK belongs to a different 2022 firm, and
   Visa, Berkshire Hathaway and Coca-Cola Consolidated (no total share count in SEC structured data). The filing-text
   tests stay on the original 1,615 firms because their 10-Q/8-K texts exist only for them. Headline unchanged:
   10-K -0.2 (0.7), workforce 0.0 (0.6) per s.d. within SIC2.
