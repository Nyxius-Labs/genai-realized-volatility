# Amendment, 2026-12-08: post-hoc analyses added after the BIG.AI review comments

The original plan (docs/analysis_plan.md) and the first amendment (docs/analysis_plan_amendment_2026-12-07.md) are
unchanged. This note records analyses added on 2026-12-08 in answer to a review comments on the BIG.AI@MIT extended
abstract. **All are post hoc.** Every result in the paper and the abstract, including all estimates named below as
"existing", had been seen before any of these were specified. Code: code/revision_checks.py (outputs
output/revision_checks.csv, output/revision_numbers.json); macros added to paper/numbers.tex by
code/paper_exhibits.py (function revision()).

What was added, why, and the result (workforce exposure, log volatility, per s.d. of exposure; firm-clustered s.e.
unless stated):

1. Volatility split against the equal-weighted index (review comment: idiosyncratic volatility missing; systematic
   volatility only against the S&P 500). Monthly CAPM split re-run against (a) the equal-weighted mean of sample firms
   and (b) RSP. Within SIC2, to Nov 2026: idiosyncratic vs SPY +0.4 (0.7) (already in the panel, not in the abstract);
   systematic vs SPY +2.2 (1.0) (existing); systematic vs equal-weighted sample index +0.1 (1.1); vs RSP +0.4 (1.0).
   The systematic rise appears only against the cap-weighted index.
2. Joint tests (review comment: two-way clustered joint tests may over-reject; reconcile with placebos). Firm-clustered
   Wald tests and wild-cluster restricted bootstrap (Rademacher, 1,999 draws, seed 20261208) clustered by firm and by
   month. Pre-release (6 coefficients): firm Wald p < 0.001; wild by firm p = 0.0005 (the smallest attainable);
   wild by month p = 0.0045. Post-release (8): firm Wald p = 0.08; wild by firm 0.11; wild by month 0.09. The earlier
   two-way p < 0.001 for the post-release set does not survive. A base-free test that the six pre-release coefficients
   are equal also rejects (p < 0.001): the pre-period has two dips (Jun-Nov 2020, Jun-Nov 2021), not a trend. The
   placebo DiDs (0 of 24 significant) compare 12-month averages, over which those dips largely cancel.
   Wild-bootstrap p and percentile-t intervals for the headline DiD: two years, firm clusters, interval -1.3 to 1.2;
   to 2026, SIC2 clusters (64), interval -1.9 to 2.4 (analytic: up to 2.1).
3. Gandhi et al. design (review comment: the only matched comparison). Firm + calendar-month effects only, Jan 2021 - Dec
   2024, Post = 2023 on, no controls (their controls are firm and bond fundamentals, some not on disk; their sample is bond issuers, not available here). Log volatility +2.5 (0.5);
   level +1.1 pp (0.2), 3.2% of the mean of 34.6%. With SIC2 x month and size x month effects in the same window:
   -0.2 (0.6).
4. Relative-magnitudes sensitivity (review comment: Rambachan-Roth). Average of the first four post-release half-year
   coefficients: -0.8 (0.6). Largest change between adjacent pre-release half-years: 2.2%. Simplified version:
   identified set plus 1.96 s.e., treating that largest change as known (no ARP conditional inference, so this is an
   approximation to Rambachan and Roth 2023, not their procedure). Robust upper ends: Mbar = 0: 0.4; 0.25: 1.8; 0.5:
   3.2; 1: 6.0. A rise of 2.6% is excluded only for Mbar below about 0.4; a 7% rise for Mbar below about 1.2.
5. Measurement error (review comment: attenuation under fine fixed effects). Within-SIC2 correlation of the two measures
   0.15 (0.25 overall). 2SLS with 10-K exposure x Post as instrument: within SIC2, first stage 0.14 (0.03), F = 31,
   estimate -1.6 (4.1) over two years, 1.3 (4.4) to 2026; without industry effects -2.3 (1.9) and 4.0 (2.0). The
   two-year within-SIC2 IV interval excludes 7% only narrowly (upper end 6.4) and the 2026 one does not; the instrument has its own
   pre-release trend, so the attenuation question stays open; the text now says the bound is a bound on a
   coefficient that may be attenuated by noise in the exposure measure.
6. Workforce-unmatched firms (review comment: pre-trends of unmatched firms). On all 1,678 firms, unmatched x Post within
   SIC2: +1.7 (1.9) two years, -1.0 (1.9) to 2026, but +12.3 (3.8) at the Dec 2020 placebo date: unmatched firms were
   on a different path before the release. This affects what population the bound describes, not the matched DiD.

Not done (deferred): delisted-firm count from EDGAR Form 25/15 (needs share counts and prices for firms absent from
the free price source; more than half a day); Visa / Berkshire / Coca-Cola Consolidated share counts from another
source; Fama-French industries; range-based volatility; size fixed at Nov 2022 is already the design (size quintiles
of Nov 2022 market value), so nothing to change.

Correction (same day, after rechecking the revised abstract): item 3's reason for omitting controls and item 5's
IV statement were corrected above (earlier wording said Gandhi et al. control for return volatility, and that the IV
interval could not rule out 7%; both were wrong).
