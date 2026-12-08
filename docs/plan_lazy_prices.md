# Plan: did "lazy prices" fade after ChatGPT? (written 2026-12-04, before outcomes)

Scoop check (docs/scoop_investor_ai_2026-12-04.md): faster pricing of complex filings after ChatGPT is taken (Ma 2026;
Wang 2026; Stanco and Chung 2025). No paper tests the Cohen, Malloy and Nguyen (2020) "lazy prices" effect before vs
after ChatGPT. Changes in filing text are exactly what an LLM can flag in seconds (a "compare with last year" prompt).

Similarity: for each original 10-K and 10-Q filed 2018-01 to 2026-10 by sample firms, the main document's words
(lowercase, letters only, HTML stripped). Cosine similarity of term counts with the same firm's same form filed
roughly a year earlier (330-400 days; for 10-Qs the same fiscal quarter by that rule).
Also: the risk-factor section alone is not attempted (parsing cost); noted as a limitation.

Portfolios (CMN design): at each month-end, take each firm's most recent similarity from a filing in the past 3 months.
Sort into quintiles within the month. Long Q5 (most similar, "non-changers"), short Q1 ("changers"). Equal-weight
and value-weight (mcap Nov 2022, a fixed weight). Return in the next month.
Alphas: CAPM and FF3 (Ken French daily factors summed to months) and Fama-French 5 if available.
Main test: alpha of long-short in 2019-01..2022-11 vs 2022-12..2026-11; difference with HAC (6 lags) SE.
Firm-level check: next-month return on similarity quintile x Post with firm and month FE (SE clustered by month).
Prediction if AI reads filings: the long-short alpha is positive before and smaller (near 0) after.
Known limits: about 4 years each side, so power is low (we report the minimal detectable difference);
CMN themselves note decay by 2014-2018, so the pre-period estimate matters; survivorship (current listings).
