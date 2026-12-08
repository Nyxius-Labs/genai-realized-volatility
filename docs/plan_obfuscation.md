# Plan: do firms still bury bad news in long filings once readers have LLMs? (written 2026-12-05, before outcomes)

Background: Li (2008) finds firms with lower earnings file longer, harder-to-read annual reports, consistent with the
incomplete revelation hypothesis (Bloomfield 2002): when reading is costly, length hides bad news. ChatGPT (Nov 2022)
cut reading costs. If obfuscation pays less, the bad-news/length link should weaken after ChatGPT.

Sample: original 10-K and 10-Q main documents filed 2019-01..2026-10 by sample firms; clean word counts
(data/raw/wordcounts2; inline XBRL hidden text removed). Earnings from SEC XBRL company facts per filing.
Outcome: log number of words in the main document. Secondary: share of words with 3+ syllables (a readability proxy
without sentence data); year-over-year change in log words vs the same form a year earlier.
Bad news: Loss = net income < 0 for the period; secondary: earnings change (NI - NI a year earlier) / assets, and an
indicator for an earnings decline.
Main regression: lwords = firm x form FE + form x quarter FE + b1 Loss + b2 Loss x Post + log assets + e,
Post = filed on or after 1 Dec 2022; SE clustered by firm. Prediction: b1 > 0, b2 < 0.
Changes version: dlwords = form x quarter FE + c1 Decline + c2 Decline x Post + controls; firm-clustered.
Checks: placebo Post date Dec 2020 within 2019-2022; 10-K and 10-Q separately; by size; event-time coefficients by year
of b (Loss x year) with 2022 as the base.
