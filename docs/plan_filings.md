# Plan: did ChatGPT speed up how prices absorb SEC filings? (written 2026-12-04, before outcomes)

Idea: generative AI cut the cost of reading long filings. If investors use it, the information in 10-Ks and 10-Qs should
enter prices faster after Nov 2022, most of all for long filings, which investors used to underread (You and Zhang 2009;
Cohen, Malloy and Nguyen 2020).

Events: original 10-K and 10-Q filings, Jan 2019 to Sep 2026, by the 1,615 sample firms. Drop filings with an 8-K Item 2.02
(earnings release) filed from 3 days before to 1 day after, so the filing is not the earnings news itself.
Day 0: the filing date if accepted before 16:00, otherwise the next trading day.

Abnormal returns: market model on SPY over trading days [-250, -30]; at least 120 days.
Outcomes (pp):
- Immediate: |CAR[0,1]|.
- Delayed: |CAR[2,20]|.
- Continuation: CAR[2,20] regressed on CAR[0,1]; underreaction shows as a positive slope.
- Abnormal volatility: sd of AR over [0,1] and over [2,20], each divided by the estimation-window sd.

Complexity: log size in bytes of the filing (SEC submission size), and the firm's mean log size over 2019-2022 filings.
Main test: y_e = firm FE + form x month FE + b * Complexity_i x Post_e (+ log size of this filing). Post = filed on or after
1 Dec 2022. SE clustered by firm.
Predictions if AI speeds reading: b > 0 for immediate; b < 0 for delayed; continuation slope falls after ChatGPT, more for
long filings.
Checks: placebo shock date Dec 2020 on 2019-2022 data; earnings 8-K days (Item 2.02) as a placebo event type (already
processed fast before AI); 10-K and 10-Q separately.
