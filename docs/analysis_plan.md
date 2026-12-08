# Analysis plan (written 2026-12-04, before any exposure measure or regression was computed)

Question: after ChatGPT's release (30 Nov 2022), did the stocks of firms more engaged with AI become more volatile,
and is the change systematic (beta) or idiosyncratic? Did their sensitivity to market stress change?

## Sample
- Common stocks listed on NYSE, NYSE American or Nasdaq today (Nasdaq Trader symbol files), with Yahoo daily prices.
  Survivorship: firms delisted between 2019 and 2026 are missing. Stated as a limit, not fixed in the pilot.
- Market value of at least $1bn on 30 Nov 2022 (Yahoo close times SEC dei shares outstanding, CY2022Q3).
- A 10-K filed 1 Dec 2021 to 29 Nov 2022 (before ChatGPT). SIC from SEC submissions. Financials (SIC 60-67) kept,
  dropped in a robustness check.
- Months Jan 2019 to Nov 2026; firm-months with at least 15 trading days.

## Exposure (fixed per firm, measured before the shock)
- AI terms: artificial intelligence, machine learning, deep learning, neural network(s), natural language processing,
  computer vision, large language model(s), generative AI, ChatGPT/GPT-n (case-insensitive). The capitalized word "AI" is
  counted separately and not used in the main measure (false positives).
- AIint = AI-term count per 10,000 words of the full 10-K text.
- Main regressor: Exp = z-score of log(1 + AIint) across sample firms. Secondary: any-mention dummy; top-quintile dummy.

## Outcomes (monthly, from daily returns within the month)
- log RV (annualized total volatility), log IVOL (residual from a within-month regression on SPY), log SVOL
  (|beta| x market volatility), and the within-month beta.

## Main specification
y_im = a_i + d_{SIC2 x month} + g_{size quintile x month} + b * Exp_i * Post_m + e_im
- Post = Dec 2022 onward. Main window: Dec 2020 to Nov 2024 (24 months either side). Extended: to Nov 2026.
- Event study: Exp_i interacted with half-year dummies, omitted half-year = Jun-Nov 2022.
- SEs clustered by firm; also by SIC2.
- Prediction from Pastor and Veronesi (2009): b > 0 for RV. Early in a technological revolution the new risk is mostly
  idiosyncratic; it becomes systematic (higher beta) as adoption spreads. So IVOL should rise first, beta later.

## Stress
- Daily panel. Outcome |r_id|. For each day, slope of |r| on Exp within SIC2 (demeaned by SIC2-day), controlling for log
  size. Then regress the daily slope on HighVIX, Post and HighVIX x Post with Newey-West (10 lags).
- HighVIX = VIX close >= 30 (fixed threshold, so post-ChatGPT episodes count: Aug 2024, Apr 2025).
- Named AI news days, reported descriptively: ChatGPT release (30 Nov 2022 to 9 Dec 2022), GPT-4 (14 Mar 2023),
  Nvidia guidance (25 May 2023), DeepSeek (27 Jan 2025).

## Checks
- Placebo date: pretend the shock is 30 Nov 2020, using only pre-period data.
- Drop tech (SIC 35, 36, 73); drop financials; any-mention and top-quintile exposure; extended window.
- Control for pre-period volatility level x month.
