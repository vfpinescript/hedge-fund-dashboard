# Research ideas

Ideas parked for later. Nothing here touches the live fund. The strategy rules
are frozen in the lockbox (`quant/research/shortlist.json`, frozen 2026-12-20,
126-day forward test from 2026-12-22), so new sleeves are researched only after
that test, or researched on the side without changing the live book.

Every idea goes through the same gate as the rest of the project: point-in-time
data, survivorship check, costs x2 and x3, Deflated Sharpe vs the effective
trial count, and a stability split.

## 1. Value factor sleeve (added 2026-12-27)

**Origin.** Short videos valuing single stocks (SanDisk, Amdocs) as "one year of
profit, forever, discounted, plus cash minus debt, per share", then calling the
stock cheap if the price is below that.

**Why not as shown.** The discount rate is hidden but drives the answer; one
peak year of a cyclical business is assumed to last forever; the SanDisk inputs
were internally inconsistent; two hand-picked names are not evidence.

**The testable version.** Systematic value: rank a broad, point-in-time
universe (for example the S&P 500 as it was each month, see
`quant/research/survivorship.py`) by earnings yield or free-cash-flow yield,
hold the cheapest fifth (or long cheap / short expensive), rebalance monthly or
quarterly.

**What it needs.**
- Historical fundamentals as known at the time (filing dates, not restated
  figures). Free sources are not point-in-time; candidates are paid
  (Sharadar, Compustat style feeds, roughly $50 to $100 a month).
- Delisted companies' prices (our current coverage is 52% in 2004).

**Prior.** Long documented premium, but weak for much of 2007 to 2020. Expect
modest results; the main value would be diversification against the trend and
risk-parity sleeves.

**Decision point.** After the 126-day forward test, and only if the data cost
is acceptable.

**Extension: machine learning on the same data (added 2026-12-27).** Once the
plain value sleeve is tested, try gradient boosting to rank stocks on many
company figures at once (earnings yield, cash-flow yield, profitability,
momentum), since cross-sectional ranking is where it has the best research
record. Rules: only after the simple version has a baseline; walk-forward
training (never fit on data after the prediction date); every model setting
tried is added to the DSR trial count; keep it only if it beats the plain
value ranking after costs. A smaller side idea: k-means on market features to
label regimes (calm, stressed, trending) as a risk signal, tested the same way.

## 2. Carried over from earlier discussions

- Drop the pairs sleeve (about 0.2%/yr, eats gross capacity) and re-freeze.
- Low-turnover ETF sleeve (cost stress showed Sharpe 0.39 at costs x2).
- Validation page on the dashboard (DSR, cost stress, lockbox progress).
