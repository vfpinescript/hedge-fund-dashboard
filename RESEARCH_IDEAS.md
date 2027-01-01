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

**First test, 2026-12-29 (OpenBB + Fama-French, pre-registered, one trial).**
`scripts/research/value_factor_test.py`, results in
`data_cache/value_factor_test.json`. Published value factor (HML), survivorship
free:
- 1926 to 1963: +5.4%/yr, Sharpe 0.36. 1963 to 2006: +5.7%/yr, Sharpe 0.59.
- **2007 to 2026: -1.1%/yr, Sharpe -0.10, worst drop -58%.** 20 years of nothing.
- Tradable version (IWD minus IWF ETFs, 2003 to 2026): -2.4%/yr, Sharpe -0.26
  (correlation 0.77 with HML, so the ETFs do capture it).
- Diversification: correlation with the fund -0.15 (useful in principle).

**Verdict for now: do not add.** A strategy that has lost money for 20 years
would need a reason beyond "it worked before 2007" to justify it. Keep it as a
monitored idea; the profitability factor (RMW, Sharpe 0.35 since 2007) is the
only one of the classic factors still positive and is the next thing to test
the same way. The paid fundamentals feed is not worth buying on this evidence.

**Second test, 2026-12-29: profitability (RMW).** `scripts/research/profitability_test.py`,
results in `data_cache/profitability_test.json`. Chosen after seeing it was the
only factor still positive since 2007, so the clean test is after it was
published (Novy-Marx 2013, Fama-French 2015):
- 1963 to 2006: +3.0%/yr, Sharpe 0.37.
- 2007 to 2012 (before publication): +5.8%/yr, Sharpe 0.99. This burst is what
  made "since 2007" look good.
- **2013 to 2026 (after publication): +1.4%/yr, Sharpe 0.17, t-stat 0.62**
  (not distinguishable from zero; worst drop -31%).
- Tradable versions vs SPY: SPHQ (2006 on) -1.0%/yr, QUAL (2013 on) -0.3%/yr.
  Both barely track RMW (correlations 0.06 and 0.29), so quality ETFs do not
  deliver the academic factor.
- Correlation with the fund -0.17.

**Verdict: do not add.** Like value, the premium largely faded once published,
and no cheap ETF captures it. Both factor tests count as 2 more trials.

**Extension: machine learning on the same data (added 2026-12-27).** Once the
plain value sleeve is tested, try gradient boosting to rank stocks on many
company figures at once (earnings yield, cash-flow yield, profitability,
momentum), since cross-sectional ranking is where it has the best research
record. Rules: only after the simple version has a baseline; walk-forward
training (never fit on data after the prediction date); every model setting
tried is added to the DSR trial count; keep it only if it beats the plain
value ranking after costs. A smaller side idea: k-means on market features to
label regimes (calm, stressed, trending) as a risk signal, tested the same way.

## 2. Yen carry-trade stress test (added 2026-12-29)

**Origin.** Video on the August 2024 yen carry unwind (Bank of Japan hike in
late July 2024, yen up about 11%, VIX spike on 2024-08-05).

**Why it matters here.** The fund's planned book was short the yen (FXY, about
$6,000 on 2026-12-29): the same direction as the carry trade, so a sudden yen
jump hits it directly.

**The test.** After the backtest fix (simulate the live book), replay
July to August 2024 and other yen spikes (2008, 2016) for the fund and for the
FX positions alone. If the loss is large, consider a cap on any single
currency short, decided before looking at forward results.

**Not a signal.** "Two of three conditions are present" is one event, not a
tested rule; no trading on it.

**Result, 2026-12-29.** `scripts/research/yen_stress_test.py`, results in
`data_cache/yen_stress_test.json`. Rule fixed in advance: every
non-overlapping 20-day window with the yen ETF up 6% or more (15 episodes,
2007 to 2025, including Oct 2008, Brexit 2016, Mar 2020 and Aug 2024).
- The fund as it really stood then: average +0.2% per episode, worst -5.6%
  (Oct 2008). SPY averaged -5.2%. Its currency positions cost at most 1.7%.
- Today's book (FXY -16.9%, UUP +10.7%) replayed through each episode: the
  currency part loses every time, 0.6% to 2.4%; the whole book averages -0.3%,
  worst -5.1% (Oct 2008, mostly from equities, not the yen); worst single day
  -2.5%.
- August 2024 specifically: today's book -1.5% (currency part -2.1%), SPY -6.8%.
- Not covered: 1998 (LTCM, yen up about 20% in days) predates FXY. By hand,
  a 15% one-week yen jump would cost today's book roughly 3%.

**Verdict: no currency cap needed.** The yen short is a real, consistent
exposure, but a repeat of the worst yen shock costs about 2 to 3%, well inside
the fund's 10% vol budget and far from the 15% kill switch, and the rest of the
book (bonds, gold) has tended to offset it. Nothing changed in the fund, so the
lockbox stays valid.

## 3. Intraday breakout with volatility sizing (added 2026-12-29)

**Origin.** Zarattini, Aziz and Barbon (2024), "Beat the Market": a noise band
around the open, trade breakouts out of it, flat by the close, size by recent
volatility (up to 4x). Related to the existing
`quant/research/strategies/vwap_daytrading.py` (same authors, 2023).

**Lesson already taken.** Most of the headline dollar gain came from leverage
(up to 4x), not better trades, and the worst drop doubled. Judge it on
risk-adjusted numbers (Sharpe above T-bills, DSR), never final dollars.

**What it needs.** Minute bars. Alpaca's free IEX feed starts 2020-07 and sees
only part of the volume, so a first test is indicative only; a longer
consolidated minute history is paid. Costs per trade matter a lot (daily round
trips). Every band width and sizing cap tried goes into the trial count.

**Result, 2026-12-29.** `scripts/research/intraday_breakout_test.py`, results
in `data_cache/intraday_breakout_test.json`. Better data than expected: Alpaca's
free tier serves consolidated (SIP) 30-minute SPY bars from 2016. The paper's
rules unchanged (one trial), filled at the next bar's open, idle cash in T-bills:
- 2016 to May 2024 (overlaps the paper's own sample): 16.9%/yr, vol 14.7%,
  Sharpe 1.14, worst drop -30%.
- **After publication (May 2024 to Dec 2026): 5.4%/yr, Sharpe 0.43, t-stat 0.7,
  worst drop -23%.** Not distinguishable from zero, though 2.5 years is short.
- Costs decide everything: it trades about 2 round trips at 2 to 4x leverage on
  60% of days. At the paper's costs (about 0.08 bp per side, realistic for SPY
  at our size) it works before publication; at 1 bp per side the post-publication
  result is -6.0%/yr, at 2 bp -16.9%/yr. Break-even is about 0.5 bp per side.
- Correlation with SPY -0.09, with the fund -0.11 (genuinely different).

**Verdict: do not add now.** The edge shrank by about two thirds after
publication and is not statistically significant, and it is fragile to costs.
It also cannot run on current infrastructure: it needs a decision every 30
minutes during market hours, and GitHub Actions starts runs hours late. If
revisited: shadow-track it on paper on an always-on machine for 6 months
before any capital, judged on post-publication data only.

## 5. Strategy factory: 4,620 rule-based strategies (2026-12-29)

`scripts/research/strategy_factory.py` (rules pre-registered in its header),
results in `data_cache/strategy_factory.json` (full list: rerun the script,
16 seconds, writes `strategy_factory_all.csv`). 77 assets (fund ETFs + 54 large
stocks) x 16 textbook families (trend, momentum, breakouts, RSI/Bollinger
reversion, reversal, MACD, 52-week high, vol-managed, low-vol regime, calendar)
x settings, long-only and long/short. Selected on 2005 to 2018, checked on
2019 to 2026; costs, borrow and T-bills included.

- **Zero passed.** Best overfitting score (DSR, deflated for 4,620 tries) was
  0.23, against a 0.95 bar. No strategy's in-sample Sharpe was high enough to
  rule out luck at this many tries.
- The 100 best in-sample (median Sharpe 0.94) did stay positive afterwards (91%,
  median 0.51), **but only 25% beat simply holding the same asset.** Their good
  results mostly came from owning stocks that went up (META, MA, AAPL, AVGO;
  survivorship bias inflates this further), not from timing.
- Beating buy-and-hold by 0.2+ Sharpe in both periods: 38 strategies (13
  expected by chance). Over half are on UNG (natural gas), where anything that
  sits out of a fund that loses value to futures roll costs "wins" both times;
  most of the rest are currency trend (FXE, FXY), which the fund's trend sleeve
  already holds. Nothing new.
- Best family after 2019: volatility-managed holding (median Sharpe 0.40), the
  same idea as the fund's voltech sleeve. Worst: short-term reversal (-0.08).

**Verdict: no new strategy to add.** Textbook single-asset timing rules do not
beat holding the asset after costs; the two effects that persist are already in
the fund. Adds 4,620 to the project trial count (recorded here; the fund's DSR
was already 0.0, so this does not change any decision).

## 6. Qlib machine-learning stock picking (2026-12-31)

`scripts/research/qlib_stock_test.py`, results in `data_cache/qlib_stock_test.json`.
Microsoft Qlib's flagship benchmark moved to US large caps: the 158 Alpha158
price and volume signals (ported formula by formula from Qlib's source and
spot-checked), gradient-boosted trees (LightGBM's algorithm, scikit-learn
version, one fixed setting), and Qlib's TopkDropout book (hold 50, swap the
5 weakest each day). Walk-forward: each year's model is trained only on
earlier years and tested blind, 2019 to 2026. Signal at today's close, traded
at tomorrow's close; 5 bp per side, stressed at 10 and 20. Data: Alpaca daily
bars for today's 502 S&P 500 members (Qlib's own US file is a third-party
copy that stops around 2020, so it was not used).

Data fix found on the way: Alpaca stitches together different companies that
shared a ticker (SN showed +11,600% in one day in 2023). Rule, set before the
rerun: a daily move above +100% ends that ticker's earlier history (EXE, MRNA,
SN); 17 other single-day moves beyond 50% (unadjusted spin-offs) are dropped.

- **The signal is real but tiny.** Average daily rank correlation between
  predictions and outcomes (IC) 0.009, t 3.7, right on 53% of days. Qlib
  reports roughly 0.04 to 0.05 on Chinese large caps: US large caps are far
  more efficient. Flat in 2021 to 2023.
- **Headline looks great, and is mostly survivorship.** 27.8%/yr after costs vs
  SPY 16.3%, but the equal-weight portfolio of the same survivors made 19.8%
  doing nothing. That is the fair yardstick.
- **Above the same survivors: +7.8%/yr at 5 bp (t 1.9), +5.1% at 10 bp, zero at
  20 bp.** Turnover is about 50 times a year, so costs decide it.
- **Half of that is just extra market risk.** The book's beta to its benchmark
  is 1.25 (vol 27% vs 20%, worst fall -52% vs -38%). Market-adjusted edge:
  +4.0%/yr, t 1.0, not distinguishable from zero.
- Overfitting score (DSR) 0.11 at the house trial count, 0.92 even as a single
  trial; both under the 0.95 bar. Correlation with the fund: 0.03 (it would
  diversify, if it worked).

**Verdict: not added.** A genuine but weak signal that does not survive an
honest benchmark, market adjustment and realistic costs at this account size.
What would change it: point-in-time index membership (to remove survivorship)
and a cheaper rebalance (weekly instead of daily) as a new, separately counted
trial. Adds 1 to the trial count.

## 7. Insider buying (2027-01-01)

`scripts/research/insider_buying_test.py`, results in `data_cache/insider_buying_test.json`.
The classic effect: company officers and directors buying their own stock
with their own money on the open market. Data: the SEC's official bulk files
of every Form 4 (free), 2016 to Q1 2026 (the SEC publishes them with a lag),
matched to today's 502 S&P 500 names by SEC company number. Rules fixed
before any result: original Form 4s only, code P (open-market purchase) by an
officer or director, at least $25k, filed within 30 days of the trade; bought
at the close of the day after the filing date became public; held 63 trading
days, equal weight; 5 bp per side. 4,638 qualifying buys in 426 stocks, about
57 names held on an average day.

- **No edge in large caps.** Above the equal-weight portfolio of the same
  survivors: +0.9%/yr, t 0.7. Market-adjusted (beta 1.08): -0.3%/yr, t -0.2.
- **The event study agrees.** Average return above the market after a buy:
  -0.1% after 5 days, +0.1% after 21, +0.7% after 63; none distinguishable
  from zero (t -0.7, 0.4, 0.9). Only about half the buys beat the market.
- **The four pre-declared variants all fail too:** 21-day hold -1.3%/yr,
  cluster buys (2+ insiders in 30 days) +1.6%, CEO/CFO only +2.0%, $100k+
  only +1.2%; all t under 0.8.
- Overfitting score (DSR) about 0.01 at the house count (746), and at most
  0.59 even as a single trial. Correlation with the fund: -0.02.

**Verdict: not added, and no insider-data bot is worth building for S&P 500
trading.** This fits the literature: the effect lives mostly in small,
less-watched companies, and in large caps it was arbitraged away once the
filings became instantly public. What would change it: a small-cap universe
with delisted stocks included (needs a price source with dead tickers), as a
new, separately counted trial. Adds 5 to the trial count (now 746).

## 8. Insider buying in small caps, survivorship-free (2027-01-01)

`scripts/research/insider_smallcap_test.py`, results in `data_cache/insider_smallcap_test.json`.
The fair test of section 7's open question. The same buy filter, applied to
EVERY company, 2016 to Q1 2026. No survivorship: the ticker is the one on
the filing at the time, and Alpaca keeps delisted stocks (Bed Bath & Beyond,
SVB, First Republic, Rite Aid checked). Size at the time: the price the
insider paid x shares outstanding from the company's last SEC filing ended
60+ days earlier. Small cap = $50M to $2B, price $2+, at least $250k traded a
day. Held 63 days, equal weight, 25 bp per side (stressed at 50), measured
against IWM (the Russell 2000 fund). 22,955 buys in 2,874 companies, about
267 names held on an average day.

- **Insiders do know something, but only a little.** Average return above IWM
  after a buy: +0.3% after 5 days (t 2.6), +0.6% after 21 (t 1.5), +1.6%
  after 63 (t 1.6). But the median is about zero and only 50.8% beat IWM: the
  average comes from a few big winners.
- **Not enough to pay for trading.** Before costs +1.7%/yr above IWM (t 0.8);
  after 25 bp -0.5%/yr; after 50 bp -2.7%/yr; with a -30% charge on the 64
  delistings -1.2%/yr. Market-adjusted (beta 1.11): -1.3%/yr, t -0.5.
- **Variants all fail:** 21-day hold -6.7%/yr (costs), cluster buys +0.8%,
  CEO/CFO -1.6%, $100k+ -0.9%; none distinguishable from zero.
- 2022 was the worst year (-8.8% vs IWM). DSR 0.001 at the house count (751);
  0.28 even as a single trial. Correlation with the fund: -0.07.

**Verdict: not added, and this closes the insider-buying idea for the fund.**
The effect exists in small caps before costs, exactly as the literature says,
but it has shrunk to about what it costs to trade small caps. A bot that
collects insider filings would gather a real signal that does not pay. Adds 5
to the trial count (now 751).

## 4. Carried over from earlier discussions

- Drop the pairs sleeve: now required, the 2026-12-29 independent review showed
  its edge disappears with a one-day delay (same-close artifact). Fix in progress.
- Low-turnover ETF sleeve (cost stress showed Sharpe 0.39 at costs x2).
- Validation page on the dashboard (DSR, cost stress, lockbox progress).
