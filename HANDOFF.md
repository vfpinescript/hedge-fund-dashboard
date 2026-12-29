# HANDOFF — read this first

_Single entry point for picking up this project cold. Last updated: 2026-10-23._

This is **Hedge_Fund_v2**, the quantitative desk of "Meridian Universal Bank"
(a personal project). It is a complete, end-to-end **systematic paper-trading
system**: data → research/backtest → risk → execution (Alpaca paper) →
automation → a Flask dashboard. GitHub: `vfpinescript/hedge-fund-dashboard`
(branch `main`). All code is committed and pushed; the repo is the source of truth.

> Deeper context lives in `ARCHITECTURE.md` (module map) and `STATUS.md` (the
> broader fund-operations roadmap from August). This file supersedes both for
> the *current* trading-system state.

---

## 0. Current state in one paragraph
The build is essentially complete and nothing is half-finished in the tree. It is
**pre-live**: everything runs in `DRY_RUN` (preview) mode and has placed **no real
orders**. The defining phase, live out-of-sample validation, has barely started
(forward tracking began 2026-10-17, so only a few days of real evidence). Every
strategy headline below is an **in-sample backtest** until the forward test proves
it. The honesty ethos is non-negotiable (see §8): never fabricate data/results,
label in-sample vs real, gate with DSR, push back on performance-chasing, and
**never use em/en dashes in output** (commas/colons, "X to Y" ranges).

---

## 1. How to run it

```bash
# fresh setup
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
# secrets: copy .env.example -> .env and fill keys (see §7). .env is gitignored.

# dashboard (dev)
./venv/bin/python -m gunicorn --chdir . dashboard.server:app --bind 127.0.0.1:8010 --workers 1 --threads 8 --timeout 600
# then open http://localhost:8010   (launch.json name: "hedge-fund-dashboard")

# backtest one strategy on one asset
./venv/bin/python -c "from quant.research.strategy_library import run_strategy; import json; print(json.dumps(run_strategy('vol_managed_qqq','PORTFOLIO')['metrics']))"

# precompute the heavy scan grids (Matrix/Forward/Leaderboard) -> data_cache/_grid_*.json
./venv/bin/python scripts/warm_grids.py

# preview a live rebalance WITHOUT trading (DRY_RUN defaults to 1)
DRY_RUN=1 ./venv/bin/python -m alpaca.multi_strategy      # main book (ALPACA)
DRY_RUN=1 ./venv/bin/python -m alpaca.desks               # trend desk (ALPACA2)
DRY_RUN=1 ./venv/bin/python -m alpaca.dual_class_pairs    # dual-class pairs (ALPACA3)
```

Python interpreter used in dev tooling is recorded in
`graphify-out/.graphify_python` (it is just the project `venv`).

---

## 2. Architecture map (what each thing is)

```
quant/
  data/loader.py      load_ohlcv(): LSE-first then yfinance, parquet cache in data_cache/.
                      THE god node (everything flows through it). bars= caps lookback.
  data/lse.py         London Strategic Edge client (primary price feed, x-api-key).
  data/macro.py       FRED + EIA cached clients; riskfree_series() (DGS3MO).
  data/congress.py    FMP senate/house + insider disclosure feed.
  risk/anomaly.py     clean_series() bad-tick repair (SEE §6 BUG), GARCH/MCD/LOF detectors.
  research/
    strategy_library.py   STRATEGIES registry + run_strategy()/_strategy_returns().
                          EFFECTIVE_TRIALS=59, DEFAULT_COST_BPS=5, default bars=6000.
    composites.py         Portfolio strategies: trend, risk parity, ensemble,
                          return-stacked, risk-managed, vol-managed (QQQ/tech/SPY),
                          dual_class_statarb, xsec_reversal. N_COMPOSITE_TRIALS=32.
    pairs.py              Pairs engine. DUAL_CLASS list + dual_class_book(). pair_returns()
                          is dual-class-aware (tighter engine for same-company pairs).
    overfitting.py        deflated_sharpe_ratio() (the DSR gate).
    forward_tracker.py    Append-only live OOS record of composites (INCEPTION 2026-10-17).
    signals.py, metrics.py, reversal_book.py, regime.py, strategies/*  (signal library)
  agents/               ML/committee agents (mostly earlier work; news_analyst dormant).
dashboard/
  server.py           Flask routes (/api/*). SafeJSONProvider (NaN->null). Loads .env.
  compute.py          JSON for the UI. Caching + the precompute-subprocess grid serving
                      (matrix/forward/leaderboard served from data_cache/_grid_*.json).
  static/index.html, app.js   the single-page UI (tabs listed in §4).
alpaca/
  client.py           Alpaca REST wrapper (reads .env). submit_order/close_position/positions.
  multi_strategy.py   MAIN book (ALPACA): cross-asset trend + crypto cap + leverage + capped reversal.
  desks.py            DESKS dict. Currently only "trend" (ALPACA2, MA-timing). Reversal retired.
  dual_class_pairs.py DUAL-CLASS stat-arb desk (ALPACA3). Market-neutral, shortable pairs only.
  congress_copy.py    Congress-mirror desk (built, but DISPLACED off ALPACA3 by dual_class; kept
                      in repo to restore to a free account).
  snapshot.py         Account snapshot -> Live Paper tab.
scripts/
  warm_grids.py       Precompute Matrix/Forward/Leaderboard to data_cache JSON (clean subprocess).
  record_forward.py   Grow the composite forward track (run daily by the workflow).
.github/workflows/rebalance.yml   Cloud cron: twice weekday, runs main+trend+dual-class desks,
                      snapshot, forward recorder. DRY_RUN gated. Commits the forward track back.
graphify-out/         Persistent knowledge graph of the codebase (graph.html, graph.json).
```

---

## 3. Strategies and the HONEST findings

**What works (DSR-robust or near, these earned their place):**
- ~~`dual_class_statarb`~~ WITHDRAWN 2026-12-29. The reported Sharpe ~1.8 / DSR ~1.0 was a
  same-close artifact: the position is decided at a close and assumed filled at that
  same close (pairs.py). An independent review delayed the fill by one day and the edge
  vanished (GEF/GEF-B Sharpe 0.35 to -0.22, GOOGL/GOOG -0.42 to -0.92). Removed from
  the fund; pairs.py kept for research only.
- `vol_managed_qqq` / `vol_managed_qqq_aggr` / `vol_managed_tech` — Moreira-Muir
  volatility-managed equity. Beat their buy-and-hold on return + risk, DSR ~0.92-0.95.
- `leverage_2x` and `ma_timing_1x` on NVDA/SOLUSD/SMH — DSR 0.93-0.98 (trend-filtered beta).
- `risk_managed_ensemble` — vol-target + drawdown-throttle on the ensemble, Calmar ~0.40.

**What is DEAD (kept visible as honest nulls, NOT hidden):**
- Classic economic-cousin pairs (KO/PEP etc.): gross Sharpe ~0.24, ~0 net. Arbitraged away.
- `xsec_reversal` (the "60 Minutes HFT" weekly reversal, from a user-supplied transcript):
  gross Sharpe ~0.07 on accessible large-caps, zero across all horizons. Needs ~4500 names + HFT.
- `xsec_mom` (cross-sectional momentum): DSR ~0.16.
- `vol_managed_spy`: the honest null showing vol-management does NOT beat smooth SPY.

**Recurring honest lesson:** the famous/accessible version of a strategy is usually
arbitraged away; edge survives only in specific niches (dual-class structure) or with
infrastructure we don't have (HFT breadth). Raw-CAGR-beating + DSR>=0.95 rarely coexist.

---

## 4. Dashboard tabs (and the /api endpoint each uses)
Backtest (`/api/strategy_run`), Strategy Matrix (`/api/strategy_matrix`),
Forward Test (`/api/forward_test` + `/api/forward_track`), **Leaderboard**
(`/api/leaderboard`, top-20 long-term by CAGR×DSR and short-term by forward
return), Analytics (`/api/analytics`), Data Quality (`/api/anomaly`), Macro
Monitor (`/api/macro`,`/api/macro_signals`), News Analyst (`/api/news`, dormant
without ANTHROPIC_API_KEY), Congress Trades (`/api/congress`), Pairs Trading
(`/api/pairs`), Live Signals (`/api/signals`), Strategy Lab (`/api/strategy_lab`),
Live Paper (`/api/live`,`/api/desks`). Strategy picker uses `/api/strategy_library`.

Scan grids (Matrix/Forward/Leaderboard) are served from a **precomputed JSON cache**
in data_cache/ (built by `scripts/warm_grids.py`, spawned as a subprocess at server
boot). Do NOT compute them inside the gunicorn worker, it is pathologically slow
there and blocks requests. See §9.

---

## 5. Live execution state (all PAPER, all DRY_RUN until you flip it)
Three Alpaca paper accounts:
- **ALPACA** (main): `alpaca/multi_strategy.py`, cross-asset trend + crypto + leverage + capped reversal.
- **ALPACA2**: `alpaca/desks.py` "trend" desk (MA-timing on SPY/QQQ/BTC/ETH).
- **ALPACA3**: `alpaca/dual_class_pairs.py` dual-class stat-arb (replaced the congress desk).

Automation: `.github/workflows/rebalance.yml` runs in GitHub's cloud twice every
weekday (15:00 + 19:45 UTC), independent of any laptop. It stays in preview until
the repo **Variable** `DRY_RUN=0` is set (Settings → Secrets and variables →
Actions → Variables). **To go live: set DRY_RUN=0.** That trigger is the user's
alone; Claude does not place live orders. Needs the GitHub **secrets**: the 6
Alpaca keys + FRED/EIA/FMP (§7).

**Only GOOGL/GOOG and GEF/GEF-B are actually shortable on Alpaca**, so the live
dual-class book is effectively GOOGL/GOOG (Sharpe ~1.0), not the diversified ~1.8
backtest (BRK-A is $477k/share; MOG-B/CRD-B/BIO-B/LEN-B are not shortable).

---

## 6. CRITICAL god-path note: the clean_series bug (fixed)
`quant/risk/anomaly.py: clean_series()` previously turned a single bad price tick
into a PERMANENT level shift (a bad down-tick inflated the EWMA vol estimate so the
mirror recovery tick slipped through; only the down-move was capped and the price
doubled, e.g. SPY to ~1219 for ~5 months). Since load_ohlcv feeds everything, it
silently corrupted recent backtests AND the live risk overlays. It was rewritten to
repair isolated spikes by neighbour interpolation (cannot shift the level). If any
old results look off, this was why. Raw parquet caches store uncleaned prices, so
the fix applies on next read.

---

## 7. Secrets (NOT in the repo; .env is gitignored)
`.env` (local) and GitHub Actions secrets provide: `LSE_API_KEY`, `FRED_API_KEY`,
`EIA_API_KEY`, `FMP_API_KEY`, `ALPACA_API_KEY_ID`/`ALPACA_API_SECRET_KEY`,
`ALPACA2_KEY_ID`/`ALPACA2_SECRET`, `ALPACA3_KEY_ID`/`ALPACA3_SECRET`. Optional:
`ANTHROPIC_API_KEY` (News Analyst). `.env.example` is the template. A second Claude
on this machine inherits the existing `.env`; on another machine it must be recreated.

---

## 8. Standing constraints / ethos (do not violate)
- **No em/en dashes** in any project output; use commas/colons and "X to Y".
- **Never fabricate** data or results. Label in-sample vs real. Keep dead strategies
  VISIBLE as honest nulls rather than deleting them. Deflate Sharpe by trials (DSR).
- **Claude never flips DRY_RUN=0 or places live orders**; that is the user's trigger.
- API keys live only in `.env`, never committed.

---

## 9. Gotchas for the next session
- **Grid slowness**: the Matrix/Forward/Leaderboard must be served from the
  data_cache JSON (warm_grids.py subprocess). Computing them in-process in gunicorn
  can take minutes. On a fresh server boot they show "computing" for ~30-60s while
  the subprocess builds the cache, then are instant.
- **Matrix == Backtest**: both use bars=6000 (MATRIX_BARS). Keep them equal or the
  same cell shows different DSR in the two views (that bug was fixed 7ff648c).
- **data_cache/ is gitignored** (parquet caches + _grid_*.json), except
  `composite_forward_track.json` which is force-added so the forward record persists.
- **Dev preview server**: start/stop via the app's preview tooling; it may report
  "reused" a stale process, stop it explicitly before starting to pick up code changes.
- Blocked/parked: `scrapling` + `agent-reach` pip installs (user asked, were blocked
  by the untrusted-code guard); claude-mem NOT installed (hosted memory, overlaps).

---

## 10. Pending / next steps (nothing is broken; these are decisions)
1. **Let the forward test accumulate** (the real validation). This is the right next move.
2. **Go-live decision**: set `DRY_RUN=0` when ready (user only). Add `FMP_API_KEY` as a
   GitHub secret if the congress desk is ever restored.
3. **Congress vs dual-class on ALPACA3**: dual-class displaced congress; restore congress
   to another account if wanted (`alpaca/congress_copy.py` is intact).
4. After real OOS evidence: production hardening (order management, monitoring,
   kill-switches), NOT more backtests.

---

## 11. Recent work log (this session, newest first)
- `5753b02` Leaderboard tab (top-20 long-term CAGR×DSR + short-term forward).
- `7ff648c` Fix Matrix/Backtest DSR mismatch (align lookback to 6000 bars).
- `ac17a65` 60-Minutes HFT weekly cross-sectional reversal (honest null).
- `8c81540` Deploy dual-class stat-arb to ALPACA3 (DRY_RUN-safe), replacing congress.
- `6e813d3` Serve scan grids from precomputed cache; liquid dual-class pairs into matrix.
- `51ab7dc` Fix Matrix/Forward never loading (curated universe, subprocess cache).
- earlier: dual-class pairs made profitable; vol-managed QQQ/tech; risk-managed ensemble;
  return-stacking; the clean_series god-path fix; forward tracker; congress desk;
  FRED/EIA macro; graphify knowledge graph. See `git log` for the full trail.
```
