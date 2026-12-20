"""
Fund allocator: ONE portfolio across the few strategies that held up, instead of
three separate accounts each running one strategy in isolation.

Sleeves (all built from existing, tested components; no crypto):
  trend   diversified trend across 21 ETFs (equities, bonds, commodities, FX)
  rp      risk parity across 6 ETFs (inverse-volatility, long only)
  voltech volatility-managed tech basket (QQQ + SMH + XLK)
  pairs   dual-class stat-arb, ONLY the Alpaca-shortable pairs (GOOGL/GOOG,
          GEF/GEF-B), market-neutral

How the money is split:
  1. Each sleeve is scaled to the same volatility, then sleeves get equal RISK
     contribution given how they move together (equal risk contribution over the
     last 252 days). A sleeve that moves with another gets less.
  2. The whole book is scaled to FUND_TARGET_VOL (10% a year).
  3. Fund-wide limits: total exposure <= FUND_MAX_GROSS (1.5x equity), any single
     name <= FUND_MAX_NAME (20% of equity), crypto = 0.

target_weights() gives today's book (fraction of equity per symbol, negative =
short). backtest() rebuilds the same rules month by month using only data
available at the time, so the result is an honest walk-forward, net of the
costs already inside each sleeve.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .composites import (
    TREND_BASKET, RP_BASKET, TECH_BASKET, _load_panel,
    diversified_trend, risk_parity, volatility_managed_basket)
from .pairs import dual_pair_return, DC_WINDOW, DC_ENTRY, DC_EXIT

TARGET_VOL = float(os.environ.get("FUND_TARGET_VOL", "0.10"))
MAX_GROSS = float(os.environ.get("FUND_MAX_GROSS", "1.5"))
MAX_NAME = float(os.environ.get("FUND_MAX_NAME", "0.20"))
LIVE_PAIRS = [("GOOGL", "GOOG", 5.0, 0.8), ("GEF", "GEF-B", 20.0, 0.2)]
SLEEVES = ["trend", "rp", "voltech", "pairs"]
RISK_LOOKBACK, VOL_LOOKBACK = 252, 63


# ---------------- each sleeve: today's weights ----------------
def _trend_weights(bars=1500):
    panel = _load_panel(TREND_BASKET, bars)
    n = panel.shape[1]
    w = {}
    for s in panel.columns:
        r = panel[s].dropna()
        close = (1 + r).cumprod()
        sig = np.mean([np.sign(close.iloc[-1] / close.iloc[-1 - lb] - 1)
                       for lb in (63, 126, 252) if len(close) > lb])
        vol = r.iloc[-63:].std()
        lev = min(5.0, 0.01 / vol) if vol > 0 else 0.0
        if s in no_short_list():
            sig = max(sig, 0.0)
        w[s] = sig * lev / n
    return w


def _rp_weights(bars=400):
    panel = _load_panel(RP_BASKET, bars).dropna()
    inv = 1.0 / panel.iloc[-63:].std()
    inv = inv / inv.sum()
    return inv.to_dict()


def _voltech_weights(bars=400, target_vol=0.28, cap=3.0):
    panel = _load_panel(TECH_BASKET, bars).dropna()
    br = panel.mean(axis=1)
    rvol = br.ewm(span=20).std().iloc[-1] * np.sqrt(252)
    k = min(cap, target_vol / rvol) if rvol > 0 else 0.0
    return {s: k / len(TECH_BASKET) for s in TECH_BASKET}


def _pair_position(a, b, bars=400):
    from ..data.loader import load_ohlcv
    pa = load_ohlcv(a, bars=bars)["close"]
    pb = load_ohlcv(b, bars=bars)["close"]
    df = pd.concat([pa, pb], axis=1).dropna()
    spr = np.log(df.iloc[:, 0]) - np.log(df.iloc[:, 1])
    z = ((spr - spr.rolling(DC_WINDOW).mean()) / spr.rolling(DC_WINDOW).std()).values
    cur = 0.0
    for zi in z:                                  # same state machine as backtest
        if np.isnan(zi):
            continue
        if cur != 0.0 and abs(zi) < DC_EXIT:
            cur = 0.0
        if cur == 0.0:
            cur = -1.0 if zi > DC_ENTRY else (1.0 if zi < -DC_ENTRY else 0.0)
    return cur


def _pairs_weights():
    w = {}
    for a, b, _, wt in LIVE_PAIRS:
        pos = _pair_position(a, b)
        w[a] = w.get(a, 0.0) + pos * 0.5 * wt
        w[b] = w.get(b, 0.0) - pos * 0.5 * wt
    return w


SLEEVE_WEIGHTS = {"trend": _trend_weights, "rp": _rp_weights,
                  "voltech": _voltech_weights, "pairs": _pairs_weights}


# ---------------- each sleeve: return history ----------------
def no_short_list() -> frozenset:
    """ETFs the broker would not lend at freeze time (quant/research/shortlist.json)."""
    import json
    from pathlib import Path
    f = Path(__file__).with_name("shortlist.json")
    if f.exists():
        return frozenset(json.loads(f.read_text()).get("not_shortable", []))
    return frozenset()


def sleeve_streams(bars=6000, cost_mult=1.0, no_short=None) -> pd.DataFrame:
    """Daily returns of each sleeve, net of trading costs x cost_mult, borrow
    fees, leverage financing, and with no shorts in names the broker won't lend."""
    from . import composites as C
    no_short = no_short_list() if no_short is None else frozenset(no_short)
    base = C.COST
    C.COST = base * cost_mult
    try:
        # each pair contributes from its own start date (GEF-B only trades from 2021)
        legs = [wt * dual_pair_return(a, b, c * cost_mult, bars) for a, b, c, wt in LIVE_PAIRS]
        pairs = pd.concat(legs, axis=1).fillna(0.0).sum(axis=1)
        df = pd.DataFrame({
            "trend": diversified_trend(bars=bars, no_short=no_short)[0],
            "rp": risk_parity(bars=bars)[0],
            "voltech": volatility_managed_basket(bars=bars)[0],
            "pairs": pairs,
        })
    finally:
        C.COST = base
    return df.loc[df[["trend", "rp", "voltech"]].dropna().index].fillna(0.0)


# ---------------- the allocation rule ----------------
def erc(cov: np.ndarray, iters: int = 1000, tol: float = 1e-12) -> np.ndarray:
    """Equal-risk-contribution weights (long-only, sum to 1).

    Cyclical coordinate descent on the convex ERC problem (Griveau-Billion,
    Richard & Roncalli 2013): each weight solves
        cov_ii w_i^2 + c_i w_i - 1/n = 0,   c_i = sum_{j!=i} cov_ij w_j
    whose positive root always exists, so no weight can collapse to zero even
    when sleeves are negatively correlated. (The previous multiplicative update
    did collapse there: 23 of 262 backtest rebalances, e.g. March 2009 put 100%
    of the fund's risk in one sleeve.)"""
    n = cov.shape[0]
    d = np.diag(cov).copy()
    w = 1.0 / np.sqrt(np.maximum(d, 1e-18))
    w /= w.sum()
    for _ in range(iters):
        prev = w.copy()
        for i in range(n):
            c = cov[i] @ w - d[i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4.0 * d[i] / n)) / (2.0 * d[i])
        if np.abs(w - prev).max() < tol * w.max():
            break
    return w / w.sum()


def sleeve_budgets(streams: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(risk budget per sleeve, annualized vol per sleeve) from recent history."""
    recent = streams.iloc[-RISK_LOOKBACK:]
    vol = recent.iloc[-VOL_LOOKBACK:].std() * np.sqrt(252)
    live = [c for c in streams.columns
            if recent[c].notna().all() and vol[c] > 1e-4]    # sleeves with history
    unit = recent[live] / (recent[live].std() * np.sqrt(252))  # each at unit vol
    b = pd.Series(0.0, index=streams.columns)
    b[live] = erc(unit.cov().values * 252)
    vol = vol.where(vol > 1e-4, np.inf)                      # no history -> no weight
    return b, vol


def target_weights(streams: pd.DataFrame | None = None) -> dict:
    """Today's fund book: {symbol: fraction of equity}, plus diagnostics."""
    streams = sleeve_streams() if streams is None else streams
    b, vol = sleeve_budgets(streams)
    # combined unit-risk stream, to set the fund-level scale
    comb = (streams.iloc[-VOL_LOOKBACK:] * (b / vol)).sum(axis=1)
    comb_vol = comb.std() * np.sqrt(252)
    k = TARGET_VOL / comb_vol if comb_vol > 0 else 0.0
    book, by_sleeve = {}, {}
    for s in SLEEVES:
        w = SLEEVE_WEIGHTS[s]()
        scale = k * b[s] / vol[s] if vol[s] > 0 else 0.0
        by_sleeve[s] = {sym: x * scale for sym, x in w.items()}
        for sym, x in w.items():
            book[sym] = book.get(sym, 0.0) + x * scale
    book = {s: float(np.clip(x, -MAX_NAME, MAX_NAME)) for s, x in book.items()}
    gross = sum(abs(x) for x in book.values())
    if gross > MAX_GROSS:
        book = {s: x * MAX_GROSS / gross for s, x in book.items()}
        gross = MAX_GROSS
    book = {s: x for s, x in book.items() if abs(x) > 1e-4}
    return {"weights": book, "gross": round(gross, 3),
            "net": round(sum(book.values()), 3),
            "sleeve_budget": b.round(3).to_dict(),
            "sleeve_vol": vol.round(3).to_dict(),
            "fund_scale": round(k, 3)}


# ---------------- honest walk-forward backtest ----------------
def backtest(streams: pd.DataFrame | None = None, rebalance=21) -> pd.Series:
    """Re-run the allocation rule every `rebalance` days using only past data;
    returns the fund's daily return series (sleeve costs included)."""
    streams = sleeve_streams() if streams is None else streams
    out = []
    dates = streams.index
    for i in range(RISK_LOOKBACK, len(dates), rebalance):
        past = streams.iloc[:i]
        b, vol = sleeve_budgets(past)
        comb = (past.iloc[-VOL_LOOKBACK:] * (b / vol)).sum(axis=1)
        k = TARGET_VOL / (comb.std() * np.sqrt(252))
        # approximate the gross cap: sleeve gross ~ 1 per unit of b/vol scaling
        gross = k * (b / vol).sum()
        if gross > MAX_GROSS:
            k *= MAX_GROSS / gross
        nxt = streams.iloc[i:i + rebalance]
        out.append((nxt * (b / vol) * k).sum(axis=1))
    return pd.concat(out)
