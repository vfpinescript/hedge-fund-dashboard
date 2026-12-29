"""
Fund allocator: ONE portfolio across the few strategies that held up, instead of
three separate accounts each running one strategy in isolation.

Sleeves (all built from existing, tested components; no crypto):
  trend   diversified trend across 21 ETFs (equities, bonds, commodities, FX)
  rp      risk parity across 6 ETFs (inverse-volatility, long only)
  voltech volatility-managed tech basket (QQQ + SMH + XLK)
  (pairs removed 2026-12-29: an independent review showed its edge was a
   same-close artifact; it vanished with a one-day delay. pairs.py stays for
   research only.)

How the money is split:
  1. Each sleeve is scaled to the same volatility, then sleeves get equal RISK
     contribution given how they move together (equal risk contribution over the
     last 252 days). A sleeve that moves with another gets less.
  2. The whole book is scaled to FUND_TARGET_VOL (10% a year).
  3. Fund-wide limits: total exposure <= FUND_MAX_GROSS (1.5x equity), any single
     name <= FUND_MAX_NAME (20% of equity), crypto = 0.

target_weights() gives today's book (fraction of equity per symbol, negative =
short). backtest() replays the SAME function every day using only data up to
that close, applies the book to the next day's returns, and charges trading
costs on turnover, borrow fees on shorts, and interest on cash (T-bill rate,
negative cash = borrowing at the same rate). It returns returns ABOVE the
T-bill rate, which is what Sharpe and DSR should be measured on.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .composites import (
    TREND_BASKET, RP_BASKET, TECH_BASKET, _load_panel,
    diversified_trend, risk_parity, volatility_managed_basket)

TARGET_VOL = float(os.environ.get("FUND_TARGET_VOL", "0.10"))
MAX_GROSS = float(os.environ.get("FUND_MAX_GROSS", "1.5"))
MAX_NAME = float(os.environ.get("FUND_MAX_NAME", "0.20"))
LIVE_PAIRS: list = []          # pairs sleeve removed 2026-12-29 (see module doc)
SLEEVES = ["trend", "rp", "voltech"]
RISK_LOOKBACK, VOL_LOOKBACK = 252, 63


# ---------------- each sleeve: today's weights ----------------
# Each takes an optional return panel ending at the decision date, so the live
# book and the backtest run exactly the same code.
def _trend_weights(panel=None, bars=1500):
    panel = _load_panel(TREND_BASKET, bars) if panel is None else panel
    n = panel.shape[1]
    no_short = no_short_list()
    w = {}
    for s in panel.columns:
        r = panel[s].dropna()
        if len(r) < 64:
            continue
        close = (1 + r).cumprod()
        sigs = [np.sign(close.iloc[-1] / close.iloc[-1 - lb] - 1)
                for lb in (63, 126, 252) if len(close) > lb]
        sig = float(np.mean(sigs))
        vol = r.iloc[-63:].std()
        lev = min(5.0, 0.01 / vol) if vol > 0 else 0.0
        if s in no_short:
            sig = max(sig, 0.0)
        w[s] = sig * lev / n
    return w


def _rp_weights(panel=None, bars=400):
    panel = _load_panel(RP_BASKET, bars) if panel is None else panel
    recent = panel.iloc[-63:].dropna(axis=1)
    if recent.empty or len(recent) < 63:
        return {}
    inv = 1.0 / recent.std()
    inv = inv / inv.sum()
    return inv.to_dict()


def _voltech_weights(panel=None, bars=400, target_vol=0.28, cap=3.0):
    panel = _load_panel(TECH_BASKET, bars) if panel is None else panel
    panel = panel.iloc[-400:].dropna()
    if len(panel) < 63:
        return {}
    br = panel.mean(axis=1)
    rvol = br.ewm(span=20).std().iloc[-1] * np.sqrt(252)
    k = min(cap, target_vol / rvol) if rvol > 0 else 0.0
    return {s: k / len(TECH_BASKET) for s in TECH_BASKET}


SLEEVE_WEIGHTS = {"trend": _trend_weights, "rp": _rp_weights, "voltech": _voltech_weights}
SLEEVE_BASKETS = {"trend": TREND_BASKET, "rp": RP_BASKET, "voltech": TECH_BASKET}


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
        df = pd.DataFrame({
            "trend": diversified_trend(bars=bars, no_short=no_short)[0],
            "rp": risk_parity(bars=bars)[0],
            "voltech": volatility_managed_basket(bars=bars)[0],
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


def _combine(streams: pd.DataFrame, sleeve_w: dict) -> dict:
    """The allocation rule: sleeve weights + recent sleeve returns -> fund book.
    Shared by target_weights() (live) and backtest() (history)."""
    b, vol = sleeve_budgets(streams)
    # combined unit-risk stream, to set the fund-level scale
    comb = (streams.iloc[-VOL_LOOKBACK:] * (b / vol)).sum(axis=1)
    comb_vol = comb.std() * np.sqrt(252)
    k = TARGET_VOL / comb_vol if comb_vol > 0 else 0.0
    book = {}
    for s in SLEEVES:
        scale = k * b[s] / vol[s] if vol[s] > 0 else 0.0
        for sym, x in sleeve_w.get(s, {}).items():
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


def target_weights(streams: pd.DataFrame | None = None) -> dict:
    """Today's fund book: {symbol: fraction of equity}, plus diagnostics."""
    streams = sleeve_streams() if streams is None else streams
    return _combine(streams, {s: SLEEVE_WEIGHTS[s]() for s in SLEEVES})


# ---------------- honest walk-forward backtest of the live book ----------------
def backtest(streams: pd.DataFrame | None = None, cost_mult: float = 1.0,
             excess: bool = True, return_book: bool = False):
    """Replay target_weights() every trading day using only data up to that
    close; hold the book over the next day. Charges trading costs on turnover
    (x cost_mult), borrow fees on shorts, and earns/pays the T-bill rate on
    cash (1 - longs; negative = financing). Returns daily returns above the
    T-bill rate (excess=True) or total returns."""
    from . import composites as C
    from .strategy_library import _riskfree_daily
    streams = sleeve_streams(cost_mult=cost_mult) if streams is None else streams
    names = list(dict.fromkeys(n for s in SLEEVES for n in SLEEVE_BASKETS[s]))
    panel = _load_panel(names).reindex(streams.index)
    rf = _riskfree_daily(streams.index)
    cost, borrow = C.COST * cost_mult, C.BORROW_ANNUAL / 252
    R = panel.values
    W = np.zeros((len(streams), len(names)))
    col = {n: j for j, n in enumerate(names)}
    for t in range(RISK_LOOKBACK, len(streams) - 1):
        lo = max(0, t - 300)
        sw = {s: SLEEVE_WEIGHTS[s](panel[SLEEVE_BASKETS[s]].iloc[lo:t + 1]) for s in SLEEVES}
        book = _combine(streams.iloc[t - RISK_LOOKBACK + 1:t + 1], sw)["weights"]
        for sym, x in book.items():
            W[t, col[sym]] = x
    held = np.vstack([np.zeros((1, len(names))), W[:-1]])        # decided at t, held on t+1
    asset = np.nansum(held * np.nan_to_num(R), axis=1)
    longs = np.clip(held, 0, None).sum(axis=1)
    shorts = -np.clip(held, None, 0).sum(axis=1)
    turnover = np.abs(np.diff(np.vstack([np.zeros((1, len(names))), held]), axis=0)).sum(axis=1)
    total = asset + (1.0 - longs) * rf.values - shorts * borrow - turnover * cost
    out = pd.Series(total, index=streams.index).iloc[RISK_LOOKBACK + 1:]
    if excess:
        out = out - rf.reindex(out.index).values
    if return_book:
        return out, pd.DataFrame(held, index=streams.index, columns=names).iloc[RISK_LOOKBACK + 1:]
    return out
