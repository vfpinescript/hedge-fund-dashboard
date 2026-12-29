"""
Execution layer: HOW orders are sent, and a record of every decision.

Backtests assume we trade at the daily close, so by default orders go to the
closing auction (market-on-close, time_in_force='cls'): the fill IS the official
close, which is what the backtest charged. The closing auction only takes whole
shares and must be entered before 15:50 ET, so:
  - the whole-share part goes to the closing auction;
  - a fractional remainder (or everything, when it is too late for the auction
    or EXEC_STYLE=limit) goes as a MARKETABLE LIMIT order: priced a small buffer
    through the far side of the quote, but never more than MAX_SLIP_BPS (30 bps)
    from the mid, so it fills like a market order when the quote is normal and
    simply does not fill (next run retries) when the quote is wide or stale.
Every order sent is logged to data_cache/orders_sent.jsonl with its decision
price (quote mid), bid/ask and type, so alpaca/fills.py can later measure what
each fill really cost against what the backtest assumed.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone

from alpaca.guard import STATE

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from settings import setting  # noqa: E402

STYLE = setting("execution", "style", env="EXEC_STYLE", default="close")   # close | limit
LIMIT_BUFFER_BPS = float(setting("execution", "limit_buffer_bps", env="LIMIT_BUFFER_BPS", default=20))
MAX_SLIP_BPS = float(setting("execution", "max_slip_bps", env="MAX_SLIP_BPS", default=30))
MIN_LIMIT_DOLLARS = float(setting("execution", "min_limit_dollars", env="MIN_LIMIT_DOLLARS", default=25))
MOC_CUTOFF_MIN = 12                                     # auction closes 15:50 ET
SENT_LOG = STATE / "orders_sent.jsonl"


def _minutes_to_close(clock: dict) -> float:
    try:
        nc = datetime.fromisoformat(clock["next_close"])
        return (nc - datetime.now(nc.tzinfo)).total_seconds() / 60
    except Exception:
        return 0.0


def build(a, orders: list, clock: dict | None = None) -> list:
    """Turn plan orders {symbol, side, qty} into concrete order tickets."""
    clock = clock or a.clock()
    auction_ok = STYLE == "close" and _minutes_to_close(clock) > MOC_CUTOFF_MIN
    tickets = []
    closed = clock.get("is_open") is False
    for o in orders:
        # outside the session quotes are thin or empty: price queued orders
        # off the last trade (the close) instead
        q = {} if closed else (a.latest_quote(o["symbol"]) or {})
        last = a.latest_trade(o["symbol"])
        mid = (q["bid"] + q["ask"]) / 2 if q else last
        if not mid:
            continue
        whole = math.floor(o["qty"])
        frac = round(o["qty"] - whole, 3)
        base = {"symbol": o["symbol"], "side": o["side"], "ref_price": round(mid, 4),
                "bid": q.get("bid"), "ask": q.get("ask"),
                "spread_bps": round((q["ask"] - q["bid"]) / mid * 1e4, 1) if q else None}
        if auction_ok and whole >= 1:
            tickets.append({**base, "qty": whole, "type": "market", "tif": "cls",
                            "limit_price": None, "route": "closing auction"})
            rest = frac
        else:
            rest = o["qty"]
        if rest > 0 and rest * mid >= MIN_LIMIT_DOLLARS:
            far = (q.get("ask") or mid) if o["side"] == "buy" else (q.get("bid") or mid)
            buf, cap = LIMIT_BUFFER_BPS / 1e4, MAX_SLIP_BPS / 1e4
            if o["side"] == "buy":                     # through the ask, but never > mid + cap
                px = min(far * (1 + buf), mid * (1 + cap))
            else:                                      # through the bid, but never < mid - cap
                px = max(far * (1 - buf), mid * (1 - cap))
            tickets.append({**base, "qty": rest, "type": "limit", "tif": "day",
                            "limit_price": round(px, 2), "route": "marketable limit"})
    return tickets


def send(a, tickets: list, account: str, tag: str = "fund") -> list:
    """Submit tickets (sells first, so buys have the cash) and log each one."""
    STATE.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc)
    out = []
    for i, t in enumerate(sorted(tickets, key=lambda t: t["side"] != "sell")):
        coid = f"{tag}-{stamp:%Y%m%d%H%M}-{t['symbol'].replace('.', '')}-{i}"
        r = a.submit_order(t["symbol"], t["qty"], t["side"], type_=t["type"], tif=t["tif"],
                           limit_price=t["limit_price"], client_order_id=coid)
        rec = {**t, "account": account, "client_order_id": coid,
               "sent_at": stamp.isoformat(timespec="seconds"),
               "order_id": r.get("id"), "status": r.get("status"), "error": r.get("message")}
        with open(SENT_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        out.append(rec)
    return out
