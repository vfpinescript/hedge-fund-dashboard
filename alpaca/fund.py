"""
Fund rebalancer: trades ONE account to the fund allocator's book
(quant/research/allocator.py), replacing the three separate desks.

    ./venv/bin/python -m alpaca.fund            # preview (DRY_RUN=1 default)
    DRY_RUN=0 ./venv/bin/python -m alpaca.fund  # place the orders

Safety: preview by default; refuses to trade when the kill switch is on or the
account is past its drawdown limit (alpaca/guard.py); skips symbols Alpaca
won't let us short; never trades crypto (the fund has none); logs a heartbeat
for the watchdog. Shorts are whole shares (Alpaca rule) and a long-to-short
flip closes the whole position first; the opposite side opens on the next
run, once flat (Alpaca rejects it while any of the old position remains).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpaca.client import Alpaca
from alpaca.guard import heartbeat, trading_halted

DRY_RUN = os.environ.get("DRY_RUN", "1") == "1"
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from settings import setting  # noqa: E402

KEY_ENV = setting("fund", "key_env", env="FUND_KEY_ENV", default="ALPACA_API_KEY_ID")
SECRET_ENV = setting("fund", "secret_env", env="FUND_SECRET_ENV", default="ALPACA_API_SECRET_KEY")
MIN_TRADE_DOLLARS = float(setting("fund", "min_trade_dollars", env="FUND_MIN_TRADE", default=100))
# a run that starts after the close still queues its day limit orders for the
# next open, unless that open is more than this many hours away
QUEUE_MAX_HOURS = float(setting("fund", "queue_max_hours", env="FUND_QUEUE_MAX_HOURS", default=90))


def account() -> Alpaca:
    return Alpaca(key_env=KEY_ENV, secret_env=SECRET_ENV)


def _qty(q: float, whole: bool) -> float:
    return float(int(abs(q))) if whole else round(abs(q), 3)


def plan(a: Alpaca | None = None, book: dict | None = None) -> dict:
    from quant.research.allocator import target_weights
    a = a or account()
    book = book or target_weights()
    from quant.research.allocator import LIVE_PAIRS
    equity = float(a.account()["equity"])
    al = lambda s: s.replace("-", ".")                    # Yahoo GEF-B -> Alpaca GEF.B
    weights = {al(k): v for k, v in book["weights"].items()}
    pairs = [(al(x), al(y)) for x, y, *_ in LIVE_PAIRS]
    pos = {p["symbol"]: (float(p["qty"]), float(p["current_price"])) for p in a.positions()}
    orders, skipped = [], []
    prices = {}
    for sym in set(weights) | set(pos):
        prices[sym] = pos.get(sym, (0.0, None))[1] or a.latest_trade(sym)
        if not prices[sym]:
            skipped.append({"symbol": sym, "reason": "no price"})
        elif weights.get(sym, 0) < 0 and not a.asset(sym).get("shortable", False):
            skipped.append({"symbol": sym, "reason": "not shortable on Alpaca"})
            weights[sym] = 0.0
    bad = {x["symbol"] for x in skipped}
    for x, y in pairs:                                    # a pair trades both legs or neither
        if x in bad or y in bad:
            weights[x] = weights[y] = 0.0
            skipped.append({"symbol": f"{x}/{y}", "reason": "pair dropped: one leg untradeable"})
    for sym in sorted(set(weights) | set(pos)):
        w = weights.get(sym, 0.0)
        cur = pos.get(sym, (0.0, None))[0]
        px = prices.get(sym)
        if not px:
            continue
        want = w * equity / px
        if w < 0:
            want = -float(int(abs(want)))               # whole shares when short
        if abs(want - cur) * px < MIN_TRADE_DOLLARS and not (want == 0 and cur != 0):
            continue
        # (signed qty, whole shares?, exact?, wait for the close to fill first?)
        legs = []
        if cur > 0 > want or cur < 0 < want:
            # flip: close the WHOLE position (fractional part included), then
            # open the other side. Alpaca rejects the opening order while any
            # of the old position is still held or still has a pending close,
            # so the opening leg waits for the next run (execute() defers it).
            legs.append((-cur, False, True, False))
            legs.append((want, want < 0, False, True))
        elif want == 0:                                 # exit: sell exactly what is held, no dust
            legs.append((-cur, False, True, False))
        else:
            legs.append((want - cur, want < 0 or cur < 0, False, False))
        for d, whole, exact, after_close in legs:
            q = round(abs(d), 9) if exact else _qty(d, whole)
            if q > 0:
                o = {"symbol": sym, "side": "buy" if d > 0 else "sell",
                     "qty": q, "usd": round(q * px), "target_w": round(w, 4)}
                if after_close:
                    o["after_close"] = True
                orders.append(o)
    return {"equity": equity, "gross": book["gross"], "net": book["net"],
            "sleeve_budget": book["sleeve_budget"], "fund_scale": book["fund_scale"],
            "weights": weights, "n_orders": len(orders), "orders": orders,
            "skipped": skipped}


def _sendable(p: dict) -> list:
    """Orders to send now: the opening leg of a flip waits until the close has
    filled (it is planned again on the next run, once the position is flat)."""
    return [o for o in p["orders"] if not o.get("after_close")]


def execute(a: Alpaca | None = None) -> dict:
    a = a or account()
    p = plan(a)
    if DRY_RUN:
        from alpaca.execution import build
        p["dry_run"] = True
        p["deferred"] = [o for o in p["orders"] if o.get("after_close")]
        p["tickets"] = build(a, _sendable(p))          # how they WOULD be sent
        return p
    halt = trading_halted(a)
    if halt:
        p.update(dry_run=False, halted=True, halt_reason=halt)
        return p
    clock = a.clock()
    if not clock.get("is_open"):
        # GitHub often starts scheduled runs hours late, after the close. Day
        # limit orders sent now are queued by Alpaca for the next session, so
        # send them unless the next open is far away (long holiday break).
        from datetime import datetime, timezone
        try:
            gap_h = (datetime.fromisoformat(clock["next_open"])
                     - datetime.now(timezone.utc)).total_seconds() / 3600
        except Exception:
            gap_h = None
        if gap_h is None or gap_h > QUEUE_MAX_HOURS:
            p.update(dry_run=False, submitted=[], note="market closed, next open too far, nothing sent")
            return p
        p["queued_for_next_open"] = round(gap_h, 1)
    from alpaca.execution import build, send
    # cancel our own still-open orders (e.g. this morning's closing-auction
    # orders) first, so a second run replaces them instead of doubling them
    stale = [o for o in a.orders(status="open", limit=500)
             if str(o.get("client_order_id", "")).startswith("fund-")]
    for o in stale:
        a.cancel_order(o["id"])
    if stale:
        import time
        time.sleep(3)
        a = account()                                    # fresh view after cancels
        p = plan(a)
    p["cancelled_stale"] = len(stale)
    p["deferred"] = [o for o in p["orders"] if o.get("after_close")]
    sent = send(a, build(a, _sendable(p), clock), account="MAIN", tag="fund")
    p.update(dry_run=False, submitted=sent)
    return p


if __name__ == "__main__":
    try:
        _res = execute()
        heartbeat("fund", _res)
    except Exception as _e:
        heartbeat("fund", error=repr(_e))
        raise
    print(json.dumps({k: v for k, v in _res.items() if k != "weights"}, indent=2))
