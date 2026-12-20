"""
Fill log + execution-cost report: what did each trade REALLY cost compared with
what the backtest assumed?

    ./venv/bin/python -m alpaca.fills          # sync fills, print the report

For every filled order on each paper account it stores (data_cache/fills.jsonl,
one line per order, never duplicated):
  - cost vs the official close of the fill day  (the backtest's price)
  - cost vs the decision price (quote mid when the order was sent; only for
    orders sent through alpaca/execution.py, which logs it)
Cost is in basis points, positive = worse than the reference (paid more on a
buy, received less on a sell). The backtest charges DEFAULT_COST_BPS (5 bps)
per side, so a healthy average sits at or below that.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpaca.client import Alpaca
from alpaca.guard import STATE
from alpaca.execution import SENT_LOG

FILLS = STATE / "fills.jsonl"
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from settings import setting  # noqa: E402

ASSUMED_BPS = float(setting("execution", "assumed_cost_bps", default=5.0))
SINCE = os.environ.get("FILLS_SINCE", "2026-06-01T00:00:00Z")
ACCOUNTS = [("MAIN", "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"),
            ("ALPACA2", "ALPACA2_KEY_ID", "ALPACA2_SECRET"),
            ("ALPACA3", "ALPACA3_KEY_ID", "ALPACA3_SECRET")]


def _read(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _bps(side: str, fill: float, ref: float | None) -> float | None:
    if not ref:
        return None
    d = (fill / ref - 1) * 1e4
    return round(d if side == "buy" else -d, 2)


def _official_close(a: Alpaca, symbol: str, day: str, cache: dict) -> float | None:
    if "/" in symbol or symbol.endswith("USD"):
        return None                                   # crypto has no official close
    if symbol not in cache:
        try:
            cache[symbol] = {b["t"][:10]: float(b["c"])
                             for b in a.daily_bars(symbol, days=250, adjustment="raw")}
        except Exception:
            cache[symbol] = {}
    return cache[symbol].get(day)


def sync() -> int:
    have = {f["order_id"] for f in _read(FILLS)}
    sent = {s["order_id"]: s for s in _read(SENT_LOG) if s.get("order_id")}
    new = 0
    for name, k, s in ACCOUNTS:
        try:
            a = Alpaca(key_env=k, secret_env=s)
            orders = a.closed_orders(after=SINCE)
        except Exception:
            continue
        closes = {}
        for o in orders if isinstance(orders, list) else []:
            if o.get("id") in have or not o.get("filled_avg_price") or float(o.get("filled_qty") or 0) == 0:
                continue
            fill = float(o["filled_avg_price"])
            day = (o.get("filled_at") or "")[:10]
            close = _official_close(a, o["symbol"], day, closes)
            dec = sent.get(o["id"], {})
            rec = {"order_id": o["id"], "account": name, "symbol": o["symbol"],
                   "side": o["side"], "qty": float(o["filled_qty"]), "fill": fill,
                   "notional": round(fill * float(o["filled_qty"]), 2),
                   "type": o.get("type"), "tif": o.get("time_in_force"),
                   "submitted_at": o.get("submitted_at"), "filled_at": o.get("filled_at"),
                   "close": close, "cost_vs_close_bps": _bps(o["side"], fill, close),
                   "decision": dec.get("ref_price"), "spread_bps": dec.get("spread_bps"),
                   "cost_vs_decision_bps": _bps(o["side"], fill, dec.get("ref_price"))}
            with open(FILLS, "a") as f:
                f.write(json.dumps(rec) + "\n")
            new += 1
    return new


def report(last: int | None = None) -> dict:
    rows = [r for r in _read(FILLS) if r.get("cost_vs_close_bps") is not None]
    rows = rows[-last:] if last else rows
    if not rows:
        return {"n": 0, "assumed_bps": ASSUMED_BPS}
    w = sum(r["notional"] for r in rows)
    avg = sum(r["cost_vs_close_bps"] * r["notional"] for r in rows) / w
    by_route = {}
    for r in rows:
        key = "closing auction" if r.get("tif") == "cls" else f"{r.get('type')} ({r.get('tif')})"
        b = by_route.setdefault(key, {"n": 0, "notional": 0.0, "_c": 0.0})
        b["n"] += 1
        b["notional"] += r["notional"]
        b["_c"] += r["cost_vs_close_bps"] * r["notional"]
    for b in by_route.values():
        b["avg_cost_bps"] = round(b.pop("_c") / b["notional"], 1) if b["notional"] else None
        b["notional"] = round(b["notional"])
    dec = [r for r in rows if r.get("cost_vs_decision_bps") is not None]
    worst = sorted(rows, key=lambda r: -r["cost_vs_close_bps"])[:5]
    return {"n": len(rows), "notional": round(w), "assumed_bps": ASSUMED_BPS,
            "avg_cost_vs_close_bps": round(avg, 1),
            "avg_cost_vs_decision_bps": (round(sum(r["cost_vs_decision_bps"] for r in dec) / len(dec), 1)
                                         if dec else None),
            "by_route": by_route,
            "worst": [{k: r[k] for k in ("account", "symbol", "side", "filled_at", "fill", "close",
                                         "cost_vs_close_bps")} for r in worst]}


def main():
    n = sync()
    rep = report()
    (STATE / "execution_report.json").write_text(json.dumps(rep, indent=1))
    print(f"new fills logged: {n}")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
