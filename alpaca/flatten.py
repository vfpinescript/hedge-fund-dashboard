"""
Flatten ALL paper accounts to cash: cancel every open order and close every
position (market orders) across the main book, ALPACA2 and ALPACA3.

Use this to stop the bleeding / reset before redeploying. DRY_RUN previews what
would close and places NOTHING; set DRY_RUN=0 to actually liquidate. Live
execution is the user's trigger.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alpaca.client import Alpaca, PAPER_BASE

DRY_RUN = os.environ.get("DRY_RUN", "1") != "0"
ACCOUNTS = [
    ("MAIN",    "ALPACA_API_KEY_ID",  "ALPACA_API_SECRET_KEY"),
    ("ALPACA2", "ALPACA2_KEY_ID",     "ALPACA2_SECRET"),
    ("ALPACA3", "ALPACA3_KEY_ID",     "ALPACA3_SECRET"),
]


def flatten(name: str, key_env: str, secret_env: str) -> dict:
    a = Alpaca(key_env=key_env, secret_env=secret_env)
    eq = float(a.account().get("equity", 0))
    positions = a.positions()
    open_orders = a.orders(status="open")
    plan = {
        "account": name, "equity": round(eq, 2),
        "open_orders_to_cancel": len(open_orders),
        "positions_to_close": [
            {"symbol": p["symbol"], "qty": float(p["qty"]),
             "market_value": round(float(p["market_value"]), 0),
             "unrealized_pl": round(float(p.get("unrealized_pl", 0)), 1)}
            for p in positions],
    }
    if DRY_RUN:
        plan["dry_run"] = True
        return plan
    # LIVE: cancel all open orders, then liquidate all positions at market
    try:
        requests.delete(f"{PAPER_BASE}/v2/orders", headers=a.h, timeout=30)
    except Exception as e:
        plan["cancel_error"] = str(e)[:100]
    r = requests.delete(f"{PAPER_BASE}/v2/positions", headers=a.h,
                        params={"cancel_orders": "true"}, timeout=90)
    try:
        body = r.json()
        plan["closed"] = [{"symbol": o.get("symbol"),
                           "status": (o.get("body") or {}).get("status") or o.get("status")}
                          for o in body] if isinstance(body, list) else body
    except Exception:
        plan["close_http_status"] = r.status_code
    plan["dry_run"] = False
    return plan


if __name__ == "__main__":
    out = [flatten(n, k, s) for n, k, s in ACCOUNTS]
    print(json.dumps(out, indent=2))
