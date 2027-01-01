"""
Account monitor: the watchdog that would have caught the Oct-8 silent stop.

Runs on its own schedule, separate from the rebalancer, and checks every paper
account for three things:
  1. Drawdown from the account's peak equity. WARN past DD_WARN (5%); past
     DD_KILL (15%) it also switches on the kill switch so rebalancers stop.
  2. Drift: how far the account has wandered from what its strategy wants to
     hold right now (dollars the plan would need to trade / equity). Large drift
     means the rebalancer is not running or its orders are not filling.
  3. Heartbeat: when each rebalancer last ran, and whether that run errored or
     was halted. Missing or stale = the automation has stopped.
It prints a report, writes data_cache/monitor_status.json for the dashboard and
exits with code 2 when anything needs attention (so a scheduled GitHub job
fails, and GitHub emails you). Optional phone push via ntfy.sh if NTFY_TOPIC is
set. The monitor never places orders.

Set REBALANCER_PAUSED=1 while you have deliberately paused the rebalancer, so a
stale heartbeat is reported as expected instead of as an alert.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpaca.client import Alpaca
from alpaca import guard

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from settings import setting  # noqa: E402

DD_WARN = float(setting("risk", "dd_warn", env="DD_WARN", default=0.05))
DRIFT_WARN = float(setting("monitor", "drift_warn", env="DRIFT_WARN", default=0.25))
STALE_HOURS = float(setting("monitor", "stale_hours", env="STALE_HOURS", default=72))
PAUSED = os.environ.get("REBALANCER_PAUSED", "0") == "1"
STATUS_FILE = guard.STATE / "monitor_status.json"

ACCOUNTS = [
    # name, key env, secret env, heartbeat desk name
    ("MAIN",    "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "fund"),
    ("ALPACA2", "ALPACA2_KEY_ID",    "ALPACA2_SECRET",        None),   # retired
    ("ALPACA3", "ALPACA3_KEY_ID",    "ALPACA3_SECRET",        None),   # retired
]


def _plan_orders(name: str, a: Alpaca) -> list:
    """Orders this account's strategy would place right now (a dry plan)."""
    if name == "MAIN":                       # MAIN runs the fund allocator (step 2)
        from alpaca import fund
        return fund.plan(a).get("orders", [])
    # ALPACA2 / ALPACA3 are retired since step 2 (one fund book on MAIN):
    # their target is flat, so anything still held counts as drift.
    return [{"symbol": p["symbol"], "side": "sell" if float(p["qty"]) > 0 else "buy",
             "qty": abs(float(p["qty"]))} for p in a.positions()]


def _drift(name: str, a: Alpaca, equity: float) -> tuple[float | None, list]:
    try:
        orders = _plan_orders(name, a)
    except Exception as e:
        return None, [f"plan failed: {str(e)[:80]}"]
    px = {p["symbol"]: float(p["current_price"]) for p in a.positions()}
    # Orders already queued by the rebalancer (late GitHub runs queue day
    # orders for the next open) count as done: netting them out stops a false
    # "out of sync" alert between a late run and the next morning's fills.
    need = {}
    for o in orders:
        sym = o["symbol"].replace("/", "")
        need[sym] = need.get(sym, 0.0) + (1 if o["side"] == "buy" else -1) * abs(float(o["qty"]))
    if name == "MAIN":
        try:
            for o in a.orders(status="open", limit=500):
                if not str(o.get("client_order_id", "")).startswith("fund-"):
                    continue
                sym = o["symbol"].replace("/", "")
                left = float(o.get("qty") or 0) - float(o.get("filled_qty") or 0)
                need[sym] = need.get(sym, 0.0) - (1 if o["side"] == "buy" else -1) * left
        except Exception:
            pass
    notional, legs = 0.0, []
    for sym, q in need.items():
        if abs(q) < 1e-9:
            continue
        price = px.get(sym) or a.latest_trade(sym)
        if not price:
            continue
        usd = abs(q) * float(price)
        notional += usd
        legs.append(f"{'buy' if q > 0 else 'sell'} {sym} ${usd:,.0f}")
    return (notional / equity if equity else None), legs


def _hours_since(iso: str) -> float:
    t = datetime.fromisoformat(iso)
    return (datetime.now(timezone.utc) - t).total_seconds() / 3600


def check() -> dict:
    hb = json.loads(guard.HEARTBEAT.read_text()) if guard.HEARTBEAT.exists() else {}
    report = {"as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "kill_switch": guard.kill_switch_reason(), "paused": PAUSED,
              "accounts": [], "alerts": []}
    for name, k, s, desk in ACCOUNTS:
        row = {"account": name, "issues": []}
        if desk is None and not (os.getenv(k) and os.getenv(s)):
            # retired account whose keys are not configured here (e.g. GitHub): nothing to watch
            row["heartbeat"] = "retired, not checked (no keys configured)"
            report["accounts"].append(row)
            continue
        try:
            a = Alpaca(key_env=k, secret_env=s)
            cur, peak, dd = guard.drawdown_from_peak(a)
            row.update(equity=round(cur, 2), peak=round(peak, 2), drawdown=round(dd, 4))
            if dd <= -guard.DD_KILL:
                row["issues"].append(f"drawdown {dd:.1%} from peak breaches the {guard.DD_KILL:.0%} hard limit")
                if desk and not guard.kill_switch_reason():   # retired accounts can't halt the fund
                    guard.set_kill_switch(f"{name} drawdown {dd:.1%}")
                    report["kill_switch"] = guard.kill_switch_reason()
            elif dd <= -DD_WARN:
                row["issues"].append(f"drawdown {dd:.1%} from peak ${peak:,.0f}")
            drift, legs = _drift(name, a, cur)
            row["drift"] = None if drift is None else round(drift, 3)
            row["pending_trades"] = legs[:8]
            if drift is None:
                row["issues"].append(legs[0] if legs else "could not compute drift")
            elif drift > DRIFT_WARN and not (desk and PAUSED):   # paused on purpose: drift is expected
                row["issues"].append(f"out of sync with its strategy: {drift:.0%} of equity would need to trade"
                                     if desk else f"retired account still holds {drift:.0%} of equity in positions")
        except Exception as e:
            row["issues"].append(f"account check failed: {str(e)[:100]}")
        h = hb.get(desk) if desk else None
        if desk is None:
            row["heartbeat"] = "retired (should be empty)"
        elif not h:
            row["heartbeat"] = "never recorded"
            if not PAUSED:
                row["issues"].append("rebalancer has never logged a run")
        else:
            age = _hours_since(h["last_run"])
            row["heartbeat"] = f"{age:.0f}h ago, {h['status']}, {'preview' if h['dry_run'] else 'live'}"
            if age > STALE_HOURS and not PAUSED:
                row["issues"].append(f"rebalancer last ran {age:.0f}h ago (stale)")
            if h["status"] == "error":
                row["issues"].append(f"last run errored: {h.get('error')}")
            if h["status"] == "halted":
                row["issues"].append(f"last run halted: {h.get('halt_reason')}")
            if h.get("n_order_errors"):
                row["issues"].append(f"{h['n_order_errors']} orders were rejected last run")
        report["accounts"].append(row)
        report["alerts"] += [f"{name}: {i}" for i in row["issues"]]
    try:                                     # execution quality (alpaca/fills.py)
        from alpaca import fills
        fills.sync()
        ex = fills.report(last=40)
        report["execution"] = ex
        if ex["n"] >= 10 and ex["avg_cost_vs_close_bps"] > 2 * ex["assumed_bps"]:
            report["alerts"].append(
                f"execution: last {ex['n']} fills cost {ex['avg_cost_vs_close_bps']} bps vs the close, "
                f"over 2x the {ex['assumed_bps']} bps the backtest assumes")
    except Exception as e:
        report["execution"] = {"error": str(e)[:100]}
    if report["kill_switch"]:
        report["alerts"].insert(0, f"KILL SWITCH ON: {report['kill_switch']}")
    report["status"] = "ALERT" if report["alerts"] else "OK"
    return report


def notify(report: dict) -> None:
    topic = os.environ.get("NTFY_TOPIC")
    if not topic or report["status"] == "OK":
        return
    try:
        import requests
        body = "\n".join(report["alerts"][:10])
        requests.post(f"https://ntfy.sh/{topic}", data=body.encode(),
                      headers={"Title": "Hedge fund monitor: ALERT", "Priority": "high"},
                      timeout=15)
    except Exception:
        pass


def main() -> int:
    report = check()
    guard.STATE.mkdir(exist_ok=True)
    STATUS_FILE.write_text(json.dumps(report, indent=1))
    print(f"MONITOR {report['status']}  ({report['as_of']})")
    for r in report["accounts"]:
        dd = f"{r['drawdown']:.1%}" if "drawdown" in r else "n/a"
        dr = f"{r['drift']:.0%}" if r.get("drift") is not None else "n/a"
        print(f"  {r['account']:8} equity ${r.get('equity', 0):>10,.0f}  dd {dd:>7}  drift {dr:>5}  heartbeat: {r.get('heartbeat')}")
    for a in report["alerts"]:
        print(f"  ! {a}")
    notify(report)
    return 2 if report["status"] != "OK" else 0


if __name__ == "__main__":
    sys.exit(main())
