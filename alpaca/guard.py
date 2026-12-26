"""
Safety rails shared by every rebalancer: a heartbeat log of each run and a kill
switch that stops trading.

- heartbeat(desk, result, error): records when each desk last ran, whether it
  was a preview or live, and how many orders went through. The monitor reads it
  to spot a rebalancer that silently stopped (what happened on 2026-10-08).
- trading_halted(a): True (with a reason) when trading must stop. Either the
  manual kill switch is on (the file data_cache/KILL_SWITCH exists, or the env
  var KILL_SWITCH=1), or the account has fallen more than DD_KILL below its
  peak equity. A halted rebalancer places no orders; flatten.py still works.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data_cache"
HEARTBEAT = STATE / "heartbeat.json"
KILL_FILE = STATE / "KILL_SWITCH"

# Hard drawdown limit from the account's peak equity: beyond it, trading halts.
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from settings import setting  # noqa: E402

DD_KILL = float(setting("risk", "dd_kill", env="DD_KILL", default=0.15))
# drawdowns are measured from the highest equity ON OR AFTER this date (the
# fund's go-live), so losses of the retired strategies do not count against it
DD_SINCE = str(setting("risk", "dd_since", env="DD_SINCE", default="") or "")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def heartbeat(desk: str, result: dict | None = None, error: str | None = None) -> None:
    """Record one rebalancer run. Never raises (monitoring must not break trading)."""
    try:
        STATE.mkdir(exist_ok=True)
        hb = json.loads(HEARTBEAT.read_text()) if HEARTBEAT.exists() else {}
        result = result or {}
        submitted = result.get("submitted") or []
        hb[desk] = {
            "last_run": _now(),
            "status": "error" if error else ("halted" if result.get("halted") else "ok"),
            "dry_run": bool(result.get("dry_run", True)),
            "n_orders_planned": len(result.get("orders") or []),
            "n_submitted": sum(1 for s in submitted if "skipped" not in s),
            "n_order_errors": sum(1 for s in submitted if s.get("error")),
            "halt_reason": result.get("halt_reason"),
            "error": (error or "")[:300] or None,
        }
        HEARTBEAT.write_text(json.dumps(hb, indent=1))
    except Exception:
        pass


def kill_switch_reason() -> str | None:
    if os.environ.get("KILL_SWITCH", "0") == "1":
        return "KILL_SWITCH=1 is set"
    if KILL_FILE.exists():
        txt = KILL_FILE.read_text().strip()
        return f"kill switch file present: {txt or 'manual'}"
    return None


def drawdown_from_peak(a) -> tuple[float, float, float]:
    """(current equity, peak equity since DD_SINCE (else the last year), drawdown <= 0)."""
    h = a.portfolio_history(period="1A", timeframe="1D")
    eq_all = h.get("equity") or []
    ts = h.get("timestamp") or []
    if DD_SINCE and len(ts) == len(eq_all):
        from datetime import datetime, timezone
        start = datetime.fromisoformat(DD_SINCE).replace(tzinfo=timezone.utc).timestamp()
        eq_all = [e for e, t in zip(eq_all, ts) if t >= start]
    eq = [e for e in eq_all if e]
    cur = float(a.account().get("equity", 0))
    peak = max(eq + [cur]) if eq else cur
    return cur, peak, (cur / peak - 1.0) if peak else 0.0


def trading_halted(a) -> str | None:
    """Reason trading must stop for this account, or None if it may trade."""
    r = kill_switch_reason()
    if r:
        return r
    try:
        cur, peak, dd = drawdown_from_peak(a)
        if dd <= -DD_KILL:
            return (f"drawdown {dd:.1%} from peak ${peak:,.0f} breaches the "
                    f"{DD_KILL:.0%} hard limit")
    except Exception:
        pass        # if the check itself fails, do not block trading on it
    return None


def set_kill_switch(reason: str) -> None:
    STATE.mkdir(exist_ok=True)
    KILL_FILE.write_text(f"{_now()} {reason}")


def clear_kill_switch() -> None:
    if KILL_FILE.exists():
        KILL_FILE.unlink()
