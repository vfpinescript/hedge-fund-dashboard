"""Shared fixtures. Tests never touch the network or the real paper accounts."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def state(tmp_path, monkeypatch):
    """Point every state file (kill switch, heartbeat, order log) at a temp dir."""
    from alpaca import guard, execution
    monkeypatch.setattr(guard, "STATE", tmp_path)
    monkeypatch.setattr(guard, "KILL_FILE", tmp_path / "KILL_SWITCH")
    monkeypatch.setattr(guard, "HEARTBEAT", tmp_path / "heartbeat.json")
    monkeypatch.setattr(execution, "STATE", tmp_path)
    monkeypatch.setattr(execution, "SENT_LOG", tmp_path / "orders_sent.jsonl")
    monkeypatch.delenv("KILL_SWITCH", raising=False)
    return tmp_path


class FakeAlpaca:
    """Just enough of alpaca.client.Alpaca for planning and order building."""

    def __init__(self, equity=10_000.0, positions=None, prices=None, unshortable=(),
                 history=None, quotes=None, minutes_to_close=120, open_orders=None):
        self._equity = equity
        self._positions = positions or {}
        self._prices = prices or {}
        self._unshortable = set(unshortable)
        self._history = history or []
        self._quotes = quotes or {}
        self._mtc = minutes_to_close
        self._open = open_orders or []
        self.sent = []

    def account(self):
        return {"equity": str(self._equity)}

    def positions(self):
        return [{"symbol": s, "qty": str(q), "current_price": str(self._prices[s])}
                for s, q in self._positions.items()]

    def orders(self, status="all", limit=50):
        return list(self._open) if status in ("open", "all") else []

    def latest_trade(self, sym):
        return self._prices.get(sym)

    def latest_quote(self, sym):
        return self._quotes.get(sym)

    def asset(self, sym):
        return {"shortable": sym not in self._unshortable}

    def portfolio_history(self, period="1A", timeframe="1D"):
        return {"equity": self._history}

    def clock(self):
        from datetime import datetime, timedelta, timezone
        nc = datetime.now(timezone.utc) + timedelta(minutes=self._mtc)
        return {"is_open": True, "next_close": nc.isoformat()}

    def submit_order(self, symbol, qty, side, **kw):
        self.sent.append({"symbol": symbol, "qty": qty, "side": side, **kw})
        return {"id": f"id{len(self.sent)}", "status": "accepted"}


@pytest.fixture
def fake():
    return FakeAlpaca
