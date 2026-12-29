"""Kill switch, drawdown limit, heartbeat: the controls that stop trading."""
import pytest
import json

from alpaca import guard


def test_kill_switch_file_halts_and_clears(state, fake):
    a = fake(equity=10_000, history=[10_000])
    assert guard.trading_halted(a) is None
    guard.set_kill_switch("test")
    assert "kill switch" in guard.trading_halted(a)
    guard.clear_kill_switch()
    assert guard.trading_halted(a) is None


def test_kill_switch_env(state, fake, monkeypatch):
    monkeypatch.setenv("KILL_SWITCH", "1")
    assert guard.trading_halted(fake(history=[10_000])) == "KILL_SWITCH=1 is set"


def test_drawdown_limit(state, fake, monkeypatch):
    monkeypatch.setattr(guard, "DD_KILL", 0.15)
    assert guard.trading_halted(fake(equity=9_000, history=[10_000, 9_500])) is None   # -10%
    msg = guard.trading_halted(fake(equity=8_000, history=[10_000, 9_000]))           # -20%
    assert msg and "hard limit" in msg


def test_failed_drawdown_check_does_not_block(state, fake):
    class Broken(fake):
        def portfolio_history(self, *a, **k):
            raise RuntimeError("api down")
    assert guard.trading_halted(Broken()) is None


def test_heartbeat_records_runs(state):
    guard.heartbeat("fund", {"dry_run": False, "orders": [1, 2],
                             "submitted": [{"error": None}, {"error": "rejected"}]})
    guard.heartbeat("other", error="boom")
    hb = json.loads((state / "heartbeat.json").read_text())
    assert hb["fund"]["status"] == "ok" and hb["fund"]["n_order_errors"] == 1
    assert hb["other"]["status"] == "error"


def test_drawdown_counts_only_from_dd_since(fake, monkeypatch):
    from datetime import datetime, timezone
    day = lambda d: datetime(2026, 12, d, tzinfo=timezone.utc).timestamp()
    a = fake()
    a.portfolio_history = lambda **k: {"equity": [50_000, 44_000, 43_800],
                                       "timestamp": [day(1), day(21), day(22)]}
    a.account = lambda: {"equity": "43000"}
    monkeypatch.setattr(guard, "DD_SINCE", "2026-12-22")
    cur, peak, dd = guard.drawdown_from_peak(a)
    assert peak == 43_800 and round(dd, 4) == round(43_000 / 43_800 - 1, 4)
    monkeypatch.setattr(guard, "DD_SINCE", "")
    assert guard.drawdown_from_peak(a)[1] == 50_000


def test_late_run_queues_for_next_open(state, fake, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from alpaca import fund
    monkeypatch.setattr(fund, "DRY_RUN", False)
    a = fake()
    a.orders = lambda **k: []
    soon = (datetime.now(timezone.utc) + timedelta(hours=10)).isoformat()
    far = (datetime.now(timezone.utc) + timedelta(hours=200)).isoformat()
    monkeypatch.setattr(fund, "account", lambda: a)
    monkeypatch.setattr(fund, "plan", lambda a_, book=None: {"orders": []})
    monkeypatch.setattr(fund, "trading_halted", lambda a_: None)
    import alpaca.execution as ex
    monkeypatch.setattr(ex, "send", lambda *x, **k: [])
    a.clock = lambda: {"is_open": False, "next_open": soon, "next_close": soon}
    assert fund.execute()["queued_for_next_open"] == pytest.approx(10, abs=0.1)
    a.clock = lambda: {"is_open": False, "next_open": far, "next_close": far}
    assert "too far" in fund.execute()["note"]
