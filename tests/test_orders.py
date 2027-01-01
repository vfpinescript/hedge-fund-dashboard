"""Fund order planning and order routing: the rules that protect real orders."""
import pytest

from alpaca import fund, execution
from alpaca.fills import _bps


def _book(w):
    return {"weights": w, "gross": sum(abs(x) for x in w.values()), "net": sum(w.values()),
            "sleeve_budget": {}, "fund_scale": 1.0}


def _orders(p, sym):
    return [o for o in p["orders"] if o["symbol"] == sym]


def test_pair_dropped_when_one_leg_cannot_be_shorted(fake, monkeypatch):
    # the pairs sleeve is out of the fund (2026-12-29) but the both-legs-or-neither
    # safety rule stays, in case a pair is ever added back
    from quant.research import allocator
    monkeypatch.setattr(allocator, "LIVE_PAIRS", [("GEF", "GEF-B", 20.0, 1.0)])
    a = fake(prices={"GEF": 50, "GEF.B": 50, "SPY": 500}, unshortable={"GEF.B"})
    p = fund.plan(a, _book({"GEF": 0.1, "GEF-B": -0.1, "SPY": 0.2}))
    assert not _orders(p, "GEF") and not _orders(p, "GEF.B")     # no naked half-pair
    assert _orders(p, "SPY")[0]["side"] == "buy"
    assert any("pair dropped" in s["reason"] for s in p["skipped"])


def test_shorts_are_whole_shares(fake):
    a = fake(equity=10_000, prices={"GOOGL": 97, "GOOG": 97})
    p = fund.plan(a, _book({"GOOGL": -0.15, "GOOG": 0.15}))
    short = _orders(p, "GOOGL")[0]
    assert short["side"] == "sell" and short["qty"] == int(short["qty"])


def test_long_to_short_flip_is_two_orders(fake):
    a = fake(equity=10_000, positions={"FXY": 10}, prices={"FXY": 50})
    p = fund.plan(a, _book({"FXY": -0.1}))
    legs = _orders(p, "FXY")
    assert [(o["side"], o["qty"]) for o in legs] == [("sell", 10.0), ("sell", 20.0)]


def test_flip_closes_fractional_long_exactly_and_defers_the_short(fake):
    # 2026-12-31: closing 42 of 42.916 HYG left 0.916 held, so Alpaca rejected
    # the 103-share short. The close must be exact and the short must wait.
    a = fake(equity=10_000, positions={"HYG": 42.916}, prices={"HYG": 75})
    p = fund.plan(a, _book({"HYG": -0.5}))
    close, open_ = _orders(p, "HYG")
    assert (close["side"], close["qty"]) == ("sell", 42.916) and not close.get("after_close")
    assert open_["side"] == "sell" and open_["after_close"] and open_["qty"] == int(open_["qty"])
    assert fund._sendable(p) == [close]


def test_exit_sells_exact_fractional_position(fake):
    a = fake(positions={"USO": 1.8893}, prices={"USO": 130, "SPY": 500})
    p = fund.plan(a, _book({"SPY": 0.1}))
    assert _orders(p, "USO")[0]["qty"] == 1.8893


def test_monitor_counts_queued_orders_as_done(fake, monkeypatch):
    from alpaca import monitor
    monkeypatch.setattr(monitor, "_plan_orders", lambda name, a: [
        {"symbol": "SPY", "side": "buy", "qty": 10}, {"symbol": "TLT", "side": "sell", "qty": 5}])
    queued = [{"symbol": "SPY", "side": "buy", "qty": "10", "filled_qty": "0",
               "client_order_id": "fund-202612312234-SPY-0"},
              {"symbol": "TLT", "side": "sell", "qty": "5", "filled_qty": "2",
               "client_order_id": "fund-202612312234-TLT-1"},
              {"symbol": "TLT", "side": "sell", "qty": "5", "filled_qty": "0",
               "client_order_id": "manual-order"}]                      # not the fund's: ignored
    a = fake(equity=10_000, prices={"SPY": 500, "TLT": 100}, open_orders=queued)
    drift, legs = monitor._drift("MAIN", a, 10_000)
    assert legs == ["sell TLT $200"] and drift == 0.02


def test_positions_outside_the_book_are_closed(fake):
    a = fake(positions={"BTCUSD": 0.5}, prices={"BTCUSD": 60_000, "SPY": 500})
    p = fund.plan(a, _book({"SPY": 0.1}))
    assert _orders(p, "BTCUSD")[0] == {**_orders(p, "BTCUSD")[0], "side": "sell", "qty": 0.5}


def test_auction_for_whole_shares_limit_for_fraction(fake, monkeypatch):
    monkeypatch.setattr(execution, "STYLE", "close")
    a = fake(prices={"SPY": 100}, quotes={"SPY": {"bid": 99.95, "ask": 100.05}})
    t = execution.build(a, [{"symbol": "SPY", "side": "buy", "qty": 10.5}])
    assert [x["route"] for x in t] == ["closing auction", "marketable limit"]
    assert t[0]["qty"] == 10 and t[0]["tif"] == "cls"
    assert t[1]["limit_price"] == pytest.approx(100.05 * 1.002, abs=0.01)


def test_limit_style_sends_everything_as_limits(fake, monkeypatch):
    monkeypatch.setattr(execution, "STYLE", "limit")
    a = fake(prices={"SPY": 100}, quotes={"SPY": {"bid": 99.95, "ask": 100.05}})
    t = execution.build(a, [{"symbol": "SPY", "side": "buy", "qty": 10.5}])
    assert all(x["route"] == "marketable limit" for x in t)
    assert sum(x["qty"] for x in t) == pytest.approx(10.5)


def test_limit_never_far_from_mid_on_wide_quote(fake):
    a = fake(prices={"DBC": 100}, quotes={"DBC": {"bid": 94, "ask": 106}})
    buy = execution.build(a, [{"symbol": "DBC", "side": "buy", "qty": 0.6}])[0]
    sell = execution.build(a, [{"symbol": "DBC", "side": "sell", "qty": 0.6}])[0]
    assert buy["limit_price"] <= 100 * 1.003 + 0.01
    assert sell["limit_price"] >= 100 * 0.997 - 0.01


def test_too_late_for_auction_uses_limits(fake, monkeypatch):
    monkeypatch.setattr(execution, "STYLE", "close")
    a = fake(prices={"SPY": 100}, quotes={"SPY": {"bid": 99.95, "ask": 100.05}}, minutes_to_close=5)
    t = execution.build(a, [{"symbol": "SPY", "side": "buy", "qty": 10}])
    assert [x["route"] for x in t] == ["marketable limit"]


def test_send_logs_every_order_sells_first(state, fake):
    a = fake()
    tickets = [{"symbol": "SPY", "side": "buy", "qty": 1, "type": "market", "tif": "cls",
                "limit_price": None, "ref_price": 100},
               {"symbol": "TLT", "side": "sell", "qty": 1, "type": "market", "tif": "cls",
                "limit_price": None, "ref_price": 90}]
    out = execution.send(a, tickets, account="TEST")
    assert [s["symbol"] for s in a.sent] == ["TLT", "SPY"]
    assert len((state / "orders_sent.jsonl").read_text().splitlines()) == 2
    assert all(o["client_order_id"].startswith("fund-") for o in out)


@pytest.mark.parametrize("side,fill,ref,expected", [
    ("buy", 101, 100, 100.0), ("sell", 99, 100, 100.0),
    ("buy", 99, 100, -100.0), ("sell", 100, 100, 0.0), ("buy", 100, None, None)])
def test_cost_sign_convention(side, fill, ref, expected):
    assert _bps(side, fill, ref) == expected


def test_closed_market_prices_off_last_trade(fake, monkeypatch):
    monkeypatch.setattr(execution, "STYLE", "limit")
    a = fake(prices={"SPY": 100}, quotes={"SPY": {"bid": 1.0, "ask": 500.0}})
    t = execution.build(a, [{"symbol": "SPY", "side": "sell", "qty": 2}],
                        clock={"is_open": False, "next_close": "2030-01-01T16:00:00-05:00"})
    assert t[0]["ref_price"] == 100 and t[0]["limit_price"] == pytest.approx(99.8, abs=0.01)
