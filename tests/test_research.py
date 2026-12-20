"""Regression tests for bugs found in steps 2 and 3, plus allocator and lockbox."""
import json

import numpy as np
import pandas as pd
import pytest

from quant.research import composites, allocator, validation


def test_risk_parity_never_holds_more_than_its_capital(monkeypatch):
    """Step-2 bug: a missing price on a rebalance day left a stale weight, so the
    book held up to 2x. With weights <= 1x, a day's return can never exceed the
    biggest single-asset move."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=600)
    panel = pd.DataFrame(rng.normal(0, 0.01, (600, 3)), index=idx, columns=list("ABC"))
    panel.iloc[::21, 1] = np.nan                       # B missing on every rebalance day
    monkeypatch.setattr(composites, "_load_panel", lambda s, b=None: panel)
    monkeypatch.setattr(composites, "_spy_bench", lambda i: pd.Series(0.0, index=i))
    strat, _ = composites.risk_parity(symbols=list("ABC"))
    worst = panel.abs().max(axis=1).reindex(strat.index)
    assert (strat.abs() <= worst + 1e-12).all()


def _cached_frame(days):
    idx = pd.DatetimeIndex(days, name="date")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.linspace(10, 11, len(idx)),
                         "volume": 1.0}, index=idx)


@pytest.mark.parametrize("sym,keeps_weekends", [("SPY", False), ("BTC-USD", True)])
def test_weekend_bars_dropped_except_crypto(tmp_path, monkeypatch, sym, keeps_weekends):
    """Step-2 bug: the LSE feed had bogus Saturday bars for ~70 stocks/ETFs."""
    from quant.data import loader
    monkeypatch.setattr(loader, "_CACHE_DIR", tmp_path)
    days = pd.date_range("2024-01-01", periods=120, freq="D")        # includes weekends
    _cached_frame(days).to_parquet(tmp_path / f"{loader.to_yahoo(sym)}_1d_tr.parquet")
    df = loader.load_ohlcv(sym, bars=1000, clean=False)
    has_weekend = (pd.to_datetime(df.index).dayofweek >= 5).any()
    assert has_weekend == keeps_weekends


def test_erc_gives_equal_risk_contributions():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4))
    cov = np.cov(x.T)
    w = allocator.erc(cov)
    rc = w * (cov @ w)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert rc.std() / rc.mean() < 1e-3


def test_lockbox_voids_on_code_change_and_waits_otherwise(tmp_path, monkeypatch):
    f = tmp_path / "shortlist.json"
    monkeypatch.setattr(validation, "SHORTLIST", f)
    rules = {"review_after_trading_days": 126, "fail_if_max_dd_worse_than": -0.12,
             "fail_if_sharpe_below": 0.0, "fail_if_vol_above": 0.12}
    fund = pd.Series(0.0004, index=pd.bdate_range("2026-12-01", periods=30))
    f.write_text(json.dumps({"frozen_on": "2026-12-10", "code_hash": "not-the-hash", "rules": rules}))
    assert validation.lockbox(fund)["status"].startswith("VOID")
    f.write_text(json.dumps({"frozen_on": "2026-12-10", "code_hash": validation.code_hash(), "rules": rules}))
    assert validation.lockbox(fund)["status"].startswith("PENDING")


def test_frozen_shortlist_matches_current_code():
    """Fails if strategy code changed after the freeze: that voids the lockbox,
    which must be a deliberate, visible decision."""
    spec = json.loads(validation.SHORTLIST.read_text())
    assert spec["code_hash"] == validation.code_hash()
