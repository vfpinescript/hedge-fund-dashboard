"""
Survivorship test: how much do our stock strategies owe to hindsight?

Our single-stock lists (e.g. XSEC_UNIVERSE: AAPL, NVDA, ...) were picked in 2026,
so they only contain companies that survived and grew. This module rebuilds the
same strategy where, on every rebalance date, it may only choose from companies
that were ACTUALLY in the S&P 500 on that date (quant/data/sp500_ticker_start_end.csv,
public dataset github.com/fja05680/sp500, every member since 1996 incl. those
later removed or delisted).

Free data still has a hole: Yahoo has no prices for most delisted companies.
`coverage` reports, for each date, the share of that day's members we could
price. The missing ones are mostly the failures, so even the point-in-time
result is still somewhat flattered; the report says by how much coverage falls.
Tickers reused by a later company are another known caveat.

This module re-implements cross-sectional 12-1 momentum (same rules as
composites.xsec_momentum) so the frozen strategy code is not touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEMBERS_CSV = HERE.parent / "data" / "sp500_ticker_start_end.csv"
OUT = HERE.parents[1] / "data_cache" / "survivorship_report.json"
COST = 5.0 / 1e4


def membership() -> pd.DataFrame:
    m = pd.read_csv(MEMBERS_CSV, parse_dates=["start_date", "end_date"])
    m["end_date"] = m["end_date"].fillna(pd.Timestamp("2100-01-01"))
    m["yahoo"] = m["ticker"].str.replace(".", "-", regex=False)
    return m


def member_mask(m: pd.DataFrame, index: pd.DatetimeIndex, cols) -> pd.DataFrame:
    """True where a ticker was an S&P 500 member on that date."""
    mask = pd.DataFrame(False, index=index, columns=cols)
    for _, r in m[m["yahoo"].isin(cols)].iterrows():
        mask.loc[(index >= r.start_date) & (index < r.end_date), r.yahoo] = True
    return mask


def load_returns(tickers, start="2004-01-01") -> pd.DataFrame:
    from quant.data.loader import load_ohlcv
    cols = {}
    for t in tickers:
        try:
            c = load_ohlcv(t, bars=100_000, clean=False)["close"]
        except Exception:
            continue
        c.index = pd.to_datetime(c.index)
        cols[t] = c[c.index >= start].pct_change()
    return pd.DataFrame(cols).sort_index()


def xsec_mom(panel: pd.DataFrame, eligible: pd.DataFrame, lookback=252, skip=21,
             hold=21, frac=0.33) -> pd.Series:
    close = (1 + panel.fillna(0)).cumprod()
    mom = close.shift(skip) / close.shift(lookback) - 1.0
    pos = pd.DataFrame(np.nan, index=panel.index, columns=panel.columns)
    for dt in panel.index[lookback::hold]:
        ok = eligible.loc[dt] & mom.loc[dt].notna() & panel.loc[dt].notna()
        row = mom.loc[dt][ok]
        pos.loc[dt] = 0.0
        if len(row) < 8:
            continue
        k = max(1, int(len(row) * frac))
        pos.loc[dt, row.nlargest(k).index] = 1.0 / k
        pos.loc[dt, row.nsmallest(k).index] = -1.0 / k
    pos = pos.ffill().fillna(0.0)
    pos = pos.where(panel.notna(), 0.0)           # a name that stops trading drops out
    gross = (pos.shift(1) * panel.fillna(0)).sum(axis=1)
    turn = pos.diff().abs().sum(axis=1).fillna(0.0)
    return (gross - turn * COST).iloc[lookback:]


def _stats(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    return {"cagr": round(float(eq.iloc[-1] ** (252 / len(r)) - 1), 4),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(252)), 2),
            "max_dd": round(float((eq / eq.cummax() - 1).min()), 3)}


def run(start="2004-01-01") -> dict:
    from quant.research.composites import XSEC_UNIVERSE
    m = membership()
    m = m[m["end_date"] > pd.Timestamp(start)]
    pit = load_returns(sorted(set(m["yahoo"])), start)
    mask = member_mask(m, pit.index, pit.columns)
    n_members = member_mask(m, pit.index, sorted(set(m["yahoo"]))).sum(axis=1)
    priced = (mask & pit.notna()).sum(axis=1)
    coverage = (priced / n_members).resample("YE").mean()

    hind = pit.reindex(columns=[t for t in XSEC_UNIVERSE if t in pit.columns])
    hind_elig = pd.DataFrame(True, index=hind.index, columns=hind.columns)
    res = {
        "hindsight_54_megacaps": _stats(xsec_mom(hind, hind_elig)),
        "point_in_time_sp500": _stats(xsec_mom(pit, mask)),
        "buy_hold_hindsight_54": _stats(hind.mean(axis=1).iloc[252:]),
        "buy_hold_point_in_time": _stats(pit.where(mask).mean(axis=1).iloc[252:]),
        "tickers_in_history": int(len(set(m["yahoo"]))),
        "tickers_priced": int(pit.shape[1]),
        "coverage_by_year": {str(k.year): round(float(v), 3) for k, v in coverage.items()},
    }
    OUT.write_text(json.dumps(res, indent=1))
    return res
