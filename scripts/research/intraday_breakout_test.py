"""
Intraday breakout test (research only; RESEARCH_IDEAS.md item 3).

Zarattini, Aziz and Barbon (2024), "Beat the Market: An Effective Intraday
Momentum Strategy for S&P500 ETF (SPY)". The paper's rules, unchanged (one
trial, nothing tuned):
  - noise band at each time of day: average |price / open - 1| at that time
    over the previous 14 days;
  - upper = max(open, yesterday's close) x (1 + band),
    lower = min(open, yesterday's close) x (1 - band);
  - checked every 30 minutes from 10:00: go long above the upper band, short
    below the lower band; trailing stop at the band or the day's VWAP,
    whichever is tighter; always flat by the close;
  - size: 2% target daily vol / SPY's 14-day daily vol, at most 4x;
  - costs: $0.0035 commission + $0.001 slippage per share (the paper's), then
    stressed at 1 and 2 basis points per trade side.
Honest frictions added: a decision made on the 30-minute close is filled at
the NEXT bar's open, and the strategy's idle cash is assumed to earn T-bills,
so its daily P&L is already its return above T-bills.

Data: Alpaca consolidated (SIP) 30-minute SPY bars, 2016 on (free tier).
Key period: after publication (May 2024), which nobody could have traded
knowingly before.

    ./venv/bin/python scripts/research/intraday_breakout_test.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "data_cache" / "spy_30min.csv"
LOOKBACK, TARGET_VOL, MAX_LEV = 14, 0.02, 4.0
COMM, SLIP = 0.0035, 0.001


def fetch() -> pd.DataFrame:
    from alpaca.client import Alpaca
    h, rows, tok = Alpaca().h, [], None
    while True:
        p = {"symbols": "SPY", "timeframe": "30Min", "start": "2016-01-01", "limit": 10000,
             "feed": "sip", "adjustment": "all"}
        if tok:
            p["page_token"] = tok
        r = requests.get("https://data.alpaca.markets/v2/stocks/bars", headers=h, params=p, timeout=60).json()
        rows += r.get("bars", {}).get("SPY", [])
        tok = r.get("next_page_token")
        if not tok:
            break
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York")
    df = df.set_index("t")[["o", "h", "l", "c", "v", "vw"]]
    tm = df.index.strftime("%H:%M")
    df = df[(tm >= "09:30") & (tm < "16:00")]                   # regular session only
    df.to_csv(CACHE)
    return df


def load() -> pd.DataFrame:
    if CACHE.exists() and "--refresh" not in sys.argv:
        df = pd.read_csv(CACHE, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
        return df
    return fetch()


def simulate(df: pd.DataFrame, cost_bp: float | None = None) -> pd.Series:
    df = df.copy()
    df["day"] = df.index.date
    df["tm"] = df.index.strftime("%H:%M")
    days = [d for d, g in df.groupby("day") if len(g) == 13 and g["tm"].iloc[0] == "09:30"]
    df = df[df["day"].isin(set(days))]
    O = df.pivot(index="day", columns="tm", values="o")
    Cl = df.pivot(index="day", columns="tm", values="c")
    V = df.pivot(index="day", columns="tm", values="v")
    VW = df.pivot(index="day", columns="tm", values="vw")
    day_open, day_close = O["09:30"], Cl["15:30"]
    move = (Cl.div(day_open, axis=0) - 1).abs()
    band = move.shift(1).rolling(LOOKBACK).mean()               # previous 14 days only
    prev_close = day_close.shift(1)
    vol = (day_close / prev_close - 1).shift(1).rolling(LOOKBACK).std()
    lev = (TARGET_VOL / vol).clip(upper=MAX_LEV)
    vwap = (VW * V).cumsum(axis=1) / V.cumsum(axis=1)
    up_ref = np.maximum(day_open, prev_close)
    lo_ref = np.minimum(day_open, prev_close)
    cols = list(Cl.columns)                                      # bar starts 09:30 .. 15:30
    pnl = pd.Series(0.0, index=Cl.index)
    for d in Cl.index:
        if np.isnan(lev[d]) or band.loc[d].isna().any():
            pnl[d] = np.nan
            continue
        pos, ret, n_trades, L = 0, 0.0, 0, lev[d]
        for i, c in enumerate(cols[:-1]):                        # decide at bar close 10:00 .. 15:30
            px = Cl.loc[d, c]
            ub = up_ref[d] * (1 + band.loc[d, c]); lb = lo_ref[d] * (1 - band.loc[d, c])
            vw = vwap.loc[d, c]
            if pos == 1:
                new = 1 if px > max(ub, vw) else 0
            elif pos == -1:
                new = -1 if px < min(lb, vw) else 0
            else:
                new = 1 if px > ub else (-1 if px < lb else 0)
            if pos == 0 and new == 0 and False:
                pass
            nxt = cols[i + 1]
            fill = O.loc[d, nxt]                                 # filled at next bar's open
            if new != pos:
                n_trades += abs(new - pos)
            pos = new
            if pos:
                end = Cl.loc[d, nxt] if nxt != cols[-1] else day_close[d]
                ret += pos * L * (end / fill - 1)
                # mark next interval from this bar's close to the next decision
                fill_next = end
        if pos:
            n_trades += 1                                        # flat at the close
        if cost_bp is None:
            per_side = (COMM + SLIP) / day_open[d]
        else:
            per_side = cost_bp / 1e4
        pnl[d] = ret - n_trades * L * per_side
    return pnl.dropna()


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {"days": int(len(r)), "cagr": round(float(eq.iloc[-1] ** (1 / yrs) - 1), 4),
            "vol": round(float(r.std() * np.sqrt(252)), 4),
            "sharpe_above_tbills": round(float(r.mean() / r.std() * np.sqrt(252)), 2),
            "t_stat": round(float(r.mean() / r.std() * np.sqrt(len(r))), 2),
            "worst_drop": round(float((eq / eq.cummax() - 1).min()), 3),
            "pct_days_traded": round(float((r != 0).mean()), 2)}


def main():
    df = load()
    pub = pd.Timestamp("2024-05-10").date()
    out = {"data": f"Alpaca SIP 30-min SPY, {df.index[0].date()} to {df.index[-1].date()}",
           "rules": "paper's, unchanged; fill at next bar open"}
    for label, bp in (("paper_costs", None), ("1bp_per_side", 1.0), ("2bp_per_side", 2.0)):
        r = simulate(df, bp)
        r.index = pd.to_datetime(r.index)
        out[label] = {"before_publication": stats(r[r.index.date < pub]),
                      "after_publication": stats(r[r.index.date >= pub]),
                      "full": stats(r)}
        if label == "paper_costs":
            base = r
    from quant.research.composites import _returns
    spy = _returns("SPY").reindex(base.index).dropna()
    out["spy_same_days"] = {"full_sharpe_total": round(float(spy.mean() / spy.std() * np.sqrt(252)), 2),
                            "corr_with_strategy": round(float(base.reindex(spy.index).corr(spy)), 2)}
    from quant.research.allocator import backtest
    from quant.research.validation import excess_of
    f = excess_of(backtest(excess=False)).reindex(base.index).dropna()
    out["corr_with_fund"] = round(float(base.reindex(f.index).corr(f)), 2)
    (ROOT / "data_cache" / "intraday_breakout_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
