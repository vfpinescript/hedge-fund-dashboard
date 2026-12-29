"""
Strategy factory: generate thousands of rule-based strategies across the
trading universe and test them honestly (research only, not the fund).

PRE-REGISTERED (fixed before the first run, 2026-12-29):
  Universe   the fund's ETFs (trend, risk-parity and tech baskets) plus the 54
             large stocks in XSEC_UNIVERSE. The stocks are today's large caps,
             so long-only stock results carry survivorship bias; every result is
             therefore also compared with buying and holding the same asset.
  Families   15 textbook families x a few settings each, long-only and
             long/short where it makes sense (see FAMILIES below). Every
             variant counts as one trial.
  Timing     signal at close t, position held over day t+1 (no look-ahead).
  Costs      the project's cost per unit of turnover (composites.COST), borrow
             on shorts (0.5%/yr), idle cash earns T-bills. Returns are measured
             above T-bills: long = r - rf, flat = 0, short = -r - borrow.
  Split      SELECT on 2005-01-01 to 2018-12-31 only. HOLDOUT 2019-01-01 to the
             latest data is never used for selection. (Caveat: earlier project
             research did look at these years, so the holdout is clean for this
             factory but not for the project as a whole.)
  Selection  a strategy is a CANDIDATE if its in-sample Deflated Sharpe Ratio,
             deflated for the total number of trials, is >= 0.95. A candidate
             WORKS if, in the holdout, its Sharpe is > 0 AND it beats buying and
             holding the same asset (higher Sharpe above T-bills).
  Diagnostics  rank correlation of in-sample vs holdout Sharpe over all
             trials (does past performance predict future at all?), and the
             median holdout Sharpe by family vs buy-and-hold.

    ./venv/bin/python scripts/research/strategy_factory.py
Writes data_cache/strategy_factory.json and data_cache/strategy_factory_all.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

IS_START, IS_END, OOS_START = "2005-01-01", "2018-12-31", "2019-01-01"
BORROW = 0.005 / 252


# ---------------- signal building blocks (all use data up to close t) -------
def sma(p, n):
    return p.rolling(n).mean()


def rsi(p, n):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def hold_state(enter, exit_):
    """1 from an entry day until an exit day (stateful, past data only)."""
    s = pd.Series(np.nan, index=enter.index)
    s[exit_.fillna(False)] = 0.0
    s[enter.fillna(False)] = 1.0
    return s.ffill().fillna(0.0)


def families(p: pd.Series, r: pd.Series, rf: pd.Series) -> dict:
    """name -> raw signal in [-1, 1] (long/short form). Long-only variants are
    derived by clipping at 0 unless the family is long-only by nature."""
    out = {}
    for n in (20, 50, 100, 200):                                   # 1 price vs SMA
        out[f"sma_{n}"] = np.sign(p - sma(p, n))
    for f, s in ((10, 50), (20, 100), (50, 200)):                  # 2 SMA cross
        out[f"sma_cross_{f}_{s}"] = np.sign(sma(p, f) - sma(p, s))
    for lb in (21, 63, 126, 252):                                  # 3 time-series momentum
        out[f"tsmom_{lb}"] = np.sign(p / p.shift(lb) - 1)
    for n in (20, 55, 100):                                        # 4 Donchian breakout
        hi, lo = p.rolling(n).max(), p.rolling(n).min()
        ex_lo, ex_hi = p.rolling(n // 2).min(), p.rolling(n // 2).max()
        lng = hold_state(p >= hi, p <= ex_lo)
        sht = hold_state(p <= lo, p >= ex_hi)
        out[f"donchian_{n}"] = lng - sht
    for n, lo_th in ((2, 10), (2, 5), (14, 30)):                   # 5 RSI reversion
        x = rsi(p, n)
        out[f"rsi{n}_{lo_th}"] = hold_state(x < lo_th, x > 50) - hold_state(x > 100 - lo_th, x < 50)
    for th in (1.5, 2.0):                                          # 6 Bollinger reversion
        z = (p - sma(p, 20)) / p.rolling(20).std()
        out[f"boll_{th}"] = hold_state(z < -th, z > 0) - hold_state(z > th, z < 0)
    for k in (1, 3, 5):                                            # 7 short-term reversal
        out[f"reversal_{k}"] = -np.sign(p / p.shift(k) - 1)
                                                                   # 8 MACD (on price)
    m = p.ewm(span=12).mean() - p.ewm(span=26).mean()
    out["macd"] = np.sign(m - m.ewm(span=9).mean())
    for lb in (126, 252):                                          # 9 absolute (dual) momentum vs T-bills
        out[f"absmom_{lb}"] = np.sign((p / p.shift(lb) - 1) - rf.rolling(lb).sum())
    for th in (0.05, 0.10):                                        # 10 near 52-week high
        out[f"near_high_{int(th*100)}"] = (p >= p.rolling(252).max() * (1 - th)).astype(float)
    # long-only by nature
    for n in (20, 60):                                             # 11 vol-managed hold (target 15%)
        v = r.rolling(n).std() * np.sqrt(252)
        out[f"LO_volmanaged_{n}"] = (0.15 / v).clip(upper=2.0)
    v20 = r.rolling(20).std()                                      # 12 low-vol regime
    out["LO_lowvol_regime"] = (v20 < v20.rolling(252).median()).astype(float)
    out["LO_trend_volmanaged"] = (p > sma(p, 200)).astype(float) * (0.15 / (r.rolling(20).std() * np.sqrt(252))).clip(upper=2.0)  # 13
    idx = p.index                                                  # 14 turn of month
    ym = pd.Series(idx.year * 12 + idx.month, index=idx)
    pos_in_m = ym.groupby(ym).cumcount()
    left = ym.groupby(ym).transform("size") - pos_in_m - 1
    # position held on day t+1 is decided at t: hold if t+1 is among last 1 / first 3 days.
    # Month length is known from the calendar, so this is not look-ahead in practice.
    out["LO_turn_of_month"] = ((left.shift(-1) == 0) | (pos_in_m.shift(-1) <= 2)).astype(float).fillna(0.0)
    dow = pd.Series(idx.dayofweek, index=idx)                      # 15 skip Mondays (hold Tue-Fri)
    out["LO_skip_monday"] = (dow.shift(-1) != 0).astype(float).fillna(0.0)
    return {k: v.reindex(p.index).fillna(0.0) for k, v in out.items()}


def run_asset(sym, r, rf, cost):
    p = (1 + r).cumprod()
    out = {}
    fam = families(p, r, rf)
    for name, sig in fam.items():
        variants = {name: sig.clip(lower=0)} if name.startswith("LO_") else {
            f"{name}|long": sig.clip(lower=0), f"{name}|longshort": sig}
        for vname, w in variants.items():
            held = w.shift(1).fillna(0.0)                          # decided at t, held t+1
            turn = held.diff().abs().fillna(held.abs())
            ex = held * r - held.clip(lower=0) * rf - (-held.clip(upper=0)) * BORROW - turn * cost
            out[f"{sym}|{vname}"] = ex
    out[f"{sym}|buy_and_hold"] = r - rf
    return out


def sharpe(x):
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 60 and x.std() > 0 else np.nan


def main():
    from quant.research import composites as C
    from quant.research.strategy_library import _riskfree_daily
    from quant.research.overfitting import deflated_sharpe_ratio
    universe = list(dict.fromkeys(C.TREND_BASKET + C.RP_BASKET + C.TECH_BASKET + C.XSEC_UNIVERSE))
    streams, bh = {}, {}
    for s in universe:
        r = C._returns(s)
        if r is None:
            continue
        r = r[r.index >= "2004-01-01"]
        if len(r) < 1000:
            continue
        rf = pd.Series(_riskfree_daily(r.index), index=r.index)
        for k, v in run_asset(s, r, rf, C.COST).items():
            v = v[v.index >= IS_START]
            if k.endswith("buy_and_hold"):
                bh[s] = v
            else:
                streams[k] = v
    rows = []
    for k, v in streams.items():
        sym = k.split("|")[0]
        a, b = v[:IS_END], v[OOS_START:]
        rows.append({"id": k, "asset": sym, "family": k.split("|")[1].rstrip("0123456789_.").split("_")[0]
                     if False else k.split("|")[1], "is_sharpe": sharpe(a), "oos_sharpe": sharpe(b),
                     "is_days": int(a.notna().sum()), "oos_days": int(b.notna().sum()),
                     "bh_is_sharpe": sharpe(bh[sym][:IS_END]), "bh_oos_sharpe": sharpe(bh[sym][OOS_START:]),
                     "is_skew": float(a.skew()) if len(a) > 60 else np.nan,
                     "is_kurt": float(a.kurt() + 3) if len(a) > 60 else np.nan})
    df = pd.DataFrame(rows).dropna(subset=["is_sharpe", "oos_sharpe"])
    df["family"] = df["id"].str.split("|").str[1].str.replace(r"_[\d.]+.*$", "", regex=True)
    n = len(df)
    sd_is = float((df["is_sharpe"] / np.sqrt(252)).std())          # cross-trial Sharpe dispersion (per day)
    df["is_dsr"] = [deflated_sharpe_ratio(streams[k][:IS_END].dropna(), n_trials=n,
                                          sr_trials_std=sd_is)["dsr"] for k in df["id"]]
    df["candidate"] = df["is_dsr"] >= 0.95
    df["works"] = df["candidate"] & (df["oos_sharpe"] > 0) & (df["oos_sharpe"] > df["bh_oos_sharpe"])
    df.sort_values("is_sharpe", ascending=False).to_csv(ROOT / "data_cache" / "strategy_factory_all.csv", index=False)

    rank_corr = float(df["is_sharpe"].rank().corr(df["oos_sharpe"].rank()))
    top = df.nlargest(100, "is_sharpe")
    fam = (df.groupby("family").agg(n=("id", "size"), median_is=("is_sharpe", "median"),
                                    median_oos=("oos_sharpe", "median"),
                                    pct_beat_bh_oos=("oos_sharpe", lambda s: float(
                                        (s > df.loc[s.index, "bh_oos_sharpe"]).mean())))
           .round(2).sort_values("median_oos", ascending=False))
    out = {"as_of": str(pd.Timestamp.today().date()), "n_trials": n, "n_assets": int(df["asset"].nunique()),
           "cost_per_turnover": C.COST,
           "rank_corr_is_vs_oos": round(rank_corr, 3),
           "top100_by_is": {"median_is": round(float(top.is_sharpe.median()), 2),
                            "median_oos": round(float(top.oos_sharpe.median()), 2),
                            "pct_oos_positive": round(float((top.oos_sharpe > 0).mean()), 2),
                            "pct_beat_bh_oos": round(float((top.oos_sharpe > top.bh_oos_sharpe).mean()), 2)},
           "buy_and_hold_median_oos": round(float(pd.Series({k: sharpe(v[OOS_START:]) for k, v in bh.items()}).median()), 2),
           "n_candidates": int(df.candidate.sum()), "n_work": int(df.works.sum()),
           "candidates": df[df.candidate].sort_values("is_dsr", ascending=False)[
               ["id", "is_sharpe", "is_dsr", "oos_sharpe", "bh_oos_sharpe", "works"]].round(3).to_dict("records")[:40],
           "families": fam.reset_index().to_dict("records")}
    (ROOT / "data_cache" / "strategy_factory.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "families"}, indent=1, default=float))
    print(fam.to_string())


if __name__ == "__main__":
    main()
