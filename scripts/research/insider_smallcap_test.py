"""
Insider buying in SMALL caps, survivorship-free (research only).

Follow-up to insider_buying_test.py, which found no edge in today's S&P 500.
The literature says the effect lives in small, little-followed companies, so
this is the fair test of that claim, counted as new trials.

Rules, fixed BEFORE seeing any result:
  - buys: the same filter as the large-cap test (original Form 4, code P
    open-market purchase by an officer or director, at least $25,000, filed
    within 30 days of the trade), but for EVERY company, 2016 to Q1 2026;
  - no survivorship: the ticker is the one printed on the filing at the time,
    and prices come from Alpaca, which keeps delisted stocks (checked: Bed
    Bath & Beyond, SVB, First Republic, Rite Aid are all there);
  - size at the time: market value = the price the insider paid (from the
    filing itself) x shares outstanding from the company's most recent SEC
    filing whose period ended at least 60 days earlier (no look-ahead);
  - small cap: $50 million to $2 billion (roughly the Russell 2000 range),
    insider's price at least $2, and a 20-day median traded value of at least
    $250,000 before entry (so the fund could actually trade it);
  - timing, holding, weighting: as before. Bought at the close of the trading
    day after the first trading day after the filing date, held 63 trading
    days, equal weight; fewer than 5 names means holding IWM instead;
  - costs: 25 basis points per side (small caps cost more to trade),
    stressed at 50;
  - delistings: a stock that stops trading inside the window is sold at its
    last price. Stress: charge an extra -30% on each such exit (the size of
    the typical delisting loss in the academic literature);
  - bad data: single-day moves above +300% or below -90% are treated as
    errors and excluded;
  - yardstick: IWM (the Russell 2000 fund, a real survivor-free small-cap
    portfolio), plus a beta-adjusted alpha against it;
  - the same four variants as before (21-day hold, cluster buys, CEO/CFO,
    $100k+), all counted: house trials 746 + 5 = 751.

    ./venv/bin/python scripts/research/insider_smallcap_test.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from insider_buying_test import UA, fetch_buys, stats  # noqa: E402

PRICES = ROOT / "data_cache" / "smallcap_daily.csv.gz"
SHARES = ROOT / "data_cache" / "sec_shares_outstanding.csv.gz"
OUT = ROOT / "data_cache" / "insider_smallcap_test.json"
MIN_VALUE, BIG_VALUE = 25_000, 100_000
CAP_LO, CAP_HI, MIN_PX, MIN_DV = 50e6, 2e9, 2.0, 250_000
HOLD, HOLD_SHORT, MIN_NAMES = 63, 21, 5
COST_BP, COST_STRESS, DELIST_HIT = 25.0, 50.0, -0.30
HOUSE_TRIALS = 746 + 5


# ----------------------------------------------------------------- data
def shares_outstanding() -> pd.DataFrame:
    if SHARES.exists():
        return pd.read_csv(SHARES, parse_dates=["end"])
    rows = []
    for y in range(2015, 2027):
        for q in range(1, 5):
            u = f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json"
            r = requests.get(u, headers=UA, timeout=60)
            time.sleep(0.2)
            if r.status_code != 200:
                continue
            for d in r.json()["data"]:
                rows.append((d["cik"], d["end"], d["val"]))
    s = pd.DataFrame(rows, columns=["cik", "end", "shares"])
    s["end"] = pd.to_datetime(s["end"])
    s = s.drop_duplicates(["cik", "end"]).sort_values(["cik", "end"])
    s.to_csv(SHARES, index=False, compression="gzip")
    print(f"shares outstanding: {len(s):,} company-quarters", flush=True)
    return s


def events(b: pd.DataFrame, so: pd.DataFrame) -> pd.DataFrame:
    b = b[(b.price > 0) & (b.shares > 0) & b.rel.str.contains("Director|Officer", case=False)].copy()
    lag = (b.filed - b.traded).dt.days
    b = b[(lag >= 0) & (lag <= 30) & b.filed.notna()]
    b["value"] = b.shares * b.price
    b["ceo_cfo"] = b.title.str.contains(r"CEO|CFO|Chief Executive|Chief Financial|Principal Executive|"
                                        r"Principal Financial", case=False)
    b["pxv"] = b.price * b.shares
    f = b.groupby("acc").agg(sym=("sec_symbol", "first"), cik=("cik", "first"), filed=("filed", "first"),
                             owner=("owner", "first"), value=("value", "sum"), pxv=("pxv", "sum"),
                             shs=("shares", "sum"), ceo_cfo=("ceo_cfo", "any")).reset_index()
    f["px"] = f.pxv / f.shs
    f = f[(f.value >= MIN_VALUE) & f.sym.notna() & f.cik.notna()]
    f["sym"] = f.sym.astype(str).str.upper().str.strip()
    f = f[f.sym.str.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?")]
    # point-in-time shares outstanding: latest period ended 60+ days before filing
    f["asof"] = f.filed - pd.Timedelta(days=60)
    f = f.sort_values("asof")
    so = so.rename(columns={"end": "asof_so"}).sort_values("asof_so")
    f = pd.merge_asof(f, so, left_on="asof", right_on="asof_so", by="cik", direction="backward",
                      tolerance=pd.Timedelta(days=400))
    f["mcap"] = f.px * f.shares
    return f


def fetch_prices(syms: list) -> pd.DataFrame:
    if PRICES.exists():
        return pd.read_csv(PRICES, parse_dates=["t"])
    from alpaca.client import Alpaca
    h = Alpaca().h
    rows = []
    for i in range(0, len(syms), 100):
        batch, tok = syms[i:i + 100], None
        while True:
            p = {"symbols": ",".join(batch), "timeframe": "1Day", "start": "2016-01-01", "end": "2026-07-31",
                 "limit": 10000, "feed": "sip", "adjustment": "all"}
            if tok:
                p["page_token"] = tok
            for _ in range(6):
                r = requests.get("https://data.alpaca.markets/v2/stocks/bars", headers=h, params=p, timeout=90)
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                break
            j = r.json()
            for s, bars in (j.get("bars") or {}).items():
                for b in bars:
                    rows.append((s, b["t"][:10], b["c"], b["v"] * b.get("vw", b["c"])))
            tok = j.get("next_page_token")
            if not tok:
                break
        if (i // 100) % 5 == 0:
            print(f"prices {min(i + 100, len(syms))}/{len(syms)} symbols, {len(rows):,} bars", flush=True)
    df = pd.DataFrame(rows, columns=["sym", "t", "c", "dv"])
    df["t"] = pd.to_datetime(df["t"])
    df.to_csv(PRICES, index=False, compression="gzip")
    return df


def iwm_returns() -> pd.Series:
    from alpaca.client import Alpaca
    j = requests.get("https://data.alpaca.markets/v2/stocks/bars", headers=Alpaca().h, timeout=60, params={
        "symbols": "IWM", "timeframe": "1Day", "start": "2016-01-01", "end": "2026-07-31", "limit": 10000,
        "feed": "sip", "adjustment": "all"}).json()
    s = pd.Series({pd.Timestamp(b["t"][:10]): b["c"] for b in j["bars"]["IWM"]}).sort_index()
    return s.pct_change()


# ------------------------------------------------------------ portfolio
def run(ev: pd.DataFrame, ret: pd.DataFrame, last_day: pd.Series, iwm: pd.Series, hold: int, cost_bp: float,
        delist_hit: float = 0.0):
    idx = ret.index
    W = np.zeros(ret.shape)
    col = {s: k for k, s in enumerate(ret.columns)}
    pos = idx.searchsorted(ev.filed.values, side="right")       # first trading day after filing
    hits = np.zeros(ret.shape)
    for p, s in zip(pos, ev.sym):
        e = p                                                    # entry at this day's close
        if e >= len(idx) or s not in col:
            continue
        k = col[s]
        end = min(e + hold, len(idx) - 1)
        ld = last_day.get(s)
        if ld is not None and idx[end] > ld:                     # delisted inside the window
            end = idx.searchsorted(ld) + 1                        # held through the last close
            if end <= len(idx) - 1:
                hits[end, k] = 1                                 # charged on the day after the last close
        if end > e:
            W[e:end, k] = 1                                      # held at closes e..end-1
    held = pd.DataFrame(W, index=idx, columns=ret.columns)
    n = held.sum(axis=1)
    w = held.div(n.where(n > 0), axis=0).fillna(0.0)
    ok = (n >= MIN_NAMES)
    nxt = ret.shift(-1).fillna(0.0) + delist_hit * pd.DataFrame(hits, index=idx, columns=ret.columns).shift(-1).fillna(0)
    gross = (w * nxt).sum(axis=1)
    turn = (w - w.shift(1)).abs().sum(axis=1)
    r = gross - turn * cost_bp / 1e4
    iw = iwm.reindex(idx).shift(-1).fillna(0.0)
    r = r.where(ok, iw).shift(1)                                 # too few names: hold IWM
    return r.iloc[HOLD + 1:], n, float(turn[ok].mean()), int(hits.sum())


def event_study(ev, ret, iwm):
    ar = ret.sub(iwm.reindex(ret.index), axis=0)
    cs = ar.fillna(0.0).cumsum()
    idx = ret.index
    pos = idx.searchsorted(ev.filed.values, side="right")
    col = {s: k for k, s in enumerate(ret.columns)}
    out = {}
    for k in (5, 21, 63):
        rows = []
        for p, s in zip(pos, ev.sym):
            if s in col and p + k < len(idx):
                v = cs.iat[p + k, col[s]] - cs.iat[p, col[s]]
                if np.isfinite(v):
                    rows.append((idx[p].to_period("M"), v))
        d = pd.DataFrame(rows, columns=["m", "car"])
        mo = d.groupby("m").car.mean()
        out[f"{k}d"] = {"mean_car": round(float(d.car.mean()), 4), "median_car": round(float(d.car.median()), 4),
                        "hit_rate": round(float((d.car > 0).mean()), 3), "events": len(d),
                        "t_monthly": round(float(mo.mean() / mo.std() * np.sqrt(len(mo))), 2)}
    return out


def main():
    from quant.research.strategy_library import _riskfree_daily
    from quant.research.overfitting import deflated_sharpe_ratio
    buys = fetch_buys()
    so = shares_outstanding()
    ev = events(buys, so)
    n_all = len(ev)
    ev = ev[ev.mcap.notna()]
    n_cap = len(ev)
    ev = ev[(ev.mcap >= CAP_LO) & (ev.mcap <= CAP_HI) & (ev.px >= MIN_PX)]
    print(f"buy filings {n_all:,}; with size data {n_cap:,}; small-cap {len(ev):,} in {ev.sym.nunique():,} tickers",
          flush=True)
    px = fetch_prices(sorted(ev.sym.unique()))
    C = px.pivot_table(index="t", columns="sym", values="c").sort_index()
    DV = px.pivot_table(index="t", columns="sym", values="dv").sort_index().reindex(C.index)
    ret = C.pct_change(fill_method=None)
    bad = (ret > 3.0) | (ret < -0.9)
    ret = ret.mask(bad)
    last_day = C.apply(lambda s: s.last_valid_index())
    iwm = iwm_returns()
    last_filed = ev.filed.max()
    keep = C.index <= last_filed
    ret, DV = ret[keep], DV[keep]
    idx = ret.index
    # liquidity at entry: 20-day median traded value before the entry day
    med = DV.rolling(20, min_periods=10).median().shift(1)
    pos = idx.searchsorted(ev.filed.values, side="right")
    liq = []
    for p, s in zip(pos, ev.sym):
        liq.append(med.iat[p, med.columns.get_loc(s)] if (p < len(idx) and s in med.columns) else np.nan)
    ev = ev.assign(liq=liq)
    n_priced = int(ev.liq.notna().sum())
    ev = ev[ev.liq >= MIN_DV]
    ev = ev[ev.filed >= idx[0]]
    print(f"with prices {n_priced:,}; liquid enough {len(ev):,} in {ev.sym.nunique():,} tickers; "
          f"{int(bad.values.sum())} bad bars excluded", flush=True)
    delisted = int((last_day < pd.Timestamp("2026-06-01")).sum())

    ev = ev.sort_values("filed")
    cl = []
    for s, g in ev.groupby("sym"):
        for i, r in g.iterrows():
            if ((g.filed < r.filed) & (g.filed >= r.filed - pd.Timedelta(days=30)) & (g.owner != r.owner)).any():
                cl.append(i)
    variants = {"primary_63d": (ev, HOLD), "hold_21d": (ev, HOLD_SHORT), "cluster_63d": (ev.loc[cl], HOLD),
                "ceo_cfo_63d": (ev[ev.ceo_cfo], HOLD), "big_100k_63d": (ev[ev.value >= BIG_VALUE], HOLD)}
    res = {}
    for name, (e, h) in variants.items():
        r, n, turn, nd = run(e, ret, last_day, iwm, h, COST_BP)
        iw = iwm.reindex(r.index)
        act = r - iw
        res[name] = {"filings": len(e), "tickers": int(e.sym.nunique()),
                     "avg_names_held": round(float(n.iloc[HOLD:].mean()), 1),
                     "pct_days_in_iwm": round(float((n.iloc[HOLD:] < MIN_NAMES).mean()), 3),
                     "delisted_exits": nd, "avg_daily_turnover": round(turn, 3),
                     "total_25bp": stats(r), "active_vs_iwm_25bp": stats(act),
                     "dsr_active_at_house_trials": round(float(deflated_sharpe_ratio(act.dropna(), n_trials=HOUSE_TRIALS)["dsr"]), 3),
                     "psr_active_single_trial": round(float(deflated_sharpe_ratio(act.dropna(), n_trials=1)["dsr"]), 3)}
        if name == "primary_63d":
            prim, prim_act = r, act
            res[name]["active_vs_iwm_50bp"] = stats(run(e, ret, last_day, iwm, h, COST_STRESS)[0] - iw)
            res[name]["active_vs_iwm_25bp_delist_minus30"] = stats(run(e, ret, last_day, iwm, h, COST_BP, DELIST_HIT)[0] - iw)
            res[name]["active_vs_iwm_gross"] = stats(run(e, ret, last_day, iwm, h, 0.0)[0] - iw)
    iw = iwm.reindex(prim.index)
    rf = pd.Series(_riskfree_daily(prim.index), index=prim.index)
    xy = pd.concat([prim - rf, iw - rf], axis=1).dropna()
    beta = float(np.polyfit(xy.iloc[:, 1], xy.iloc[:, 0], 1)[0])
    a = xy.iloc[:, 0] - beta * xy.iloc[:, 1]
    fund_corr = None
    try:
        from quant.research.allocator import backtest
        fr = backtest(excess=False)
        fr = fr[0] if isinstance(fr, tuple) else fr
        fund_corr = round(float(prim_act.corr(fr.reindex(prim_act.index))), 3)
    except Exception as e:
        print("fund correlation skipped:", e)
    yr = lambda r: {int(k): round(float((1 + v).prod() - 1), 4) for k, v in r.groupby(r.index.year)}
    out = {
        "as_of": str(pd.Timestamp.today().date()),
        "universe": "every company with a qualifying insider buy, $50M to $2B at the time, delisted included",
        "period": f"{prim.index.min().date()} to {prim.index.max().date()}",
        "funnel": {"buy_filings": n_all, "with_size_data": n_cap, "small_cap_with_prices": n_priced,
                   "liquid_enough": len(ev), "tickers_later_delisted_or_renamed": delisted},
        "rules": {"cap_range": [CAP_LO, CAP_HI], "min_price": MIN_PX, "min_median_dollar_volume": MIN_DV,
                  "hold_days": HOLD, "min_names": MIN_NAMES, "cost_bp": COST_BP},
        "iwm": stats(iw), "variants": res,
        "primary_active_by_year": yr(prim_act),
        "primary_total_by_year": yr(prim), "iwm_by_year": yr(iw),
        "primary_beta_adjusted_vs_iwm": {"beta": round(beta, 2), "alpha_ann": round(float(a.mean() * 252), 4),
                                         "alpha_t": round(float(a.mean() / a.std() * np.sqrt(len(a))), 2)},
        "event_study_vs_iwm_gross": event_study(ev, ret, iwm),
        "house_trials": HOUSE_TRIALS, "corr_primary_active_with_fund": fund_corr,
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
