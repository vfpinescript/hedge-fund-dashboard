"""
Qlib-style machine-learning stock picking test (research only).

What this tests: Microsoft Qlib's flagship benchmark, "Alpha158 features +
gradient-boosted trees + TopkDropout portfolio", moved to US large caps with
fresh data. The fund has never tried picking single stocks, so this is a new
strategy family, not another variant of an old one.

Faithful to Qlib (ported from qlib/contrib/data/loader.py and the LightGBM
benchmark config, nothing tuned):
  - features: the 158 Alpha158 expressions (9 candle shape, 4 price ratios,
    29 rolling operators x windows 5/10/20/30/60), computed from daily
    open/high/low/close/volume/vwap only;
  - label: Ref($close,-2)/Ref($close,-1)-1, the return from tomorrow's close
    to the day after, cross-sectionally ranked each day (CSRankNorm);
  - model: histogram gradient-boosted trees (the same algorithm as LightGBM,
    scikit-learn's implementation), one fixed configuration chosen before
    seeing any result;
  - portfolio: TopkDropout, hold 50 names equal weight, each day sell the 5
    weakest held names and buy the 5 strongest names not held.

Honest frictions and checks added:
  - walk-forward: the model for year Y is fitted on data up to Y-2, early
    stopped on Y-1, then used blind on Y; test years 2019 on;
  - a signal from day t's close is traded at day t+1's close (Qlib's timing);
  - costs: 5 basis points per side on traded weight, stressed at 10 and 20;
  - SURVIVORSHIP: the universe is TODAY's S&P 500, so every name is a
    survivor and plain returns are flattered. The main yardstick is therefore
    the return ABOVE an equal-weight portfolio of the SAME survivors, which
    carries the same bias, and the daily rank correlation (IC) of predictions
    with outcomes, which needs no portfolio at all;
  - deflated Sharpe at the house trial count (740 plus this one).

Data: Alpaca consolidated (SIP) daily bars, split and dividend adjusted,
2016 on. Constituents: Wikipedia's list of S&P 500 companies.

    ./venv/bin/python scripts/research/qlib_stock_test.py
"""
import io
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
CACHE = ROOT / "data_cache" / "sp500_daily.csv.gz"
OUT = ROOT / "data_cache" / "qlib_stock_test.json"
WINDOWS = [5, 10, 20, 30, 60]
TOPK, NDROP = 50, 5
COST_BP = 5.0
FIRST_TEST_YEAR = 2019
EPS = 1e-12


# ----------------------------------------------------------------- data
def constituents() -> list:
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "research-script/1.0"}, timeout=30).text
    t = pd.read_html(io.StringIO(html))[0]
    return sorted(t["Symbol"].astype(str).str.strip().unique())


def fetch() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["t"])
    from alpaca.client import Alpaca
    h = Alpaca().h
    syms = constituents()
    end = (pd.Timestamp.utcnow() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows = []
    for i in range(0, len(syms), 50):
        batch, tok = syms[i:i + 50], None
        while True:
            p = {"symbols": ",".join(batch), "timeframe": "1Day", "start": "2016-01-01", "end": end,
                 "limit": 10000, "feed": "sip", "adjustment": "all"}
            if tok:
                p["page_token"] = tok
            for attempt in range(5):
                r = requests.get("https://data.alpaca.markets/v2/stocks/bars", headers=h,
                                 params=p, timeout=60)
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                break
            j = r.json()
            for s, bars in (j.get("bars") or {}).items():
                for b in bars:
                    rows.append((s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("vw", b["c"])))
            tok = j.get("next_page_token")
            if not tok:
                break
        print(f"fetched {min(i + 50, len(syms))}/{len(syms)} symbols, {len(rows):,} bars", flush=True)
    df = pd.DataFrame(rows, columns=["sym", "t", "o", "h", "l", "c", "v", "vw"])
    df["t"] = pd.to_datetime(df["t"]).dt.tz_convert(None).dt.normalize()
    df.to_csv(CACHE, index=False, compression="gzip")
    return df


def clean(P: dict):
    """Fix two data faults found in Alpaca's stitched histories, decided before
    rerunning and blind to results:
      - ticker reuse / bankruptcy re-listing (e.g. SN jumps +11,600% in 2023
        when the ticker passes to SharkNinja): any daily move above +100% is
        treated as a change of security, so the symbol's history before its LAST such day
        is dropped;
      - unadjusted spin-offs (RTX 2020, APTV 2017): the remaining single-day
        moves beyond +/-50% are treated as bad bars; the stock's return for
        that day is excluded from labels and from every portfolio equally."""
    c = P["c"]
    r = c / c.shift(1) - 1
    cut = {}
    for s in c.columns:
        big = r.index[(r[s].abs() > 1.0).fillna(False)]
        if len(big):
            cut[s] = big[-1]
            for k in P:
                P[k].loc[:big[-1], s] = np.nan
    r = P["c"] / P["c"].shift(1) - 1
    bad = (r.abs() > 0.5).fillna(False)
    return P, cut, bad


# ------------------------------------------------------------- features
def _rolling_linreg(x: pd.DataFrame, d: int):
    """Rolling OLS of x on time 0..d-1: slope, r-squared, last residual."""
    n = len(x)
    t = pd.Series(np.arange(n, dtype=float), index=x.index)
    tx = x.mul(t, axis=0)
    sx, stx = x.rolling(d).sum(), tx.rolling(d).sum()
    sxx = (x * x).rolling(d).sum()
    st = t.rolling(d).sum()
    stt = (t * t).rolling(d).sum()
    cov = stx.sub(sx.mul(st, axis=0) / d)
    vt = stt - st * st / d
    vx = sxx - sx * sx / d
    slope = cov.div(vt, axis=0)
    r2 = (cov * cov).div(vt, axis=0) / (vx + EPS)
    intercept = (sx - slope.mul(st, axis=0)) / d
    resi = x - (intercept + slope.mul(t, axis=0))
    return slope, r2, resi


def _idx_arg(x: pd.DataFrame, d: int, fn) -> pd.DataFrame:
    """Qlib IdxMax/IdxMin: 1-based position of the extreme inside the window."""
    a = x.to_numpy(dtype=float)
    out = np.full(a.shape, np.nan)
    if len(a) >= d:
        w = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(a, nan=-np.inf if fn is np.argmax else np.inf), d, axis=0)
        out[d - 1:] = fn(w, axis=-1) + 1
        valid = x.rolling(d).count().to_numpy() == d
        out[~valid] = np.nan
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def alpha158(P: dict) -> dict:
    o, h, l, c, v, vw = (P[k] for k in ("o", "h", "l", "c", "v", "vw"))
    F = {}
    F["KMID"] = (c - o) / o
    F["KLEN"] = (h - l) / o
    F["KMID2"] = (c - o) / (h - l + EPS)
    hi_oc, lo_oc = np.maximum(o, c), np.minimum(o, c)
    F["KUP"] = (h - hi_oc) / o
    F["KUP2"] = (h - hi_oc) / (h - l + EPS)
    F["KLOW"] = (lo_oc - l) / o
    F["KLOW2"] = (lo_oc - l) / (h - l + EPS)
    F["KSFT"] = (2 * c - h - l) / o
    F["KSFT2"] = (2 * c - h - l) / (h - l + EPS)
    for k, x in (("OPEN0", o), ("HIGH0", h), ("LOW0", l), ("VWAP0", vw)):
        F[k] = x / c
    c1, v1 = c.shift(1), v.shift(1)
    up, dn = (c > c1).astype(float).where(c1.notna()), (c < c1).astype(float).where(c1.notna())
    dc = c - c1
    gain, loss, absd = dc.clip(lower=0), (-dc).clip(lower=0), dc.abs()
    dv = v - v1
    vgain, vloss, vabs = dv.clip(lower=0), (-dv).clip(lower=0), dv.abs()
    ret = c / c1
    lvol = np.log(v + 1)
    dlv = np.log(v / v1.replace(0, np.nan) + 1)
    wv = (ret - 1).abs() * v
    for d in WINDOWS:
        R = lambda x: x.rolling(d, min_periods=d)
        F[f"ROC{d}"] = c.shift(d) / c
        F[f"MA{d}"] = R(c).mean() / c
        F[f"STD{d}"] = R(c).std(ddof=1) / c
        slope, r2, resi = _rolling_linreg(c, d)
        F[f"BETA{d}"] = slope / c
        F[f"RSQR{d}"] = r2
        F[f"RESI{d}"] = resi / c
        mx, mn = R(h).max(), R(l).min()
        F[f"MAX{d}"] = mx / c
        F[f"MIN{d}"] = mn / c
        F[f"QTLU{d}"] = R(c).quantile(0.8) / c
        F[f"QTLD{d}"] = R(c).quantile(0.2) / c
        F[f"RANK{d}"] = R(c).rank(pct=True)
        F[f"RSV{d}"] = (c - mn) / (mx - mn + EPS)
        imax, imin = _idx_arg(h, d, np.argmax), _idx_arg(l, d, np.argmin)
        F[f"IMAX{d}"] = imax / d
        F[f"IMIN{d}"] = imin / d
        F[f"IMXD{d}"] = (imax - imin) / d
        F[f"CORR{d}"] = R(c).corr(lvol)
        F[f"CORD{d}"] = R(ret).corr(dlv)
        F[f"CNTP{d}"] = R(up).mean()
        F[f"CNTN{d}"] = R(dn).mean()
        F[f"CNTD{d}"] = F[f"CNTP{d}"] - F[f"CNTN{d}"]
        sabs = R(absd).sum() + EPS
        F[f"SUMP{d}"] = R(gain).sum() / sabs
        F[f"SUMN{d}"] = R(loss).sum() / sabs
        F[f"SUMD{d}"] = (R(gain).sum() - R(loss).sum()) / sabs
        F[f"VMA{d}"] = R(v).mean() / (v + EPS)
        F[f"VSTD{d}"] = R(v).std(ddof=1) / (v + EPS)
        F[f"WVMA{d}"] = R(wv).std(ddof=1) / (R(wv).mean() + EPS)
        svabs = R(vabs).sum() + EPS
        F[f"VSUMP{d}"] = R(vgain).sum() / svabs
        F[f"VSUMN{d}"] = R(vloss).sum() / svabs
        F[f"VSUMD{d}"] = (R(vgain).sum() - R(vloss).sum()) / svabs
    assert len(F) == 158, len(F)
    return F


# ---------------------------------------------------------------- model
def to_long(F: dict) -> pd.DataFrame:
    cols = {k: v.astype("float32").stack(future_stack=True) for k, v in F.items()}
    X = pd.DataFrame(cols)
    X.index.names = ["t", "sym"]
    return X


def cs_rank(s: pd.Series) -> pd.Series:
    return (s.groupby(level="t").rank(pct=True) - 0.5) * 3.46


def walk_forward(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    from sklearn.ensemble import HistGradientBoostingRegressor
    years = X.index.get_level_values("t").year
    last_year = int(years.max())
    preds = []
    for Y in range(FIRST_TEST_YEAR, last_year + 1):
        fit_m = (years <= Y - 2) & y.notna().to_numpy()
        val_m = (years == Y - 1) & y.notna().to_numpy()
        test_m = years == Y
        Xf, yf = X[fit_m], y[fit_m]
        Xv, yv = X[val_m], y[val_m]
        # fixed configuration, decided before any result was seen
        m = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.05, max_iter=1000,
                                          max_leaf_nodes=64, max_depth=8, min_samples_leaf=500,
                                          l2_regularization=10.0, max_features=0.8,
                                          early_stopping=False, random_state=0)
        # early stopping on the separate year Y-1 (not a random split, which would leak)
        best, best_ic = 50, -np.inf
        m.fit(Xf, yf)
        for i, pv in enumerate(m.staged_predict(Xv), start=1):
            if i % 25:
                continue
            ic = pd.Series(pv, index=yv.index).groupby(level="t").corr(yv).mean()
            if ic > best_ic:
                best_ic, best = ic, i
        m2 = HistGradientBoostingRegressor(**{**m.get_params(), "max_iter": best})
        m2.fit(Xf, yf)
        p = pd.Series(m2.predict(X[test_m]), index=X.index[test_m])
        preds.append(p)
        print(f"test {Y}: fit rows {len(yf):,}, trees {best}, validation IC {best_ic:.4f}", flush=True)
    return pd.concat(preds).sort_index()


# ------------------------------------------------------------- portfolio
def topk_dropout(score: pd.DataFrame, fwd: pd.DataFrame, cost_bp: float):
    """Daily TopkDropout. score at t, traded at t+1 close, earns fwd (t+1 -> t+2)."""
    held, rets, turns = [], [], []
    dates = score.index
    for t in dates:
        s = score.loc[t].dropna()
        f = fwd.loc[t]
        s = s[f.reindex(s.index).notna()]
        if len(s) < TOPK * 2:
            continue
        order = s.sort_values(ascending=False)
        held = [x for x in held if x in order.index]
        prev = set(held)
        if len(held) < TOPK:
            fill = [x for x in order.index if x not in prev][:TOPK - len(held)]
            held = held + fill
        else:
            ranked_held = [x for x in order.index if x in prev]
            drop = ranked_held[-NDROP:]
            add = [x for x in order.index if x not in prev][:NDROP]
            held = [x for x in held if x not in drop] + add
        changed = len(set(held) - prev)
        turn = (changed / TOPK) * 2 if prev else 1.0           # sells + buys, as share of book
        r = float(f.reindex(held).mean()) - turn * cost_bp / 1e4
        rets.append((t, r))
        turns.append(turn)
    out = pd.Series(dict(rets)).sort_index()
    return out, float(np.mean(turns))


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    ann = float((1 + r).prod() ** (252 / len(r)) - 1)
    sh = float(r.mean() / r.std() * np.sqrt(252))
    eq = (1 + r).cumprod()
    return {"ann": round(ann, 4), "vol": round(float(r.std() * np.sqrt(252)), 4), "sharpe": round(sh, 2),
            "t": round(sh * np.sqrt(len(r) / 252), 2), "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
            "days": len(r)}


def main():
    from quant.research.strategy_library import _riskfree_daily
    from quant.research.overfitting import deflated_sharpe_ratio
    raw = fetch()
    print(f"bars {len(raw):,}, symbols {raw.sym.nunique()}, {raw.t.min().date()} to {raw.t.max().date()}", flush=True)
    P = {k: raw.pivot(index="t", columns="sym", values=k).sort_index() for k in ("o", "h", "l", "c", "v", "vw")}
    P, cut, bad = clean(P)
    print(f"cleaning: {len(cut)} symbols truncated {cut}, {int(bad.values.sum())} bad bars excluded", flush=True)
    c = P["c"]
    fwd = c.shift(-2) / c.shift(-1) - 1                                   # Qlib label, raw
    fwd = fwd.mask(bad.shift(-2, fill_value=False))
    F = alpha158(P)
    X = to_long(F)
    y = cs_rank(fwd.stack(future_stack=True).reindex(X.index))
    keep = X.notna().mean(axis=1) > 0.5                                   # need most features (drops first 60 days)
    X, y = X[keep], y[keep]
    print(f"feature rows {len(X):,} x {X.shape[1]}", flush=True)

    PRED = ROOT / "data_cache" / "qlib_preds.csv.gz"
    if PRED.exists():
        pred = pd.read_csv(PRED, parse_dates=["t"]).set_index(["t", "sym"])["pred"]
    else:
        pred = walk_forward(X, y)
        pred.rename("pred").to_csv(PRED, compression="gzip")
    score = pred.unstack("sym")
    fwd_test = fwd.reindex(score.index)

    # signal quality with no portfolio at all: daily rank IC
    ic = score.T.rank().corrwith(fwd_test.T.rank()).dropna()
    ic_year = ic.groupby(ic.index.year).agg(["mean", "std", "count"])
    ic_year["icir"] = ic_year["mean"] / ic_year["std"]

    port = {}
    for bp in (0.0, COST_BP, 10.0, 20.0):
        port[bp], turnover = topk_dropout(score, fwd_test, bp)
    ew = fwd_test.mean(axis=1).reindex(port[COST_BP].index)              # same survivors, equal weight
    main_r = port[COST_BP]
    rf = pd.Series(_riskfree_daily(main_r.index), index=main_r.index)
    active = main_r - ew                                                  # return above EW survivors
    # pure signal: long top 50, short bottom 50, gross of cost
    q = score.rank(axis=1, ascending=False)
    n = score.notna().sum(axis=1)
    ls = (fwd_test.where(q <= TOPK).mean(axis=1) - fwd_test.where(q > n.values[:, None] - TOPK).mean(axis=1)).dropna()

    spy = None
    try:
        from quant.research import composites as C
        s = C._returns("SPY")
        spy = s.reindex(main_r.index)
    except Exception:
        pass
    fund_corr = None
    try:
        from quant.research.allocator import backtest
        fr = backtest(excess=False)
        fr = fr[0] if isinstance(fr, tuple) else fr
        fund_corr = round(float(active.corr(fr.reindex(active.index))), 3)
    except Exception as e:
        print("fund correlation skipped:", e)

    # is the edge just extra market exposure? regress on the equal-weight survivors
    xy = pd.concat([main_r - rf, ew - rf], axis=1).dropna()        # above T-bills
    beta = float(np.polyfit(xy.iloc[:, 1], xy.iloc[:, 0], 1)[0])
    alpha_r = (xy.iloc[:, 0] - beta * xy.iloc[:, 1])
    alpha = {"beta_to_equal_weight": round(beta, 2),
             "alpha_ann": round(float(alpha_r.mean() * 252), 4),
             "alpha_t": round(float(alpha_r.mean() / alpha_r.std() * np.sqrt(len(alpha_r))), 2)}
    house_trials = 740 + 1
    dsr_active = deflated_sharpe_ratio(active.dropna(), n_trials=house_trials)["dsr"]
    dsr_active_1 = deflated_sharpe_ratio(active.dropna(), n_trials=1)["dsr"]
    yr = lambda r: {int(k): round(float((1 + v).prod() - 1), 4) for k, v in r.groupby(r.index.year)}
    out = {
        "as_of": str(pd.Timestamp.today().date()),
        "universe": "today's S&P 500 (survivors only)", "n_symbols": int(raw.sym.nunique()),
        "data": f"{raw.t.min().date()} to {raw.t.max().date()}",
        "cleaning": {"truncated_symbols": {k: str(v.date()) for k, v in cut.items()},
                     "bad_bars_excluded": int(bad.values.sum())},
        "test_period": f"{main_r.index.min().date()} to {main_r.index.max().date()}",
        "rank_ic": {"mean": round(float(ic.mean()), 4), "icir_daily": round(float(ic.mean() / ic.std()), 3),
                    "t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2),
                    "pct_days_positive": round(float((ic > 0).mean()), 3),
                    "by_year": {int(k): round(float(v), 4) for k, v in ic_year["mean"].items()}},
        "avg_daily_turnover": round(turnover, 3),
        "topk_total": {f"{int(bp)}bp": stats(r) for bp, r in port.items()},
        "topk_above_tbills_5bp": stats(main_r - rf),
        "equal_weight_survivors": stats(ew),
        "spy": stats(spy.dropna()) if spy is not None else None,
        "active_vs_equal_weight": {f"{int(bp)}bp": stats(r - ew) for bp, r in port.items()},
        "active_by_year_5bp": yr(active),
        "beta_adjusted_5bp": alpha,
        "long_short_gross": stats(ls), "long_short_by_year": yr(ls),
        "dsr_active_at_house_trials": round(float(dsr_active), 3), "house_trials": house_trials,
        "psr_active_single_trial": round(float(dsr_active_1), 3),
        "corr_active_with_fund": fund_corr,
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
