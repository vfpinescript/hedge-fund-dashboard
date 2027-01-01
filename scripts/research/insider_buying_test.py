"""
Insider buying test (research only).

What this tests: the classic "insiders buying their own stock" effect. When a
company's officers or directors buy shares with their own money on the open
market, the stock has historically beaten the market over the next months
(Lakonishok and Lee 2001, Cohen, Malloy and Pomorski 2012). Selling is ignored
on purpose: insiders sell for many reasons (taxes, houses, diversification),
but they buy for one.

Rules, fixed BEFORE seeing any result:
  - data: SEC EDGAR "Insider Transactions Data Sets" (every Form 4 ever
    filed, the official quarterly bulk files), 2016 on, matched to today's
    S&P 500 by the company's SEC CIK number (so renamed tickers still match);
  - a qualifying buy: an original Form 4 (not an amendment), transaction code
    P (open-market purchase), shares acquired, positive price, filed by an
    officer or director, at least $25,000 in the filing, and filed within 30
    days of the trade (stale late filings dropped);
  - timing: the filing date is when the public learns of it. EDGAR accepts
    filings until 10pm, so the position is bought at the CLOSE OF THE NEXT
    trading day after the filing date and earns returns from the day after;
  - PRIMARY strategy: each day hold, equal weight, every stock with a
    qualifying buy entered in the last 63 trading days (about 3 months); if
    fewer than 5 names qualify, hold the equal-weight universe instead;
  - costs: 5 basis points per side on traded weight;
  - yardstick: SURVIVORSHIP, the universe is today's S&P 500, so the main
    measure is return ABOVE an equal-weight portfolio of the same survivors
    (same bias on both sides), plus a beta-adjusted alpha;
  - four pre-declared variants, all counted as trials: hold 21 days instead
    of 63; cluster buys only (2+ different insiders within 30 days); CEO or
    CFO buyers only; $100k+ filings only;
  - event study: average return above the equal-weight universe 5, 21 and
    63 trading days after entry, t-stat on monthly cohorts (events in the
    same month are not independent);
  - deflated Sharpe at the house trial count: 741 so far plus these 5;
  - SEC publishes the bulk files with a lag (Q1 2026 is the latest), so the
    test ends at the last filing date covered.

    ./venv/bin/python scripts/research/insider_buying_test.py
"""
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
RAW = ROOT / "data_cache" / "sec_form345"
BUYS = ROOT / "data_cache" / "insider_purchases.csv.gz"
OUT = ROOT / "data_cache" / "insider_buying_test.json"
UA = {"User-Agent": "HedgeFundResearch research-script contact@example.org"}
SEC = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{}_form345.zip"
MIN_VALUE, BIG_VALUE = 25_000, 100_000
HOLD, HOLD_SHORT, MIN_NAMES = 63, 21, 5
COST_BP = 5.0
HOUSE_TRIALS = 741 + 5


# ----------------------------------------------------------------- data
def _read(z: zipfile.ZipFile, name: str, cols: list) -> pd.DataFrame:
    with z.open(name) as f:
        return pd.read_csv(f, sep="\t", usecols=cols, dtype=str, quoting=3, on_bad_lines="skip")


def fetch_buys() -> pd.DataFrame:
    if BUYS.exists():
        d = pd.read_csv(BUYS, dtype={"owner": str})
        for k in ("filed", "traded"):
            d[k] = pd.to_datetime(d[k], errors="coerce")
        return d
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for y in range(2016, 2027):
        for q in range(1, 5):
            tag = f"{y}q{q}"
            path = RAW / f"{tag}_form345.zip"
            if not path.exists():
                r = requests.get(SEC.format(tag), headers=UA, timeout=120)
                if r.status_code != 200:
                    print(f"{tag}: not available ({r.status_code})", flush=True)
                    continue
                path.write_bytes(r.content)
                time.sleep(0.5)
            z = zipfile.ZipFile(path)
            sub = _read(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                              "ISSUERTRADINGSYMBOL"])
            tr = _read(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                                  "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
            own = _read(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP",
                                                  "RPTOWNER_TITLE"])
            sub = sub[sub.DOCUMENT_TYPE == "4"]
            tr = tr[(tr.TRANS_CODE == "P") & (tr.TRANS_ACQUIRED_DISP_CD == "A")]
            own = own.groupby("ACCESSION_NUMBER").agg(
                owner=("RPTOWNERCIK", "first"),
                rel=("RPTOWNER_RELATIONSHIP", lambda s: ",".join(s.dropna())),
                title=("RPTOWNER_TITLE", lambda s: ",".join(s.dropna()))).reset_index()
            m = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
            out.append(m)
            print(f"{tag}: {len(m):,} open-market purchase rows", flush=True)
    d = pd.concat(out, ignore_index=True)
    d = pd.DataFrame({
        "acc": d.ACCESSION_NUMBER, "cik": pd.to_numeric(d.ISSUERCIK, errors="coerce"),
        "sec_symbol": d.ISSUERTRADINGSYMBOL.str.upper().str.strip(),
        "filed": pd.to_datetime(d.FILING_DATE, format="%d-%b-%Y", errors="coerce"),
        "traded": pd.to_datetime(d.TRANS_DATE, format="%d-%b-%Y", errors="coerce"),
        "shares": pd.to_numeric(d.TRANS_SHARES, errors="coerce"),
        "price": pd.to_numeric(d.TRANS_PRICEPERSHARE, errors="coerce"),
        "owner": d.owner, "rel": d.rel.fillna(""), "title": d.title.fillna("")})
    d = d.drop_duplicates()
    d.to_csv(BUYS, index=False, compression="gzip")
    return d


def cik_map(symbols: list) -> dict:
    """SEC CIK -> today's ticker, for the S&P 500 names we have prices for."""
    j = requests.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=60).json()
    want = {s.upper(): s for s in symbols}
    m = {}
    for v in j.values():
        t = v["ticker"].upper().replace("-", ".")
        if t in want:
            m.setdefault(int(v["cik_str"]), want[t])
    return m


def events(b: pd.DataFrame, cmap: dict) -> pd.DataFrame:
    b = b.copy()
    b["sym"] = b.cik.map(cmap)
    b = b[b.sym.notna() & (b.price > 0) & (b.shares > 0)]
    b = b[b.rel.str.contains("Director|Officer", case=False)]
    lag = (b.filed - b.traded).dt.days
    b = b[(lag >= 0) & (lag <= 30)]
    b["value"] = b.shares * b.price
    b["ceo_cfo"] = b.title.str.contains(r"CEO|CFO|Chief Executive|Chief Financial|Principal Executive|"
                                        r"Principal Financial", case=False)
    f = b.groupby("acc").agg(sym=("sym", "first"), filed=("filed", "first"), owner=("owner", "first"),
                             value=("value", "sum"), ceo_cfo=("ceo_cfo", "any")).reset_index()
    return f[f.value >= MIN_VALUE]


# ------------------------------------------------------------ portfolio
def entry_matrix(ev: pd.DataFrame, idx: pd.DatetimeIndex, cols) -> pd.DataFrame:
    """1 on the entry day: the trading day after the first trading day strictly after filing."""
    E = pd.DataFrame(0.0, index=idx, columns=cols)
    pos = idx.searchsorted(ev.filed.values, side="right")        # first trading day > filing date
    for p, s in zip(pos, ev.sym):
        if p < len(idx) and s in E.columns:
            E.iat[p, E.columns.get_loc(s)] = 1.0
    return E


def run(E: pd.DataFrame, ret: pd.DataFrame, hold: int, cost_bp: float):
    avail = ret.shift(-1).notna()                                 # has a return tomorrow
    held = (E.rolling(hold, min_periods=1).sum() > 0) & avail
    n = held.sum(axis=1)
    w = held.div(n.where(n > 0), axis=0).fillna(0.0)
    ew = avail.div(avail.sum(axis=1), axis=0).fillna(0.0)
    ok = np.repeat((n >= MIN_NAMES).values[:, None], w.shape[1], axis=1)
    w = w.where(ok, ew)                                          # too few names: hold the universe
    nxt = ret.shift(-1).fillna(0.0)
    gross = (w * nxt).sum(axis=1)
    turn = (w - w.shift(1)).abs().sum(axis=1)
    r = (gross - turn * cost_bp / 1e4).shift(1).iloc[HOLD + 1:]  # return earned the next day
    return r, n, float(turn.iloc[HOLD:].mean())


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    ann = float((1 + r).prod() ** (252 / len(r)) - 1)
    sh = float(r.mean() / r.std() * np.sqrt(252))
    eq = (1 + r).cumprod()
    return {"ann": round(ann, 4), "vol": round(float(r.std() * np.sqrt(252)), 4), "sharpe": round(sh, 2),
            "t": round(sh * np.sqrt(len(r) / 252), 2), "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
            "days": len(r)}


def event_study(E: pd.DataFrame, ret: pd.DataFrame, ew: pd.Series) -> dict:
    ar = ret.sub(ew, axis=0)
    out = {}
    cs = ar.fillna(0.0).cumsum()
    for k in (5, 21, 63):
        car = cs.shift(-k) - cs                                   # sum of days e+1..e+k
        rows = []
        for t, s in zip(*np.nonzero(E.values)):
            v = car.iat[t, s]
            if np.isfinite(v) and t + k < len(E):
                rows.append((E.index[t].to_period("M"), v))
        d = pd.DataFrame(rows, columns=["m", "car"])
        mo = d.groupby("m").car.mean()
        out[f"{k}d"] = {"mean_car": round(float(d.car.mean()), 4), "hit_rate": round(float((d.car > 0).mean()), 3),
                        "events": len(d), "months": len(mo),
                        "t_monthly": round(float(mo.mean() / mo.std() * np.sqrt(len(mo))), 2)}
    return out


def main():
    from quant.research.strategy_library import _riskfree_daily
    from quant.research.overfitting import deflated_sharpe_ratio
    from qlib_stock_test import clean, fetch
    raw = fetch()
    P = {k: raw.pivot(index="t", columns="sym", values=k).sort_index() for k in ("o", "h", "l", "c", "v", "vw")}
    P, cut, bad = clean(P)
    c = P["c"]
    ret = (c / c.shift(1) - 1).mask(bad)
    idx = c.index
    buys = fetch_buys()
    cmap = cik_map(list(c.columns))
    ev = events(buys, cmap)
    ev = ev[(ev.filed >= idx[0]) & (ev.filed <= idx[-1])]
    # SEC's bulk files lag: stop the test at the last filing date they cover, so the
    # months with no data yet do not count as "no insider buying"
    last = ev.filed.max()
    keep = idx <= last
    c, ret, idx = c[keep], ret[keep], idx[keep]
    print(f"prices {idx[0].date()} to {idx[-1].date()}, {c.shape[1]} symbols, {len(cmap)} matched by CIK; "
          f"{len(ev):,} qualifying buy filings in {ev.sym.nunique()} stocks", flush=True)

    # cluster: a second different insider buying within 30 days of an earlier buy
    ev = ev.sort_values("filed")
    cl = []
    for s, g in ev.groupby("sym"):
        for i, r in g.iterrows():
            prior = g[(g.filed < r.filed) & (g.filed >= r.filed - pd.Timedelta(days=30)) & (g.owner != r.owner)]
            if len(prior):
                cl.append(i)
    variants = {
        "primary_63d": (ev, HOLD), "hold_21d": (ev, HOLD_SHORT), "cluster_63d": (ev.loc[cl], HOLD),
        "ceo_cfo_63d": (ev[ev.ceo_cfo], HOLD), "big_100k_63d": (ev[ev.value >= BIG_VALUE], HOLD)}
    avail = ret.notna()
    ew_all = ret.mean(axis=1)
    res, series = {}, {}
    for name, (e, h) in variants.items():
        E = entry_matrix(e, idx, c.columns)
        r, n, turn = run(E, ret, h, COST_BP)
        ew = ew_all.reindex(r.index)
        act = r - ew
        series[name] = act
        res[name] = {"filings": len(e), "stocks": int(e.sym.nunique()), "avg_names_held": round(float(n.iloc[HOLD:].mean()), 1),
                     "pct_days_fallback_to_universe": round(float((n.iloc[HOLD:] < MIN_NAMES).mean()), 3),
                     "avg_daily_turnover": round(turn, 3), "total_5bp": stats(r), "active_vs_equal_weight": stats(act),
                     "dsr_active_at_house_trials": round(float(deflated_sharpe_ratio(act.dropna(), n_trials=HOUSE_TRIALS)["dsr"]), 3),
                     "psr_active_single_trial": round(float(deflated_sharpe_ratio(act.dropna(), n_trials=1)["dsr"]), 3)}
        if name == "primary_63d":
            prim_r, prim_E = r, E

    ew = ew_all.reindex(prim_r.index)
    rf = pd.Series(_riskfree_daily(prim_r.index), index=prim_r.index)
    xy = pd.concat([prim_r - rf, ew - rf], axis=1).dropna()
    beta = float(np.polyfit(xy.iloc[:, 1], xy.iloc[:, 0], 1)[0])
    a = xy.iloc[:, 0] - beta * xy.iloc[:, 1]
    act = series["primary_63d"]
    fund_corr = None
    try:
        from quant.research.allocator import backtest
        fr = backtest(excess=False)
        fr = fr[0] if isinstance(fr, tuple) else fr
        fund_corr = round(float(act.corr(fr.reindex(act.index))), 3)
    except Exception as e:
        print("fund correlation skipped:", e)
    yr = lambda r: {int(k): round(float((1 + v).prod() - 1), 4) for k, v in r.groupby(r.index.year)}
    out = {
        "as_of": str(pd.Timestamp.today().date()),
        "universe": "today's S&P 500 (survivors only), matched to SEC filings by CIK",
        "period": f"{prim_r.index.min().date()} to {prim_r.index.max().date()}",
        "rules": {"min_filing_value": MIN_VALUE, "hold_days": HOLD, "min_names": MIN_NAMES, "cost_bp": COST_BP,
                  "entry": "close of the trading day after the first trading day after the filing date"},
        "equal_weight_survivors": stats(ew),
        "variants": res,
        "primary_active_by_year": yr(act),
        "primary_beta_adjusted": {"beta_to_equal_weight": round(beta, 2), "alpha_ann": round(float(a.mean() * 252), 4),
                                  "alpha_t": round(float(a.mean() / a.std() * np.sqrt(len(a))), 2)},
        "event_study_vs_equal_weight": event_study(prim_E, ret, ew_all),
        "house_trials": HOUSE_TRIALS,
        "corr_primary_active_with_fund": fund_corr,
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
