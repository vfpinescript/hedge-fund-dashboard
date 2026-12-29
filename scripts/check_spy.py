"""
SPY data sanity check against live, independent references.

Compares the yearly SPY total returns our backtests use (quant/data/loader.py
via composites._returns) with three sources fetched live on every run:

  1. S&P 500 Total Return index (^SP500TR), daily levels published by S&P Dow
     Jones Indices, via Yahoo Finance. Same distributor as our SPY prices, but a
     different series computed by the index provider.
  2. NYU Stern (Aswath Damodaran) annual S&P 500 returns including dividends,
     an academic dataset computed independently, updated every January.
  3. Alpaca SPY daily bars, adjusted for splits and dividends: a different data
     vendor (free history starts in 2020).

SPY should trail the index by roughly its 0.09%/yr fee. A year fails when the
gap is larger than the tolerance below. Writes data_cache/spy_sanity.json and
exits 1 if any check fails, so it can run in CI.

    ./venv/bin/python scripts/check_spy.py
"""
from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from settings import load_project_env  # noqa: E402

load_project_env()

DAMODARAN_URL = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html"
TOL_INDEX = 0.50      # pts/yr vs ^SP500TR (expected gap about -0.1)
TOL_DAMODARAN = 1.00  # pts/yr vs NYU (own dividend method, slightly looser)
TOL_ALPACA = 0.30     # pts/yr vs Alpaca SPY (same ETF, different vendor)
FIRST_YEAR = 2004
OUT = ROOT / "data_cache" / "spy_sanity.json"


def yearly(levels: pd.Series) -> pd.Series:
    """Calendar-year % returns from a daily level series (full years only)."""
    s = levels.dropna().sort_index()
    gaps = s.index.to_series().diff().dt.days
    if (gaps > 10).any():                    # keep only the continuous tail after a data hole
        s = s.loc[gaps[gaps > 10].index[-1]:]
    ye = s.groupby(s.index.year).last()
    r = ye.pct_change() * 100
    first_full = s.index[0].year + (0 if (s.index[0].month, s.index[0].day) <= (1, 5) else 1)
    last_full = s.index[-1].year - (0 if s.index[-1].month == 12 and s.index[-1].day >= 28 else 1)
    return r.loc[(r.index > first_full) & (r.index <= last_full)]


def ours() -> pd.Series:
    from quant.research.composites import _returns
    r = _returns("SPY")
    return yearly((1 + r).cumprod())


def sp500tr() -> pd.Series:
    import yfinance as yf
    d = yf.download("^SP500TR", start=f"{FIRST_YEAR - 1}-12-01", auto_adjust=False, progress=False)
    c = d["Close"]
    c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    return yearly(c)


def damodaran() -> pd.Series:
    html = requests.get(DAMODARAN_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    t = pd.read_html(io.StringIO(html))[0]
    hdr = t.index[t.iloc[:, 0].astype(str).str.strip() == "Year"][0]
    col = [i for i, v in enumerate(t.iloc[hdr].astype(str)) if "S&P 500" in v][0]
    rows = t.iloc[hdr + 1:, [0, col]].dropna()
    rows = rows[rows.iloc[:, 0].astype(str).str.fullmatch(r"\d{4}")]
    s = pd.Series(rows.iloc[:, 1].astype(str).str.rstrip("%").astype(float).values,
                  index=rows.iloc[:, 0].astype(int).values)
    return s


def alpaca() -> pd.Series:
    from alpaca.client import Alpaca
    a = Alpaca(key_env="ALPACA_API_KEY_ID", secret_env="ALPACA_API_SECRET_KEY")
    b = pd.DataFrame(a.daily_bars("SPY", days=4000, adjustment="all"))
    b["t"] = pd.to_datetime(b["t"]).dt.tz_localize(None)
    return yearly(b.set_index("t")["c"])


def compare(our: pd.Series, ref: pd.Series, tol: float) -> dict:
    yrs = sorted(set(our.index) & set(ref.index))
    yrs = [y for y in yrs if y >= FIRST_YEAR]
    rows = [{"year": int(y), "ours": round(float(our[y]), 2), "ref": round(float(ref[y]), 2),
             "gap": round(float(our[y] - ref[y]), 2)} for y in yrs]
    bad = [r for r in rows if abs(r["gap"]) > tol]
    gaps = [r["gap"] for r in rows]
    return {"years": len(rows), "tolerance_pts": tol,
            "mean_gap": round(sum(gaps) / len(gaps), 3) if gaps else None,
            "max_abs_gap": round(max(map(abs, gaps)), 2) if gaps else None,
            "failures": bad, "rows": rows, "ok": bool(rows) and not bad}


def main() -> int:
    our = ours()
    report = {"as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": {}}
    for name, fn, tol in (("sp500tr_index", sp500tr, TOL_INDEX),
                          ("nyu_damodaran", damodaran, TOL_DAMODARAN),
                          ("alpaca_spy", alpaca, TOL_ALPACA)):
        try:
            report["sources"][name] = compare(our, fn(), tol)
        except Exception as e:                       # a source being down is not a data error
            report["sources"][name] = {"ok": None, "error": f"{type(e).__name__}: {str(e)[:150]}"}
    checked = [v for v in report["sources"].values() if v.get("ok") is not None]
    report["ok"] = bool(checked) and all(v["ok"] for v in checked)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))

    print(f"SPY sanity check {report['as_of']}")
    for name, v in report["sources"].items():
        if v.get("ok") is None:
            print(f"  {name:15} UNAVAILABLE  {v['error']}")
        else:
            print(f"  {name:15} {'PASS' if v['ok'] else 'FAIL'}  {v['years']} yrs, "
                  f"mean gap {v['mean_gap']:+.2f}, max |gap| {v['max_abs_gap']:.2f} (tol {v['tolerance_pts']})")
            for f in v["failures"]:
                print(f"      {f['year']}: ours {f['ours']:.2f} vs {f['ref']:.2f}")
    print("RESULT:", "PASS" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
