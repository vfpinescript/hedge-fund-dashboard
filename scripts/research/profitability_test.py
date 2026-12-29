"""
Profitability factor test (research only; follows the value test).

Fama-French RMW: robust minus weak operating profitability. Chosen AFTER seeing
that it was the only classic factor still positive since 2007, so 2007 on is
in-sample. The cleaner evidence is after publication: Novy-Marx (2013) "The
other side of value", and Fama-French adding RMW in their 5-factor model
(2015). Nobody could trade on it knowingly before then.

Tradable checks: quality ETFs minus the market. SPHQ (S&P 500 Quality, from
2005; its index rules changed over time) and QUAL (MSCI USA Quality, from
2013). Quality indexes mix profitability with other traits, so they are proxies.

    ./venv/bin/python scripts/research/profitability_test.py
Needs data_cache/ff_monthly.csv from scripts/research/fetch_famafrench.py.
"""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.research.value_factor_test import stats  # noqa: E402


def monthly(sym):
    from quant.research.composites import _returns
    r = _returns(sym)
    m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    return m.iloc[1:-1]                                   # full months only


def main():
    ff = pd.read_csv(ROOT / "data_cache" / "ff_monthly.csv", index_col=0, parse_dates=True) / 100
    ff.index = ff.index.to_period("M")
    rmw = ff["rmw"].dropna()
    out = {"source": "Kenneth French data library via OpenBB", "as_of_month": str(ff.index[-1]),
           "note": "RMW chosen after seeing post-2007 results; post-publication is the cleaner test"}
    eras = {"1963-07 to 2006-12": ("1963-07", "2006-12"),
            "2007-01 to 2012-12 (before publication)": ("2007-01", "2012-12"),
            "2013-01 to now (after publication)": ("2013-01", None),
            "full history": (None, None)}
    out["rmw_by_era"] = {k: stats(rmw[a:b]) for k, (a, b) in eras.items()}

    spy = monthly("SPY")
    out["tradable"] = {}
    for etf in ("SPHQ", "QUAL"):
        try:
            q = monthly(etf)
        except Exception as e:
            out["tradable"][etf] = {"error": str(e)[:100]}
            continue
        j = pd.concat({"etf_minus_spy": q - spy, "rmw": rmw, "etf": q, "spy": spy}, axis=1).dropna()
        out["tradable"][etf] = {
            "period": f"{j.index[0]} to {j.index[-1]}",
            "corr_spread_with_rmw": round(float(j[["etf_minus_spy", "rmw"]].corr().iloc[0, 1]), 2),
            "spread_vs_spy": stats(j["etf_minus_spy"]),
            "etf_alone": stats(j["etf"]), "spy_alone": stats(j["spy"])}

    from quant.research.allocator import backtest
    from quant.research.validation import excess_of
    tot = backtest(excess=False)
    fm = (1 + excess_of(tot)).groupby(tot.index.to_period("M")).prod() - 1
    k = pd.concat({"fund": fm, "rmw": rmw}, axis=1).dropna()
    out["corr_with_fund"] = round(float(k.corr().iloc[0, 1]), 2)
    (ROOT / "data_cache" / "profitability_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
