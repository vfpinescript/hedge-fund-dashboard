"""
Value factor test (research only; RESEARCH_IDEAS.md item 1). Pre-registered:
the published Fama-French value factor (HML: cheap minus expensive stocks by
book-to-market), no parameters chosen by us, so it adds one trial, not many.

Questions:
  1. Has value paid, and has it held up in each era (1926-63, 1963-2006, 2007 on)?
  2. Can an investor actually get it? Compare HML with the tradable ETF spread
     IWD (Russell 1000 Value) minus IWF (Russell 1000 Growth).
  3. Would it diversify the fund? Correlation with the fund's monthly returns
     above T-bills (allocator.backtest, the corrected live-book replay).

    ./venv/bin/python scripts/research/value_factor_test.py
Needs data_cache/ff_monthly.csv from scripts/research/fetch_famafrench.py.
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


def stats(m: pd.Series) -> dict:
    """Monthly returns (decimal) -> annual mean, vol, Sharpe, t-stat, worst drawdown."""
    m = m.dropna()
    eq = (1 + m).cumprod()
    sh = m.mean() / m.std() * np.sqrt(12)
    return {"months": int(len(m)), "ann_return": round(float(m.mean() * 12), 4),
            "ann_vol": round(float(m.std() * np.sqrt(12)), 4), "sharpe": round(float(sh), 2),
            "t_stat": round(float(m.mean() / m.std() * np.sqrt(len(m))), 2),
            "worst_drawdown": round(float((eq / eq.cummax() - 1).min()), 3)}


def main():
    ff = pd.read_csv(ROOT / "data_cache" / "ff_monthly.csv", index_col=0, parse_dates=True) / 100
    ff.index = ff.index.to_period("M")
    hml = ff["hml"]
    out = {"source": "Kenneth French data library via OpenBB (CRSP, includes delisted firms)",
           "as_of_month": str(ff.index[-1])}

    eras = {"1926-07 to 1963-06": ("1926-07", "1963-06"), "1963-07 to 2006-12": ("1963-07", "2006-12"),
            "2007-01 to now": ("2007-01", None), "full history": (None, None)}
    out["hml_by_era"] = {k: stats(hml[a:b]) for k, (a, b) in eras.items()}
    out["others_2007_on"] = {c: stats(ff[c]["2007-01":]) for c in ("mkt_rf", "smb", "rmw", "cma", "mom")}

    from quant.research.composites import _returns
    iwd, iwf = _returns("IWD"), _returns("IWF")
    spread_d = pd.concat([iwd, iwf], axis=1).dropna()
    m = (1 + spread_d).groupby(spread_d.index.to_period("M")).prod() - 1
    etf = (m.iloc[:, 0] - m.iloc[:, 1]).iloc[1:-1]                 # full months only
    j = pd.concat({"hml": hml, "etf": etf}, axis=1).dropna()
    out["tradable_check_IWD_minus_IWF"] = {"period": f"{j.index[0]} to {j.index[-1]}",
                                           "corr_with_hml": round(float(j.corr().iloc[0, 1]), 2),
                                           "etf_spread": stats(j["etf"]), "hml_same_months": stats(j["hml"])}

    from quant.research.allocator import backtest
    from quant.research.validation import excess_of
    tot = backtest(excess=False)
    fm = (1 + excess_of(tot)).groupby(tot.index.to_period("M")).prod() - 1
    k = pd.concat({"fund": fm, "hml": hml, "mom": ff["mom"], "mkt": ff["mkt_rf"]}, axis=1).dropna()
    out["diversification_vs_fund"] = {"period": f"{k.index[0]} to {k.index[-1]}",
                                      "corr_fund_hml": round(float(k.corr().loc["fund", "hml"]), 2),
                                      "corr_fund_mom": round(float(k.corr().loc["fund", "mom"]), 2),
                                      "corr_fund_mkt": round(float(k.corr().loc["fund", "mkt"]), 2)}
    (ROOT / "data_cache" / "value_factor_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
