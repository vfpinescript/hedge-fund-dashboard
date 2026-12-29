"""
Fetch Fama-French US factor returns via OpenBB (research only, not the fund).

Runs in the separate research environment (venv-research) so OpenBB's
dependencies never touch the fund's venv:

    HOME=$TMPDIR/obbhome ./venv-research/bin/python scripts/research/fetch_famafrench.py

Source: Kenneth French's data library (Dartmouth), built from CRSP, which
includes delisted companies, so these returns are free of survivorship bias.
Writes data_cache/ff_monthly.csv (market, size, value, profitability,
investment, risk-free and momentum factor returns).
"""
import asyncio
from pathlib import Path

import pandas as pd
from openbb_famafrench.models.factors import FamaFrenchFactorsFetcher

OUT = Path(__file__).resolve().parents[2] / "data_cache" / "ff_monthly.csv"


async def get(factor):
    r = await FamaFrenchFactorsFetcher.fetch_data({"region": "america", "factor": factor,
                                                    "frequency": "monthly"}, {})
    rows = r.result if hasattr(r, "result") else r
    df = pd.DataFrame([x.model_dump() for x in rows])
    df = df.set_index(pd.to_datetime(df.pop("date"))).sort_index()
    return df.dropna(axis=1, how="all").select_dtypes("number")


async def main():
    f3, f5, mom = await asyncio.gather(get("3_factors"), get("5_factors"), get("momentum"))
    df = f3.combine_first(f5).combine_first(mom)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT)
    print(df.columns.tolist(), df.index[0].date(), df.index[-1].date(), len(df), "months")
    print(df.tail(3))


asyncio.run(main())
