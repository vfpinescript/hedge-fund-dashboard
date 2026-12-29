"""
Yen carry-trade stress test (research only; RESEARCH_IDEAS.md item 2).

Pre-registered episode rule (set before looking): every non-overlapping
20-trading-day window in which FXY (the yen ETF) rose by 6% or more. Windows
are found greedily from the largest rise down, so each episode is the
sharpest part of its yen jump.

For each episode:
  1. what the fund actually did then (allocator.backtest replay, the book it
     really held, total return incl. costs and cash interest), and how much
     of that came from its currency positions (UUP, FXE, FXY);
  2. what TODAY's book would do if the same daily moves repeated.
Also: the largest single-day loss of today's book across all episode days,
and today's FX exposure.

    ./venv/bin/python scripts/research/yen_stress_test.py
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

FX = ["UUP", "FXE", "FXY"]
WIN, RISE = 20, 0.06


def episodes(fxy: pd.Series) -> list:
    lvl = (1 + fxy.fillna(0)).cumprod()
    rise = (lvl / lvl.shift(WIN) - 1).dropna()
    taken, out = np.zeros(len(lvl), bool), []
    pos = {d: i for i, d in enumerate(lvl.index)}
    for d, v in rise.sort_values(ascending=False).items():
        if v < RISE:
            break
        e = pos[d]; s = e - WIN
        if taken[max(0, s - WIN):e + WIN].any():
            continue
        taken[s:e + 1] = True
        out.append((lvl.index[s + 1], d, float(v)))
    return sorted(out)


def main():
    from quant.research import allocator as A
    total, book = A.backtest(excess=False, return_book=True)
    names = list(book.columns)
    panel = A._load_panel(names).reindex(book.index)
    today = pd.Series(A.target_weights()["weights"]).reindex(names).fillna(0.0)
    eps = episodes(panel["FXY"].dropna())

    def comp(r):
        return float((1 + r).prod() - 1)

    rows = []
    for s, e, rise in eps:
        P = panel.loc[s:e].fillna(0.0)
        H = book.loc[s:e]
        fx_part = (H[FX] * P[FX]).sum(axis=1)
        today_daily = P @ today
        rows.append({
            "window": f"{s.date()} to {e.date()}", "fxy_rise": round(rise, 3),
            "spy": round(comp(P["SPY"]), 3),
            "fund_then": round(comp(total.loc[s:e]), 3),
            "fund_then_fx_part": round(comp(fx_part), 3),
            "fxy_weight_then_start": round(float(H["FXY"].iloc[0]), 3),
            "todays_book": round(comp(today_daily), 3),
            "todays_book_fx_part": round(comp(P[FX] @ today[FX]), 3),
            "todays_book_worst_day": round(float(today_daily.min()), 3)})

    fx_days = pd.concat([panel.loc[s:e] for s, e, _ in eps]).fillna(0.0)
    out = {"rule": f"non-overlapping {WIN}-day windows with FXY up >= {RISE:.0%}",
           "n_episodes": len(rows), "episodes": rows,
           "today": {"fx_weights": {k: round(float(today[k]), 3) for k in FX},
                     "gross": round(float(today.abs().sum()), 3)},
           "summary": {
               "fund_then_avg": round(float(np.mean([r["fund_then"] for r in rows])), 3),
               "fund_then_worst": round(min(r["fund_then"] for r in rows), 3),
               "todays_book_avg": round(float(np.mean([r["todays_book"] for r in rows])), 3),
               "todays_book_worst": round(min(r["todays_book"] for r in rows), 3),
               "todays_book_worst_single_day": round(float((fx_days @ today).min()), 3),
               "spy_avg": round(float(np.mean([r["spy"] for r in rows])), 3)}}
    (ROOT / "data_cache" / "yen_stress_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
