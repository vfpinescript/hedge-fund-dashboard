#!/usr/bin/env python
"""
Find every single-asset strategy + asset combination that is NEGATIVE in BOTH the
full-history backtest (CAGR < 0) and the forward test (return since FORWARD_START
< 0), and write them to quant/research/pruned_combos.json. The dashboard then
hides those combos from the Backtest asset list, Strategy Matrix, Forward Test and
Leaderboard. Assets are never removed outright: an asset stays wherever at least
one strategy is not losing on both. Re-run to refresh as the forward window grows.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant.research.strategy_library import (  # noqa: E402
    STRATEGIES, INSTRUMENT_GROUPS, _strategy_returns)

FORWARD_START = "2026-07-01"
OUT = ROOT / "quant" / "research" / "pruned_combos.json"


def main():
    singles = {k: v for k, v in STRATEGIES.items()
               if v.get("mode") not in ("pairs", "composite")}
    assets = list(dict.fromkeys(s for g in INSTRUMENT_GROUPS.values() for s in g))
    pruned, checked = {}, 0
    for a in assets:
        for sid, spec in singles.items():
            try:
                s, _ = _strategy_returns(spec, a)
            except Exception:
                continue
            s = s.dropna()
            if len(s) < 250:
                continue
            eq = float((1 + s).prod())
            cagr = eq ** (252 / len(s)) - 1 if eq > 0 else -1.0
            f = s[s.index >= FORWARD_START]
            if len(f) < 10:
                continue
            fwd = float((1 + f).prod() - 1)
            checked += 1
            if cagr < 0 and fwd < 0:
                pruned.setdefault(sid, []).append(a)
    n = sum(len(v) for v in pruned.values())
    OUT.write_text(json.dumps({"forward_start": FORWARD_START, "checked": checked,
                               "n_pruned": n, "pruned": pruned}, indent=1))
    print(f"checked {checked} combos, pruned {n} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
