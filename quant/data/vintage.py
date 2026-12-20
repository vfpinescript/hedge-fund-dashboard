"""
Point-in-time data: dated snapshots of the price history the fund uses, so a
backtest can be replayed on exactly the data that existed on a given day, and so
we can see when the vendor rewrites history.

    snapshot(tag)          save every fund input series to data_cache/frozen/<tag>/
                           + a manifest with a SHA-256 of each series
    revisions(tag)         compare that snapshot with today's data
    DATA_SNAPSHOT=<dir>    makes quant.data.loader serve prices from a snapshot
                           (reproducible replay, no network)

Revisions are judged on daily RETURNS, not price levels: Yahoo's total-return
adjustment rescales all past prices at every dividend, which changes levels but
not returns. A changed return on an old day is a real rewrite of history.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "data_cache" / "frozen"
MANIFESTS = ROOT / "quant" / "data" / "snapshots"     # committed: small JSON only


def fund_symbols() -> list:
    from quant.research.composites import TREND_BASKET, RP_BASKET, TECH_BASKET
    from quant.research.allocator import LIVE_PAIRS
    pairs = [s for a, b, *_ in LIVE_PAIRS for s in (a, b)]
    return sorted(set(TREND_BASKET + RP_BASKET + TECH_BASKET + pairs + ["SPY"]))


def _digest(close: pd.Series) -> str:
    r = close.pct_change().dropna().round(10)
    payload = "\n".join(f"{d:%Y-%m-%d},{v:.10f}" for d, v in r.items())
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def snapshot(tag: str, symbols: list | None = None) -> dict:
    from quant.data.loader import load_ohlcv, to_yahoo
    symbols = symbols or fund_symbols()
    out_dir = FROZEN / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    man = {"tag": tag, "taken_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
           "source": "Yahoo total return (auto_adjust) via quant.data.loader", "series": {}}
    for s in symbols:
        try:
            df = load_ohlcv(s, bars=100_000, clean=False)
        except Exception as e:
            man["series"][s] = {"error": str(e)[:80]}
            continue
        df.to_parquet(out_dir / f"{to_yahoo(s)}.parquet")
        man["series"][s] = {"rows": int(len(df)), "first": str(df.index[0])[:10],
                            "last": str(df.index[-1])[:10], "returns_sha256": _digest(df["close"])}
    from quant.data.macro import riskfree_series     # cash / financing rate
    rf = riskfree_series()
    if len(rf):
        rf.rename("rate").to_frame().to_parquet(out_dir / "_DGS3MO.parquet")
        man["series"]["_DGS3MO"] = {"rows": int(len(rf)), "first": str(rf.index[0])[:10],
                                    "last": str(rf.index[-1])[:10], "source": "FRED DGS3MO"}
    else:
        man["series"]["_DGS3MO"] = {"error": "FRED unavailable"}
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{tag}.json").write_text(json.dumps(man, indent=1))
    return man


def revisions(tag: str, tol: float = 1e-6) -> dict:
    """Which series had past daily returns rewritten since snapshot `tag`."""
    from quant.data.loader import load_ohlcv, to_yahoo
    src = FROZEN / tag
    out = {"tag": tag, "changed": {}, "unchanged": 0, "missing_snapshot": []}
    man = json.loads((MANIFESTS / f"{tag}.json").read_text())
    for s in man["series"]:
        if s.startswith("_"):
            continue
        f = src / f"{to_yahoo(s)}.parquet"
        if not f.exists():
            out["missing_snapshot"].append(s)
            continue
        old = pd.read_parquet(f)["close"].pct_change()
        new = load_ohlcv(s, bars=100_000, clean=False)["close"].pct_change()
        both = pd.concat([old, new], axis=1, keys=["old", "new"]).dropna()
        diff = (both["old"] - both["new"]).abs()
        bad = diff[diff > tol]
        if len(bad):
            out["changed"][s] = {"days_changed": int(len(bad)),
                                 "max_return_change_bps": round(float(bad.max()) * 1e4, 2),
                                 "first_changed": str(bad.index[0])[:10],
                                 "last_changed": str(bad.index[-1])[:10]}
        else:
            out["unchanged"] += 1
    return out
