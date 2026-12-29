"""
Step 3: stricter testing. Four checks, each designed to make a good backtest
harder to fake:

1. trial_count()   Every single-asset strategy x asset the project has scored,
                   plus every composite. Many of them are near-copies of each
                   other, so we also estimate the EFFECTIVE number of
                   independent tries from how correlated their returns are
                   (participation ratio of the correlation eigenvalues). The
                   fund's DSR is then re-scored against that number, not the
                   flattering 35 composites.
2. cost_stress()   Re-run the fund with trading costs x1, x2, x3 (borrow fees,
                   leverage interest and broker no-short rules always on).
3. stability()     Sharpe in the first half of history vs the second half,
                   per sleeve and for the fund. A real edge should not vanish.
4. lockbox()       The frozen shortlist (shortlist.json) is judged ONLY on days
                   after its freeze date, against pass/fail rules written down
                   at freeze time. The code hash proves nothing was retuned.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .overfitting import deflated_sharpe_ratio

HERE = Path(__file__).resolve().parent
SHORTLIST = HERE / "shortlist.json"
TRIALS_CACHE = HERE.parents[1] / "data_cache" / "trial_count.json"


def _sharpe(r):
    r = pd.Series(r).dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 20 and r.std() > 0 else float("nan")


def _stats(r, excess=None):
    """Growth, vol and drawdown from total returns `r`; Sharpe from returns above
    the T-bill rate (`excess`) when given, else from `r`."""
    r = pd.Series(r).dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    sh = _sharpe(excess.reindex(r.index)) if excess is not None else _sharpe(r)
    return {"cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else float("nan"),
            "vol": float(r.std() * np.sqrt(252)), "sharpe": sh,
            "max_dd": float((eq / eq.cummax() - 1).min()), "days": int(len(r))}


def excess_of(r: pd.Series) -> pd.Series:
    """Daily returns above the T-bill rate."""
    from .strategy_library import _riskfree_daily
    return r - _riskfree_daily(r.index).values


# ---------------------------------------------------------------- 1. trials
def trial_count(refresh: bool = False, years: int = 10) -> dict:
    """Raw and effective number of strategies tried across the whole project."""
    if TRIALS_CACHE.exists() and not refresh:
        return json.loads(TRIALS_CACHE.read_text())
    from .strategy_library import STRATEGIES, INSTRUMENT_GROUPS, _strategy_returns
    from .composites import COMPOSITES
    singles = {k: v for k, v in STRATEGIES.items() if v.get("mode") not in ("pairs", "composite")}
    assets = list(dict.fromkeys(s for g in INSTRUMENT_GROUPS.values() for s in g))
    cols = {}
    for a in assets:
        for sid, spec in singles.items():
            try:
                s, _ = _strategy_returns(spec, a)
            except Exception:
                continue
            s = s.dropna()
            if len(s) >= 250:
                cols[f"{sid}|{a}"] = s
    for cid, spec in COMPOSITES.items():
        if cid == "fund_allocator":
            continue
        try:
            s = spec["fn"]()[0]
            if s is not None and len(s) >= 250:
                cols[f"comp|{cid}"] = s
        except Exception:
            pass
    df = pd.DataFrame(cols).sort_index()
    # weekdays only: crypto trades 7 days a week, and mixing its weekend rows into
    # the calendar used to push every stock/ETF/FX strategy below the coverage
    # threshold (fixed 2026-12-29; before that the count used crypto streams only)
    df = df[df.index.dayofweek < 5]
    df = df[df.index >= df.index[-1] - pd.DateOffset(years=years)]
    df = df.loc[:, df.notna().mean() > 0.8].fillna(0.0)
    corr = np.nan_to_num(np.corrcoef(df.values.T))
    eig = np.clip(np.linalg.eigvalsh(corr), 0, None)
    # Two estimates of how many truly independent bets were tried:
    #  - participation ratio: shrinks hard when one market factor dominates
    #    (flattering), so it is only reported;
    #  - number of independent directions needed to explain 95% of the variation
    #    across all strategies (conservative). The DSR uses the larger one.
    n_pr = float(eig.sum() ** 2 / (eig ** 2).sum())
    srt = np.sort(eig)[::-1]
    n95 = int(np.searchsorted(np.cumsum(srt) / srt.sum(), 0.95) + 1)
    n_eff = max(n_pr, n95)
    sharpes = df.apply(_sharpe)
    kinds = pd.Series([c.split("|", 1)[1] if not c.startswith("comp|") else "composite"
                       for c in df.columns])
    out = {"raw_trials": int(len(cols)), "used_for_correlation": int(df.shape[1]),
           "distinct_assets_in_correlation": int(kinds.nunique()),
           "participation_ratio": int(round(n_pr)), "n_for_95pct_variance": n95,
           "effective_trials": int(round(n_eff)), "window_years": years,
           "sharpe_dispersion_ann": float(sharpes.std()),
           "note": ("Lower bound: parameter variants explored in chat sessions and "
                    "since-deleted strategies are not in the code and can't be counted.")}
    TRIALS_CACHE.parent.mkdir(exist_ok=True)
    TRIALS_CACHE.write_text(json.dumps(out, indent=1))
    return out


def rescored_dsr(fund: pd.Series, trials: dict) -> dict:
    """Fund DSR against 35 composites (old), effective, and raw trial counts.
    Uses the real cross-strategy Sharpe dispersion, not the estimator's SE."""
    sd = trials["sharpe_dispersion_ann"] / np.sqrt(252)
    out = {}
    for label, n in [("old_35_composites", 35),
                     ("effective_trials", trials["effective_trials"]),
                     ("raw_trials", trials["raw_trials"])]:
        d = deflated_sharpe_ratio(fund.values, n_trials=max(2, n), sr_trials_std=sd)
        out[label] = {"n": n, "dsr": round(d["dsr"], 3), "verdict": d["verdict"],
                      "sharpe_needed_ann": round(d["sr_star_ann"], 2)}
    return out


# ---------------------------------------------------------------- 2. costs
def cost_stress(mults=(1.0, 2.0, 3.0)) -> dict:
    from .allocator import sleeve_streams, backtest
    out = {}
    for m in mults:
        tot = backtest(sleeve_streams(cost_mult=m), cost_mult=m, excess=False)
        out[f"x{m:g}"] = _stats(tot, excess_of(tot))
    return out


# ---------------------------------------------------------------- 3. stability
def stability(streams: pd.DataFrame, fund: pd.Series) -> dict:
    """Sharpe above T-bills, first half vs second half. `fund` = total returns;
    sleeves are treated as fully funded (their return minus the T-bill rate)."""
    cut = fund.index[len(fund) // 2]
    out = {"split_date": str(cut.date())}
    for name, s in [*streams.items(), ("FUND", fund)]:
        s = excess_of(s)
        a, b = s[s.index < cut], s[s.index >= cut]
        out[name] = {"first_half": round(_sharpe(a), 2), "second_half": round(_sharpe(b), 2)}
    return out


# ---------------------------------------------------------------- 4. lockbox
def code_hash() -> str:
    from . import allocator, composites, pairs
    parts = [inspect.getsource(m) for m in (allocator, composites, pairs)]
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16]


def freeze(not_shortable: list, as_of: str) -> dict:
    """Write the frozen shortlist with pre-registered pass/fail rules."""
    spec = {
        "frozen_on": as_of,
        "code_hash": code_hash(),
        "members": {
            "fund_allocator": "the live fund (alpaca/fund.py on MAIN)",
            "trend": "diversified trend sleeve", "rp": "risk parity sleeve",
            "voltech": "vol-managed tech sleeve",
        },
        "not_shortable": sorted(not_shortable),
        "rules": {
            "review_after_trading_days": 126,
            "fail_if_max_dd_worse_than": -0.12,
            "fail_if_sharpe_below": 0.0,
            "fail_if_vol_above": 0.12,
            "meaning": ("Judged only on days after frozen_on. If the fund fails any "
                        "rule at review, it is pulled from live trading. No retuning: "
                        "a changed code_hash voids the lockbox and restarts the clock."),
        },
    }
    SHORTLIST.write_text(json.dumps(spec, indent=1))
    return spec


def lockbox(fund: pd.Series) -> dict:
    """`fund` = total daily returns; Sharpe is judged above the T-bill rate."""
    if not SHORTLIST.exists():
        return {"status": "no shortlist frozen"}
    spec = json.loads(SHORTLIST.read_text())
    rules = spec["rules"]
    if spec["code_hash"] != code_hash():
        return {"status": "VOID: strategy code changed after freeze", "frozen_on": spec["frozen_on"]}
    post = fund[fund.index > pd.Timestamp(spec["frozen_on"])]
    st = _stats(post, excess_of(post)) if len(post) > 20 else {"days": int(len(post))}
    out = {"frozen_on": spec["frozen_on"], "days": int(len(post)),
           "review_after": rules["review_after_trading_days"], "stats": st}
    if len(post) < rules["review_after_trading_days"]:
        out["status"] = f"PENDING: {len(post)} of {rules['review_after_trading_days']} days"
        return out
    fails = []
    if st["max_dd"] < rules["fail_if_max_dd_worse_than"]:
        fails.append("drawdown")
    if st["sharpe"] < rules["fail_if_sharpe_below"]:
        fails.append("sharpe")
    if st["vol"] > rules["fail_if_vol_above"]:
        fails.append("volatility")
    out["status"] = "FAIL: " + ", ".join(fails) if fails else "PASS"
    return out
