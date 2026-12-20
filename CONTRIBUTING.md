# How to change this project safely

## 1. Work on a branch, never straight on `main`

```bash
git switch -c my-change          # new branch for one piece of work
# ... edit, test, commit ...
git switch main
git merge --no-ff my-change      # one merge commit per change, easy to undo
git push origin main
```

`main` is what the cloud rebalancer runs. Anything half-finished stays on its
branch. Two Claude sessions working at once must each use their own branch.

## 2. Run the tests before merging

```bash
./venv/bin/python -m pytest
```

They run offline in about two seconds and also run automatically on GitHub for
every push (`.github/workflows/tests.yml`). They cover the kill switch and
drawdown limit, order planning (half-hedged pairs, whole-share shorts,
long/short flips), order routing (closing auction, limit price caps), the cost
measurement, and regression tests for bugs already found (weekend prices,
risk parity over-investment, equal-risk allocator collapse).

## 3. Settings live in `config.toml`

Risk limits, monitoring thresholds and execution settings. An environment
variable with the name shown in `[brackets]` overrides the file.

## 4. Strategy code is frozen

`quant/research/allocator.py`, `composites.py` and `pairs.py` are hashed in
`quant/research/shortlist.json` (the lockbox from step 3). Changing them makes
`tests/test_research.py::test_frozen_shortlist_matches_current_code` fail on
purpose. If the change is deliberate (a real bug fix), re-freeze, which
restarts the 126-day forward test:

```bash
./venv/bin/python -c "from quant.research.validation import freeze; freeze(['FXE','GEF.B','GEF-B'], 'YYYY-MM-DD')"
./venv/bin/python scripts/validate.py
```

## 5. Secrets

API keys live only in `.env` (gitignored) and in GitHub repository secrets.
Never commit them.

## 6. Broken `pip` after moving the folder

If `./venv/bin/pip` says "bad interpreter", use `./venv/bin/python -m pip ...`
or rebuild the venv: `python3 -m venv --clear venv && ./venv/bin/python -m pip install -r requirements-dev.txt`.
