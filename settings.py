"""
Reads config.toml (project root). An environment variable with the given name
overrides the file; the hard-coded default is used only if both are missing.

    from settings import setting
    DD_KILL = setting("risk", "dd_kill", env="DD_KILL", default=0.15)
"""
from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config.toml"


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        return tomllib.loads(CONFIG.read_text())
    except FileNotFoundError:
        return {}


def setting(section: str, key: str, env: str | None = None, default=None):
    if env and os.environ.get(env) not in (None, ""):
        raw = os.environ[env]
        base = default if default is not None else _load().get(section, {}).get(key)
        if isinstance(base, bool):
            return raw.lower() in ("1", "true", "yes")
        if isinstance(base, (int, float)):
            return type(base)(float(raw)) if isinstance(base, float) else int(float(raw))
        return raw
    return _load().get(section, {}).get(key, default)


def load_project_env() -> None:
    """Load the gitignored .env into os.environ (without overriding variables
    already set). Data modules call this at import, so API keys are present
    whether code runs from the dashboard, a script or a test. Before this,
    scripts silently ran without FRED (flat 2% risk-free instead of T-bills)."""
    env = CONFIG.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
