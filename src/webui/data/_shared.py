"""Shared utilities for webui data modules."""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project src is on path
_project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

from ietf_analyzer.config import Config
from ietf_analyzer.db import Database

# Simple TTL cache for expensive computations (t-SNE, clustering, similarity)
_cache: dict[str, tuple[float, object]] = {}
_CACHE_TTL = 300  # 5 minutes


def _extract_month(time_str: str | None) -> str:
    """Normalize a date string to YYYY-MM (or "unknown" if unparseable)."""
    if not time_str:
        return "unknown"
    s = time_str.strip()
    if len(s) >= 7 and s[4] == '-' and s[5:7].isdigit():
        return s[:7]  # ISO 8601: YYYY-MM-DD...
    if len(s) >= 6 and s[:6].isdigit():
        return s[:4] + '-' + s[4:6]  # Compact: YYYYMMDD → YYYY-MM
    if len(s) >= 4 and s[:4].isdigit():
        return s[:4] + '-01'  # Year-only / year-prefixed junk (e.g. "2015/CD Amd 2")
    return "unknown"

def _cached(key: str, fn, ttl: float = _CACHE_TTL):
    """Return cached result or compute and cache it."""
    now = time.monotonic()
    if key in _cache:
        ts, val = _cache[key]
        if now - ts < ttl:
            return val
    val = fn()
    _cache[key] = (now, val)
    return val

def get_db() -> Database:
    """Get a Database instance using default config."""
    config = Config.load()
    return Database(config)
