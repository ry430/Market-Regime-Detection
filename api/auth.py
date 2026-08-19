"""
auth.py
-------
Optional API-key protection for the expensive endpoint (/api/pipeline/run).

Design:
- The key lives ONLY in an environment variable (`API_KEY`), set in Railway's
  dashboard (Variables tab) -- never in code, never in git, never in the
  repo's .env.example (which documents the variable NAME, not a value).
- If `API_KEY` is unset, auth is a no-op and the API stays fully open --
  that's the default, so a fresh clone/local dev/an intentionally-open demo
  all keep working with zero configuration.
- Deliberately has ZERO fastapi import so this logic is directly testable
  with plain function calls -- see main.py for the thin FastAPI dependency
  (`require_api_key`) that wraps `check_api_key` for actual routes.

Honest limitation, not hidden anywhere: this protects the API from casual/
automated abuse and keeps the key out of the public repo and the shipped
frontend bundle. It does NOT protect the key from someone who has it and
chooses to inspect their own browser's network tab -- there's no way for a
100% static frontend to call a "hidden" secret without eventually putting it
on the wire. See DEPLOYMENT.md for what stronger protection would require.
"""
from __future__ import annotations

import hmac
import os


def _get_configured_key() -> str:
    """Read fresh from the environment on every call (not cached at import
    time) so tests can monkeypatch os.environ without reloading the module."""
    return os.environ.get("API_KEY", "").strip()


def is_auth_enabled() -> bool:
    return bool(_get_configured_key())


def check_api_key(provided_key: str | None) -> bool:
    """Pure logic: would this key be accepted? True if auth is disabled
    (no API_KEY configured) or the provided key matches, via a constant-time
    comparison so response timing can't be used to guess the key character
    by character."""
    configured = _get_configured_key()
    if not configured:
        return True
    if not provided_key:
        return False
    return hmac.compare_digest(provided_key, configured)
