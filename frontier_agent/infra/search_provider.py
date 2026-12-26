"""Local web search selection shared by preflight, Docker and tool dispatch."""

from __future__ import annotations

import os
from collections.abc import Mapping

_PROVIDER_NAMES = ("serper", "parallel", "keenable", "contextdev")
PROVIDER_ERROR = f"WEB_SEARCH_PROVIDER must be one of: {', '.join(_PROVIDER_NAMES)}."


def selected_search_provider(environ: Mapping[str, str] | None = None) -> str:
    """Keep Serper as the default even when another provider's key is present."""
    env = os.environ if environ is None else environ
    return (env.get("WEB_SEARCH_PROVIDER") or "serper").strip().lower()


def valid_search_provider(value: str | None = None) -> bool:
    """Whether the selected backend is supported."""
    provider = selected_search_provider() if value is None else value.strip().lower()
    return provider in _PROVIDER_NAMES


def contextdev_key(environ: Mapping[str, str]) -> str:
    """Resolve a credential safe to send as a bearer token, never a placeholder."""
    key = (environ.get("CONTEXT_DEV_API_KEY") or "").strip()
    if "$" in key or not key.isascii() or not key.isprintable() or " " in key:
        return ""
    return key
