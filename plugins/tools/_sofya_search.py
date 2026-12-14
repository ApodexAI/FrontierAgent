"""Sofya search transport for the native web-search tools."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import httpx

from frontier_agent.infra.usage_meter import record_api_request

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://sofya.co/v1/search"
_MIN_RESULTS = 10
_MAX_RESULTS = 20
_MAX_RETRIES = 3
_MAX_RETRY_AFTER = 10.0
# The tool's Serper-style time filters that Sofya's ``freshness`` can express.
_FRESHNESS = {"qdr:d": "day", "qdr:w": "week", "qdr:m": "month", "qdr:y": "year"}


def _api_key() -> str:
    """Required key, read at call time because ``.env`` loads after import."""
    return (os.getenv("SOFYA_API_KEY") or "").strip()


def _normalise_result(value: Any) -> dict[str, Any]:
    """Convert a Sofya response into the native Serper-shaped result."""
    rows = value.get("results") if isinstance(value, dict) else None
    organic = [
        {
            "title": str(item.get("title") or ""),
            "link": str(item["url"]),
            # Snippets may span several lines; the tools render them inline.
            "snippet": " ".join(str(item.get("description") or item.get("content") or "").split()),
            "date": str(item.get("published_date") or ""),
        }
        for item in rows or []
        if isinstance(item, dict) and item.get("url")
    ]
    return {"organic": organic} if organic else {}


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Honor a short ``Retry-After``, else back off exponentially."""
    try:
        delay = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return 2 ** attempt
    return min(delay, _MAX_RETRY_AFTER) if delay > 0 else 2 ** attempt


async def _search(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """One Sofya query, retrying rate limits and server errors."""
    for attempt in range(_MAX_RETRIES):
        response = await client.post(_SEARCH_URL, json=payload, headers=headers)
        retryable = response.status_code == 429 or response.status_code >= 500
        if retryable and attempt < _MAX_RETRIES - 1:
            record_api_request("sofya", requests=0, retries=1)
            await asyncio.sleep(_retry_delay(response, attempt))
            continue
        response.raise_for_status()
        record_api_request("sofya")
        return _normalise_result(response.json())
    return {}


async def sofya_search_batch(
    queries: list[str],
    *,
    num_results: int,
    gl: str = "us",
    hl: str = "en",
    tbs: str = "",
) -> list[dict[str, Any]] | str:
    """Search Sofya for each query concurrently.

    Calls are authenticated with ``SOFYA_API_KEY`` and use that account's
    credits; without a key no request is sent. The past-day, week, month, and
    year time filters map to Sofya's ``freshness``. Custom region and language
    and other time filters are rejected when requested because this backend
    does not expose them. Each query asks for at least ten and at most twenty
    results, and all candidates are returned so callers can limit results
    after display filtering and URL deduplication. The selected provider never
    falls back to Serper on a transport or rate-limit error.
    """
    if gl != "us" or hl != "en" or (tbs and tbs not in _FRESHNESS):
        return (
            "Sofya search does not support custom region or language, and "
            "supports only the past day, week, month, or year time filters "
            "(qdr:d, qdr:w, qdr:m, qdr:y). Select Serper to use those search "
            "options."
        )
    api_key = _api_key()
    if not api_key:
        return "Sofya search requires SOFYA_API_KEY. Create a key at https://sofya.co/dashboard."
    if not queries:
        return []

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    options: dict[str, Any] = {
        "max_results": max(_MIN_RESULTS, min(int(num_results), _MAX_RESULTS)),
        "search_depth": "snippets",
    }
    if tbs:
        options["freshness"] = _FRESHNESS[tbs]
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            tasks = [
                asyncio.create_task(_search(client, headers, {"query": query, **options}))
                for query in queries
            ]
            try:
                return list(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        logger.warning("Sofya search request failed with HTTP %d", status)
        record_api_request("sofya", requests=0, errors=1)
        return f"Sofya search returned HTTP {status}."
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        logger.warning("Sofya search request failed")
        record_api_request("sofya", requests=0, errors=1)
        return "Sofya search failed. Check network access and try again."


__all__ = ["sofya_search_batch"]
