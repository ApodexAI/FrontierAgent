"""Explicit, keyed Context.dev web search for the native tools."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx

from frontier_agent.infra.search_provider import contextdev_key
from frontier_agent.infra.usage_meter import record_api_request

_URL = "https://api.context.dev/v1/search"
_LANGUAGES = {
    "am", "ar", "az", "be", "bg", "bn", "ca", "ceb", "cs", "cy", "da", "de", "el", "en", "es",
    "et", "eu", "fa", "fi", "fr", "gu", "ha", "haw", "he", "hi", "hr", "hu", "hy", "id", "is",
    "it", "ja", "ka", "kk", "kn", "ko", "ku", "ky", "lo", "lt", "lv", "mk", "ml", "mn", "mr",
    "ms", "ne", "nl", "no", "or", "pa", "pl", "ps", "pt", "ro", "ru", "sk", "sl", "so", "sq",
    "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "uz", "vi", "yo", "zh",
}
_WINDOWS = {
    "qdr:h": timedelta(hours=1),
    "qdr:d": timedelta(days=1),
    "qdr:w": timedelta(weeks=1),
    "qdr:m": timedelta(days=30),
    "qdr:y": timedelta(days=365),
}


def distinct_queries(queries: list[str]) -> list[str]:
    """Keep display labels aligned with the distinct queries sent for billing."""
    return list(dict.fromkeys(query.strip() for query in queries))


def _text(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _normalise_result(data: Any) -> dict[str, Any]:
    rows = data.get("results") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Invalid Context.dev results")
    organic = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = _text(row.get("url"))
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username:
            continue
        organic.append({
            "title": _text(row.get("title")) or url,
            "link": url,
            "snippet": _text(row.get("description"))[:1000],
            "date": _text(row.get("published_at")),
        })
    return {"organic": organic} if organic else {}


async def _search(
    client: httpx.AsyncClient, query: str, index: dict[str, Any], limit: int,
) -> dict[str, Any] | str:
    try:
        response = await client.post(_URL, json={"query": query, "index": index, "limit": limit})
        response.raise_for_status()
        result = _normalise_result(response.json())
    except httpx.HTTPStatusError as exc:
        record_api_request("contextdev", requests=0, errors=1)
        return f"Context.dev search returned HTTP {exc.response.status_code}."
    except (httpx.HTTPError, ValueError):
        record_api_request("contextdev", requests=0, errors=1)
        return "Context.dev search failed or returned invalid results."
    record_api_request("contextdev")
    return result


async def contextdev_search_batch(
    queries: list[str], *, num_results: int, gl: str = "us", hl: str = "en", tbs: str = "",
) -> list[dict[str, Any]] | str:
    """Search once per distinct query, without retries or a keyless fallback."""
    key = contextdev_key(os.environ)
    if not key:
        return "Set CONTEXT_DEV_API_KEY to use Context.dev search."
    if gl != "us" or hl not in _LANGUAGES or (tbs and tbs not in _WINDOWS):
        return "Unsupported Context.dev search region, language or time filter. Select Serper."
    if any(not q.strip() or len(q.strip()) > 500 for q in queries):
        return "Context.dev search requires queries of 1 to 500 characters."

    index: dict[str, Any] = {"id": "web", "languages": [hl]}
    if tbs:
        now = datetime.now(UTC)
        index["date"] = {"from": (now - _WINDOWS[tbs]).isoformat(), "to": now.isoformat()}

    # One block of ten provides spare candidates for URL filtering and deduplication.
    limit = max(10, min(num_results, 100))
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {key}"},
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=False,
    ) as client:
        results = await asyncio.gather(*(_search(client, q, index, limit) for q in queries))
    data = []
    for result in results:
        if isinstance(result, str):
            return result
        data.append(result)
    return data
