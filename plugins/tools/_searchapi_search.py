"""SearchApi transport for the native web-search tools."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any
from urllib.parse import urlsplit

import httpx

from frontier_agent.infra.usage_meter import record_api_request

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
_APP_TITLE = "FrontierAgent"
# Google serves at most ten organic results per page; larger requests read
# more pages, capped so one query never costs more than five calls.
_PAGE_SIZE = 10
_MAX_PAGES = 5
_MAX_RETRIES = 3
_NO_RESULTS_ERROR = "Google didn't return any results."
_TIME_PERIODS = {
    "qdr:h": "last_hour",
    "qdr:d": "last_day",
    "qdr:w": "last_week",
    "qdr:m": "last_month",
    "qdr:y": "last_year",
}


class _SearchApiError(Exception):
    """A 200 response that carries an error other than "no results"."""


def _api_key() -> str:
    """Required key, read at call time because ``.env`` loads after import."""
    return (os.getenv("SEARCHAPI_API_KEY") or "").strip()


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "User-Agent": _APP_TITLE}


def is_google_redirect(link: str) -> bool:
    """Whether ``link`` is an opaque ``google.com/goto`` redirect."""
    parts = urlsplit(link)
    host = (parts.hostname or "").lower()
    return (host == "google.com" or host.endswith(".google.com")) and parts.path == "/goto"


def _normalise_row(item: dict[str, Any]) -> dict[str, Any]:
    """Map one SearchApi organic result onto the native Serper-shaped row.

    Google returns many links as ``google.com/goto?url=<token>`` redirects
    that open the page in a browser but do not name it. Those rows keep the
    link as returned and carry SearchApi's ``domain`` field, which the
    display filters read instead of the redirect host.
    """
    link = str(item["link"])
    row: dict[str, Any] = {
        "title": str(item.get("title") or ""),
        "link": link,
        "snippet": " ".join(str(item.get("snippet") or "").split()),
    }
    if item.get("date"):
        row["date"] = str(item["date"])
    domain = str(item.get("domain") or "").strip().lower()
    if domain and is_google_redirect(link):
        row["domain"] = domain
    return row


def _organic_rows(value: Any) -> list[dict[str, Any]]:
    """Organic rows of one response page; an empty page means no results."""
    if not isinstance(value, dict):
        raise _SearchApiError("unexpected response")
    error = value.get("error")
    if error and error != _NO_RESULTS_ERROR:
        raise _SearchApiError(str(error))
    rows = value.get("organic_results") or []
    return [
        _normalise_row(item)
        for item in rows
        if isinstance(item, dict) and item.get("link")
    ]


async def _get_page(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    params: dict[str, str | int],
) -> list[dict[str, Any]]:
    """One SearchApi page, retrying rate limits and server errors."""
    for attempt in range(_MAX_RETRIES):
        response = await client.get(_SEARCH_URL, params=params, headers=headers)
        retryable = response.status_code == 429 or response.status_code >= 500
        if retryable and attempt < _MAX_RETRIES - 1:
            record_api_request("searchapi", requests=0, retries=1)
            await asyncio.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        record_api_request("searchapi")
        return _organic_rows(response.json())
    return []


async def _search(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    base_params: dict[str, str],
    query: str,
    num_results: int,
) -> dict[str, Any]:
    """One query, reading pages until enough rows arrive or Google runs out."""
    pages = min(_MAX_PAGES, -(-num_results // _PAGE_SIZE))
    organic: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        params: dict[str, str | int] = {**base_params, "q": query}
        if page > 1:
            params["page"] = page
        rows = await _get_page(client, headers, params)
        organic.extend(rows)
        if not rows or len(organic) >= num_results:
            break
    return {"organic": organic} if organic else {}


async def searchapi_search_batch(
    queries: list[str],
    *,
    num_results: int,
    gl: str = "us",
    hl: str = "en",
    tbs: str = "",
) -> list[dict[str, Any]] | str:
    """Search Google through SearchApi for each query concurrently.

    Requires ``SEARCHAPI_API_KEY``. ``gl`` and ``hl`` are passed through, and
    the ``qdr:`` time filters map to SearchApi's ``time_period``; other
    ``tbs`` values are rejected. Google returns up to ten results per page,
    so larger requests read up to five pages, and all candidates are
    returned so callers can limit results after display filtering and URL
    deduplication. The selected provider never falls back to Serper on a
    transport or rate-limit error.
    """
    tbs = (tbs or "").strip()
    if tbs and tbs not in _TIME_PERIODS:
        return (
            "SearchApi search supports only the qdr:h, qdr:d, qdr:w, qdr:m and "
            "qdr:y time filters. Select Serper to use other tbs values."
        )
    if not queries:
        return []
    api_key = _api_key()
    if not api_key:
        return "SEARCHAPI_API_KEY is not set."

    headers = _headers(api_key)
    base_params = {"engine": "google", "gl": gl, "hl": hl}
    if tbs:
        base_params["time_period"] = _TIME_PERIODS[tbs]
    num_results = max(1, int(num_results))
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            tasks = [
                asyncio.create_task(
                    _search(client, headers, base_params, query, num_results)
                )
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
        logger.warning("SearchApi request failed with HTTP %d", status)
        record_api_request("searchapi", requests=0, errors=1)
        if status == 401:
            return "SearchApi rejected SEARCHAPI_API_KEY (HTTP 401)."
        return f"SearchApi search returned HTTP {status}."
    except _SearchApiError:
        logger.warning("SearchApi returned an error response")
        record_api_request("searchapi", requests=0, errors=1)
        return "SearchApi search returned an error. Check the query and try again."
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        logger.warning("SearchApi request failed")
        record_api_request("searchapi", requests=0, errors=1)
        return "SearchApi search failed. Check network access and try again."


__all__ = ["is_google_redirect", "searchapi_search_batch"]
