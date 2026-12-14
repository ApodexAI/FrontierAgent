"""Opt-in Sofya search transport for the native web-search tools."""

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from plugins.tools import _parallel_search as parallel
from plugins.tools import _sofya_search as sofya

_KEY = "sofya_live_test"


def _row(
    title: str,
    url: str,
    snippet: str = "Useful text.",
    published_date: str | None = None,
) -> dict[str, Any]:
    return {
        "title": title,
        "url": url,
        "content": snippet,
        "description": snippet,
        "fetched": False,
        "published_date": published_date,
    }


def _body(*rows: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": "query",
        "answer": None,
        "results": list(rows),
        "search_depth": "snippets",
        "credits_used": 1,
        "credits_remaining": 123,
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], Any],
) -> list[httpx.Request]:
    """Route the module's HTTP client through ``handler`` and record requests."""
    requests: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    async def recording(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = handler(request)
        if not isinstance(response, httpx.Response):
            response = await response
        return response

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(recording), **kwargs)

    monkeypatch.setattr(sofya.httpx, "AsyncClient", client)
    return requests


def _results(*rows: dict[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(200, json=_body(*rows))


def test_sofya_is_an_opt_in_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    assert parallel.selected_search_provider() == "serper"
    assert parallel.valid_search_provider("sofya")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "Sofya")
    assert parallel.selected_search_provider() == "sofya"
    assert parallel.valid_search_provider()


@pytest.mark.asyncio
async def test_search_sends_the_documented_request_and_maps_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", f" {_KEY} ")
    requests = _install(monkeypatch, _results(
        _row(
            "Example", "https://example.com/page",
            "First line.\n\nSecond   line.", "2026-11-30",
        ),
        {"title": "Content only", "url": "https://example.com/other",
         "content": "From content.", "description": None, "published_date": None},
        {"title": "No URL"},
    ))

    result = await sofya.sofya_search_batch(["FrontierAgent search"], num_results=5)

    assert result == [{
        "organic": [
            {
                "title": "Example",
                "link": "https://example.com/page",
                "snippet": "First line. Second line.",
                "date": "2026-11-30",
            },
            {
                "title": "Content only",
                "link": "https://example.com/other",
                "snippet": "From content.",
                "date": "",
            },
        ],
    }]
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://sofya.co/v1/search"
    assert request.headers["Authorization"] == f"Bearer {_KEY}"
    assert json.loads(request.content) == {
        "query": "FrontierAgent search",
        "max_results": 10,
        "search_depth": "snippets",
    }


@pytest.mark.asyncio
async def test_missing_key_is_reported_without_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SOFYA_API_KEY", raising=False)
    requests = _install(monkeypatch, _results())

    result = await sofya.sofya_search_batch(["query"], num_results=5)

    assert isinstance(result, str)
    assert "SOFYA_API_KEY" in result
    assert requests == []


@pytest.mark.asyncio
async def test_empty_results_are_an_empty_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    _install(monkeypatch, _results())

    assert await sofya.sofya_search_batch(["query"], num_results=5) == [{}]


@pytest.mark.parametrize(("requested", "sent"), [(1, 10), (15, 15), (100, 20)])
@pytest.mark.asyncio
async def test_result_count_stays_within_the_supported_range(
    monkeypatch: pytest.MonkeyPatch, requested: int, sent: int,
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, _results(_row("Example", "https://example.com")))

    await sofya.sofya_search_batch(["query"], num_results=requested)

    assert json.loads(requests[0].content)["max_results"] == sent


@pytest.mark.parametrize(
    ("tbs", "freshness"),
    [("qdr:d", "day"), ("qdr:w", "week"), ("qdr:m", "month"), ("qdr:y", "year")],
)
@pytest.mark.asyncio
async def test_time_filters_map_to_freshness(
    monkeypatch: pytest.MonkeyPatch, tbs: str, freshness: str,
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, _results(_row("Example", "https://example.com")))

    result = await sofya.sofya_search_batch(["query"], num_results=5, tbs=tbs)

    assert isinstance(result, list)
    assert json.loads(requests[0].content) == {
        "query": "query",
        "max_results": 10,
        "search_depth": "snippets",
        "freshness": freshness,
    }


@pytest.mark.parametrize(
    "options",
    [{"gl": "gb"}, {"hl": "de"}, {"tbs": "qdr:h"}, {"tbs": "cdr:1,cd_min:1/1/2026"}],
)
@pytest.mark.asyncio
async def test_rejects_filters_it_cannot_honor(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, str],
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, _results())

    result = await sofya.sofya_search_batch(["query"], num_results=5, **options)

    assert isinstance(result, str)
    assert "does not support custom region or language" in result
    assert "Select Serper" in result
    assert requests == []


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {"detail": "Invalid API key.", "error": "invalid_api_key"}),
        (402, {"detail": "Not enough credits.", "error": "insufficient_credits"}),
        (402, {"detail": "Key cap reached.", "error": "key_cap_reached"}),
        (422, {"detail": [{"loc": ["body", "query"], "msg": "too long"}]}),
    ],
)
@pytest.mark.asyncio
async def test_client_errors_are_reported_without_retrying(
    monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any],
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, lambda _request: httpx.Response(status, json=body))

    result = await sofya.sofya_search_batch(["query"], num_results=5)

    assert result == f"Sofya search returned HTTP {status}."
    assert _KEY not in result
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_transport_and_malformed_responses_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _install(monkeypatch, refused)
    assert await sofya.sofya_search_batch(["query"], num_results=5) == (
        "Sofya search failed. Check network access and try again."
    )

    _install(monkeypatch, lambda _request: httpx.Response(200, text="not json"))
    assert await sofya.sofya_search_batch(["query"], num_results=5) == (
        "Sofya search failed. Check network access and try again."
    )


@pytest.mark.asyncio
async def test_rate_limits_are_retried_then_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def no_wait(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    monkeypatch.setattr(sofya.asyncio, "sleep", no_wait)
    requests = _install(monkeypatch, lambda _request: httpx.Response(429))

    result = await sofya.sofya_search_batch(["query"], num_results=5)

    assert result == "Sofya search returned HTTP 429."
    assert len(requests) == 3
    assert delays == [1, 2]


@pytest.mark.parametrize(
    ("retry_after", "expected"), [("3", 3.0), ("600", 10.0), ("soon", 1), ("0", 1)],
)
@pytest.mark.asyncio
async def test_retry_after_is_honored_up_to_a_cap(
    monkeypatch: pytest.MonkeyPatch, retry_after: str, expected: float,
) -> None:
    delays: list[float] = []

    async def no_wait(delay: float) -> None:
        delays.append(delay)

    statuses = iter([429, 200])

    def handler(_request: httpx.Request) -> httpx.Response:
        if next(statuses) == 429:
            return httpx.Response(429, headers={"Retry-After": retry_after})
        return httpx.Response(200, json=_body(_row("Example", "https://example.com")))

    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    monkeypatch.setattr(sofya.asyncio, "sleep", no_wait)
    requests = _install(monkeypatch, handler)

    result = await sofya.sofya_search_batch(["query"], num_results=5)

    assert isinstance(result, list)
    assert len(requests) == 2
    assert delays == [expected]


@pytest.mark.asyncio
async def test_server_error_is_retried_before_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_wait(_delay: float) -> None:
        return None

    statuses = iter([503, 200])

    def handler(_request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json=_body(_row("Example", "https://example.com")))

    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    monkeypatch.setattr(sofya.asyncio, "sleep", no_wait)
    requests = _install(monkeypatch, handler)

    result = await sofya.sofya_search_batch(["query"], num_results=5)

    assert isinstance(result, list)
    assert result[0]["organic"][0]["link"] == "https://example.com"
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_list_queries_are_dispatched_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    peak_active = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        query = json.loads(request.content)["query"]
        return httpx.Response(200, json=_body(
            _row(f"{query} result", f"https://{query}.example.com"),
        ))

    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, handler)

    result = await sofya.sofya_search_batch(["first", "second"], num_results=3)

    assert isinstance(result, list)
    assert [data["organic"][0]["title"] for data in result] == [
        "first result", "second result",
    ]
    assert len(requests) == 2
    assert peak_active == 2


@pytest.mark.asyncio
async def test_sofya_errors_do_not_fall_back_to_serper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("plugins.tools.web_search")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "sofya")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    async def failed(*_args: Any, **_kwargs: Any) -> str:
        return "Sofya search returned HTTP 429."

    async def no_serper(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("explicit Sofya selection must not call Serper")

    monkeypatch.setattr(module, "sofya_search_batch", failed)
    monkeypatch.setattr(module, "raw_web_search", no_serper)
    output = await module.web_search.ainvoke({"q": "sample topic"})

    assert "Sofya search returned HTTP 429" in output


@pytest.mark.parametrize("implementation", ["original", "aligned"])
@pytest.mark.asyncio
async def test_missing_key_reaches_the_tool_output(
    monkeypatch: pytest.MonkeyPatch, implementation: str,
) -> None:
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "sofya")
    monkeypatch.delenv("SOFYA_API_KEY", raising=False)
    requests = _install(monkeypatch, _results())
    if implementation == "original":
        module = importlib.import_module("plugins.tools.web_search")
        output = await module.web_search.ainvoke({"q": "sample"})
        assert output.startswith("Error: Sofya search requires SOFYA_API_KEY")
    else:
        module = importlib.import_module("plugins.tools.web_search_aligned")
        output = await module.web_search_aligned.ainvoke({"q": "sample"})
        assert output.startswith("[ERROR]: Sofya search requires SOFYA_API_KEY")
    assert requests == []


@pytest.mark.asyncio
async def test_aligned_route_rejects_options_sofya_cannot_honor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("plugins.tools.web_search_aligned")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "sofya")

    output = await module.web_search_aligned.ainvoke({"q": "sample", "page": 2})

    assert output.startswith("[ERROR]: Sofya search does not support location, page")


@pytest.mark.asyncio
async def test_aligned_route_passes_the_time_filter_and_shows_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("plugins.tools.web_search_aligned")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "sofya")
    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    requests = _install(monkeypatch, _results(
        _row("Dated", "https://example.com/dated", "Line one.\nLine two.", "2026-11-30"),
        _row("Undated", "https://example.com/undated"),
    ))

    output = await module.web_search_aligned.ainvoke({"q": "sample", "tbs": "qdr:w"})

    assert json.loads(requests[0].content)["freshness"] == "week"
    assert output == (
        "[1] Title: Dated\n"
        "    Date: 2026-11-30\n"
        "    Snippet: Line one. Line two.\n"
        "    URL: https://example.com/dated\n"
        "[2] Title: Undated\n"
        "    Snippet: Useful text.\n"
        "    URL: https://example.com/undated"
    )


@pytest.mark.parametrize("implementation", ["original", "aligned"])
@pytest.mark.parametrize("scenario", ["filtered", "duplicates", "multiple_queries"])
@pytest.mark.asyncio
async def test_sofya_limits_displayed_results_after_filtering_and_deduplication(
    monkeypatch: pytest.MonkeyPatch, implementation: str, scenario: str,
) -> None:
    first = _row("First useful", "https://example.com/first")
    second = _row("Second useful", "https://example.com/second")
    extra = _row("Over limit", "https://example.com/extra")
    blocked_url = (
        "https://youtube.com/watch/1" if implementation == "original"
        else "https://huggingface.co/datasets/example"
    )
    blocked = _row("Blocked result", blocked_url)
    if scenario == "filtered":
        queries, limit = ["first"], 1
        responses = {"first": [blocked, first, extra]}
        expected = ["First useful"]
    elif scenario == "duplicates":
        queries, limit = ["first"], 2
        responses = {"first": [first, first, second, extra]}
        expected = ["First useful", "Second useful"]
    else:
        queries, limit = ["first", "second"], 1
        responses = {"first": [first, second], "second": [first, blocked, second, extra]}
        expected = ["First useful", "Second useful"]

    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        return httpx.Response(200, json=_body(*responses[query]))

    monkeypatch.setenv("SOFYA_API_KEY", _KEY)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "sofya")
    _install(monkeypatch, handler)
    if implementation == "original":
        module = importlib.import_module("plugins.tools.web_search")
        output = await module.web_search.ainvoke({"q": queries, "num_results": limit})
    else:
        module = importlib.import_module("plugins.tools.web_search_aligned")
        output = await module.web_search_aligned.ainvoke({"q": queries, "num": limit})

    assert output.count("URL: https://") == len(expected)
    for title in expected:
        assert output.count(title) == 1
    assert "Blocked result" not in output
    assert "Over limit" not in output
