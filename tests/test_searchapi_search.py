"""Opt-in SearchApi transport for the native web-search tools."""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from plugins.tools import _parallel_search as parallel
from plugins.tools import _searchapi_search as searchapi

_KEY = "test-searchapi-key"


def _row(
    title: str,
    link: str,
    snippet: str = "Useful text.",
    *,
    domain: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {"position": 1, "title": title, "link": link, "snippet": snippet}
    if domain:
        row["domain"] = domain
    return row


def _goto(token: str) -> str:
    return f"https://www.google.com/goto?url={token}"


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

    monkeypatch.setattr(searchapi.httpx, "AsyncClient", client)
    return requests


def _results(*rows: dict[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(200, json={
        "search_metadata": {"status": "Success"},
        "organic_results": list(rows),
    })


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCHAPI_API_KEY", _KEY)


def test_searchapi_is_an_opt_in_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    assert parallel.selected_search_provider() == "serper"
    assert parallel.valid_search_provider("searchapi")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "SearchApi")
    assert parallel.selected_search_provider() == "searchapi"
    assert parallel.valid_search_provider()


@pytest.mark.asyncio
async def test_search_sends_the_key_and_maps_organic_results(
    monkeypatch: pytest.MonkeyPatch, keyed: None,
) -> None:
    requests = _install(monkeypatch, _results(
        _row("Example", "https://example.com/page", "First line.\n  Second."),
        {"position": 2, "title": "No link"},
        {**_row("Dated", "https://example.org/news"), "date": "2 days ago"},
    ))

    result = await searchapi.searchapi_search_batch(["FrontierAgent search"], num_results=5)

    assert result == [{"organic": [
        {"title": "Example", "link": "https://example.com/page", "snippet": "First line. Second."},
        {
            "title": "Dated",
            "link": "https://example.org/news",
            "snippet": "Useful text.",
            "date": "2 days ago",
        },
    ]}]
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == "https://www.searchapi.io/api/v1/search"
    assert dict(request.url.params) == {
        "engine": "google", "gl": "us", "hl": "en", "q": "FrontierAgent search",
    }
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert request.headers["user-agent"] == "FrontierAgent"


@pytest.mark.asyncio
async def test_goto_links_are_kept_and_carry_the_reported_domain(
    monkeypatch: pytest.MonkeyPatch, keyed: None,
) -> None:
    _install(monkeypatch, _results(
        _row("Redirected", _goto("CAESabc"), domain="Docs.Example.com"),
        _row("Direct", "https://example.com/direct", domain="example.com"),
    ))

    result = await searchapi.searchapi_search_batch(["query"], num_results=10)

    assert isinstance(result, list)
    organic = result[0]["organic"]
    assert organic[0]["link"] == _goto("CAESabc")
    assert organic[0]["domain"] == "docs.example.com"
    assert "domain" not in organic[1]


def test_google_redirect_detection() -> None:
    assert searchapi.is_google_redirect(_goto("x"))
    assert searchapi.is_google_redirect("https://google.com/goto?url=x")
    assert not searchapi.is_google_redirect("https://example.com/goto?url=x")
    assert not searchapi.is_google_redirect("https://www.google.com/search?q=x")


@pytest.mark.parametrize(
    ("requested", "pages"),
    [(1, 1), (10, 1), (11, 2), (30, 3), (100, 5)],
)
@pytest.mark.asyncio
async def test_larger_counts_read_more_pages_up_to_five(
    monkeypatch: pytest.MonkeyPatch, keyed: None, requested: int, pages: int,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page", "1")
        rows = [_row(f"p{page} r{i}", f"https://example.com/{page}/{i}") for i in range(10)]
        return httpx.Response(200, json={"organic_results": rows})

    requests = _install(monkeypatch, handler)

    result = await searchapi.searchapi_search_batch(["query"], num_results=requested)

    assert isinstance(result, list)
    assert len(result[0]["organic"]) == pages * 10
    assert [r.url.params.get("page") for r in requests] == [None, *map(str, range(2, pages + 1))]
    assert all("num" not in r.url.params for r in requests)


@pytest.mark.asyncio
async def test_paging_stops_when_google_runs_out(
    monkeypatch: pytest.MonkeyPatch, keyed: None,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "page" in request.url.params:
            return httpx.Response(200, json={"error": "Google didn't return any results."})
        return httpx.Response(200, json={"organic_results": [
            _row("Only", "https://example.com/only"),
        ]})

    requests = _install(monkeypatch, handler)

    result = await searchapi.searchapi_search_batch(["query"], num_results=30)

    assert result == [{"organic": [
        {"title": "Only", "link": "https://example.com/only", "snippet": "Useful text."},
    ]}]
    assert len(requests) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"error": "Google didn't return any results."},
        {"search_metadata": {"status": "Success"}},
    ],
)
@pytest.mark.asyncio
async def test_no_results_is_an_empty_result(
    monkeypatch: pytest.MonkeyPatch, keyed: None, body: dict[str, Any],
) -> None:
    _install(monkeypatch, lambda _request: httpx.Response(200, json=body))

    assert await searchapi.searchapi_search_batch(["query"], num_results=5) == [{}]


@pytest.mark.asyncio
async def test_other_errors_on_a_200_are_failures(
    monkeypatch: pytest.MonkeyPatch, keyed: None,
) -> None:
    _install(monkeypatch, lambda _request: httpx.Response(
        200, json={"error": "Unsupported parameter."},
    ))

    result = await searchapi.searchapi_search_batch(["query"], num_results=5)

    assert result == "SearchApi search returned an error. Check the query and try again."


@pytest.mark.parametrize(
    ("tbs", "time_period"),
    [("qdr:h", "last_hour"), ("qdr:d", "last_day"), ("qdr:w", "last_week"),
     ("qdr:m", "last_month"), ("qdr:y", "last_year")],
)
@pytest.mark.asyncio
async def test_locale_and_time_filters_pass_through(
    monkeypatch: pytest.MonkeyPatch, keyed: None, tbs: str, time_period: str,
) -> None:
    requests = _install(monkeypatch, _results(_row("Example", "https://example.de")))

    await searchapi.searchapi_search_batch(
        ["query"], num_results=5, gl="de", hl="de", tbs=tbs,
    )

    params = dict(requests[0].url.params)
    assert params["gl"] == "de"
    assert params["hl"] == "de"
    assert params["time_period"] == time_period
    assert "tbs" not in params


@pytest.mark.asyncio
async def test_unsupported_time_filters_are_rejected(
    monkeypatch: pytest.MonkeyPatch, keyed: None,
) -> None:
    requests = _install(monkeypatch, _results())

    result = await searchapi.searchapi_search_batch(
        ["query"], num_results=5, tbs="cdr:1,cd_min:1/1/2026",
    )

    assert isinstance(result, str)
    assert "qdr:h" in result
    assert requests == []


@pytest.mark.asyncio
async def test_missing_key_fails_without_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    requests = _install(monkeypatch, _results())

    result = await searchapi.searchapi_search_batch(["query"], num_results=5)

    assert result == "SEARCHAPI_API_KEY is not set."
    assert requests == []


@pytest.mark.asyncio
async def test_invalid_key_is_reported(monkeypatch: pytest.MonkeyPatch, keyed: None) -> None:
    _install(monkeypatch, lambda _request: httpx.Response(
        401, json={"error": "Invalid API key."},
    ))

    result = await searchapi.searchapi_search_batch(["query"], num_results=5)

    assert result == "SearchApi rejected SEARCHAPI_API_KEY (HTTP 401)."


@pytest.mark.asyncio
async def test_rate_limits_are_retried(monkeypatch: pytest.MonkeyPatch, keyed: None) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, json={"error": "Too many requests."})
        return httpx.Response(200, json={"organic_results": [
            _row("Recovered", "https://example.com/ok"),
        ]})

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(searchapi.asyncio, "sleep", no_sleep)
    _install(monkeypatch, handler)

    result = await searchapi.searchapi_search_batch(["query"], num_results=5)

    assert isinstance(result, list)
    assert result[0]["organic"][0]["title"] == "Recovered"
    assert attempts == 3


@pytest.mark.asyncio
async def test_queries_run_concurrently(monkeypatch: pytest.MonkeyPatch, keyed: None) -> None:
    active = 0
    peak_active = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        query = request.url.params["q"]
        return httpx.Response(200, json={
            "organic_results": [_row(f"{query} result", f"https://{query}.example.com")],
        })

    requests = _install(monkeypatch, handler)

    result = await searchapi.searchapi_search_batch(["first", "second"], num_results=3)

    assert isinstance(result, list)
    assert [data["organic"][0]["title"] for data in result] == [
        "first result", "second result",
    ]
    assert len(requests) == 2
    assert peak_active == 2


@pytest.mark.asyncio
async def test_searchapi_errors_do_not_fall_back_to_serper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("plugins.tools.web_search")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "searchapi")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    async def failed(*_args: Any, **_kwargs: Any) -> str:
        return "SearchApi search returned HTTP 429."

    async def no_serper(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("explicit SearchApi selection must not call Serper")

    monkeypatch.setattr(module, "searchapi_search_batch", failed)
    monkeypatch.setattr(module, "raw_web_search", no_serper)
    output = await module.web_search.ainvoke({"q": "sample topic"})

    assert "SearchApi search returned HTTP 429" in output


@pytest.mark.asyncio
async def test_aligned_route_rejects_options_searchapi_does_not_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("plugins.tools.web_search_aligned")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "searchapi")

    output = await module.web_search_aligned.ainvoke({"q": "sample", "page": 2})

    assert output.startswith("[ERROR]: SearchApi search does not support location, page")


@pytest.mark.parametrize("implementation", ["original", "aligned"])
@pytest.mark.parametrize("scenario", ["filtered", "goto_filtered", "duplicates", "multiple_queries"])
@pytest.mark.asyncio
async def test_searchapi_limits_displayed_results_after_filtering_and_deduplication(
    monkeypatch: pytest.MonkeyPatch, keyed: None, implementation: str, scenario: str,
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
    elif scenario == "goto_filtered":
        # A redirect to a blocked host is filtered by SearchApi's ``domain``;
        # a redirect to an allowed host is displayed with its goto link.
        blocked_domain = "www.youtube.com" if implementation == "original" else "unifuncs.com"
        queries, limit = ["first"], 2
        responses = {"first": [
            _row("Blocked result", _goto("blocked"), domain=blocked_domain),
            _row("First useful", _goto("allowed"), domain="example.com"),
            first,
            extra,
        ]}
        expected = ["First useful", "First useful"]
    elif scenario == "duplicates":
        queries, limit = ["first"], 2
        responses = {"first": [first, first, second, extra]}
        expected = ["First useful", "Second useful"]
    else:
        queries, limit = ["first", "second"], 1
        responses = {"first": [first, second], "second": [first, blocked, second, extra]}
        expected = ["First useful", "Second useful"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "organic_results": responses[request.url.params["q"]],
        })

    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "searchapi")
    _install(monkeypatch, handler)
    if implementation == "original":
        module = importlib.import_module("plugins.tools.web_search")
        output = await module.web_search.ainvoke({"q": queries, "num_results": limit})
    else:
        module = importlib.import_module("plugins.tools.web_search_aligned")
        output = await module.web_search_aligned.ainvoke({"q": queries, "num": limit})

    assert output.count("URL: https://") == len(expected)
    for title in set(expected):
        assert output.count(title) == expected.count(title)
    assert "Blocked result" not in output
    assert "Over limit" not in output
    if scenario == "goto_filtered":
        assert _goto("allowed") in output
