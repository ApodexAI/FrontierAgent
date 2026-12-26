"""Offline coverage for the keyed Context.dev web-search backend."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest

from plugins.tools import _contextdev_search as contextdev
from plugins.tools._parallel_search import selected_search_provider, valid_search_provider
from plugins.tools.web_search import web_search
from plugins.tools.web_search_aligned import web_search_aligned

KEY = "fixture-secret"
DATE = "2026-03-03T08:30:00Z"


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == "https://api.context.dev/v1/search"
        assert request.method == "POST"
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert KEY not in request.content.decode()
        query = json.loads(request.content)["query"]
        if query.isdigit():
            return httpx.Response(
                int(query), text=KEY, headers={"Location": "https://other.example/"},
            )
        if query == "timeout":
            raise httpx.ReadTimeout(KEY)
        if query == "malformed":
            return httpx.Response(200, json={"results": KEY})
        if query == "empty":
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"results": [
            None,
            {"title": "Missing URL"},
            {"url": "javascript:alert(1)"},
            {"url": "https://[broken"},
            {"url": "https://unifuncs.youtube.com/video", "title": "Blocked"},
            {"url": "https://example.org/shared", "title": "Shared", "published_at": DATE},
            {"url": f"https://example.org/{query}", "title": f"Result {query}",
             "description": "First\nsecond", "published_at": None},
        ]})

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(contextdev.httpx, "AsyncClient", client)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "ContextDev")
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    return requests


def test_discovery_is_local_and_serper_remains_default(wire, monkeypatch) -> None:
    assert valid_search_provider() and selected_search_provider() == "contextdev"
    monkeypatch.delenv("WEB_SEARCH_PROVIDER")
    assert selected_search_provider() == "serper"
    assert not wire


@pytest.mark.parametrize("tool", [web_search, web_search_aligned])
@pytest.mark.parametrize("key", [None, " ", "${CONTEXT_DEV_API_KEY}", "bad\nvalue"])
async def test_key_required_before_network(wire, monkeypatch, tool, key) -> None:
    if key is None:
        monkeypatch.delenv("CONTEXT_DEV_API_KEY")
    else:
        monkeypatch.setenv("CONTEXT_DEV_API_KEY", key)
    assert "CONTEXT_DEV_API_KEY" in await tool.ainvoke({"q": "topic"})
    assert not wire


@pytest.mark.parametrize("tool", [web_search, web_search_aligned])
async def test_deduplicated_queries_filters_and_publication_dates(wire, tool) -> None:
    limit = "num" if tool is web_search_aligned else "num_results"
    output = await tool.ainvoke({"q": ["one", " two ", "one"], limit: 1, "hl": "fr"})
    assert len(wire) == 2
    for request, query in zip(wire, ["one", "two"], strict=True):
        assert json.loads(request.content) == {
            "query": query, "limit": 10, "index": {"id": "web", "languages": ["fr"]},
        }
    assert output.count("Shared") == 1
    assert DATE in output and "Result two" in output and "First second" in output
    assert "Result one" not in output and "Blocked" not in output
    assert "Missing URL" not in output and "javascript:" not in output
    assert output.count("URL: https://") == 2
    assert f"Date: {DATE}" in output


@pytest.mark.parametrize(
    ("unit", "hours"), [("h", 1), ("d", 24), ("w", 168), ("m", 720), ("y", 8760)],
)
async def test_rolling_publication_window(wire, unit, hours) -> None:
    await web_search.ainvoke({"q": "topic", "num_results": 150, "tbs": f"qdr:{unit}"})
    payload = json.loads(wire[0].content)
    assert payload["limit"] == 100
    assert payload["index"]["languages"] == ["en"]
    dates = payload["index"]["date"]
    start, end = datetime.fromisoformat(dates["from"]), datetime.fromisoformat(dates["to"])
    assert start.utcoffset() == timedelta(0) and end - start == timedelta(hours=hours)


@pytest.mark.parametrize("args", [
    {"gl": "gb"}, {"hl": "xx"}, {"tbs": "qdr:x"}, {"page": 2},
    {"location": "London"}, {"autocorrect": False}, {"q": ["ok", "x" * 501]},
])
async def test_unsupported_options_do_not_dispatch(wire, args) -> None:
    output = await web_search_aligned.ainvoke({"q": "topic", **args})
    assert "[ERROR]" in output
    assert not wire


@pytest.mark.parametrize("tool", [web_search, web_search_aligned])
@pytest.mark.parametrize("query", ["302", "401", "429", "500", "timeout", "malformed", "empty"])
async def test_no_retry_fallback_redirect_or_secret_echo(wire, tool, query, caplog) -> None:
    output = await tool.ainvoke({"q": query})
    assert len(wire) == 1
    assert KEY not in output + caplog.text
    if query == "empty":
        assert "No " in output
    elif query.isdigit():
        assert f"HTTP {query}" in output
    else:
        assert "Context.dev search failed" in output
