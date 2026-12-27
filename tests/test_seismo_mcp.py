"""read_paper checks each address before requesting it (needs the MCP server library)."""
from __future__ import annotations

import pytest

pytest.importorskip("mcp.server.mcpserver")
httpx = pytest.importorskip("httpx")

from repere_suites.agentseismo import seismo_mcp  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch, tmp_path):
    """An empty literature cache, and a clock that only sleep() moves."""
    now = [1_800_000_000.0]
    monkeypatch.setattr(seismo_mcp, "_db_path", lambda: str(tmp_path / "lit.sqlite"))
    monkeypatch.setattr(seismo_mcp.time, "time", lambda: now[0])
    monkeypatch.setattr(seismo_mcp.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


@pytest.fixture
def web(monkeypatch):
    """A web of redirects; returns (fetch, the hosts that were requested)."""
    addresses = {"doi.org": "104.26.8.237", "journal.org": "104.26.8.238", "inside.org": "127.0.0.1"}
    monkeypatch.setattr(seismo_mcp.socket, "getaddrinfo", lambda host, port, type=0: [(2, 1, 6, "", (addresses[host], port))])
    seen: list[str] = []

    def fetch(url, routes):
        def reply(request):
            seen.append(request.url.host)
            to = routes.get(str(request.url))
            return httpx.Response(302, headers={"location": to}) if to else httpx.Response(200, text="paper")

        with httpx.Client(transport=httpx.MockTransport(reply)) as c:
            return seismo_mcp._fetch(c, url)

    return fetch, seen


def test_redirects_to_a_public_host_are_followed(web):
    fetch, seen = web
    assert fetch("https://doi.org/x", {"https://doi.org/x": "https://journal.org/x"}).text == "paper"
    assert seen == ["doi.org", "journal.org"]


@pytest.mark.parametrize("to", ["https://raw.githubusercontent.com/a", "https://huggingface.co/a", "http://inside.org/",
                                "http://127.0.0.1:8010/v1", "http://[::1]/", "file:///etc/passwd"])
def test_a_refused_address_is_never_requested(web, to):
    fetch, seen = web
    try:
        assert fetch("https://doi.org/x", {"https://doi.org/x": to}) is None
    except httpx.UnsupportedProtocol:
        pass
    assert seen == ["doi.org"]


def test_redirect_loops_end(web):
    fetch, seen = web
    assert fetch("https://doi.org/x", {"https://doi.org/x": "https://doi.org/x"}) is None
    assert len(seen) == 11


def test_requests_to_one_host_are_spaced_and_capped(fresh_cache):
    start = fresh_cache[0]
    for _ in range(100):
        seismo_mcp._take_turn("repository.university.edu")
    assert fresh_cache[0] - start == pytest.approx(99 * 5)
    with pytest.raises(seismo_mcp.NotFetched):
        seismo_mcp._take_turn("repository.university.edu")
    seismo_mcp._take_turn("other.edu")
    fresh_cache[0] += 86400
    seismo_mcp._take_turn("repository.university.edu")


def test_a_host_that_asks_for_a_pause_gets_it(fresh_cache):
    with pytest.raises(seismo_mcp.NotFetched):
        seismo_mcp._heed("a.edu", httpx.Response(429, headers={"retry-after": "7200"}))
    fresh_cache[0] += 7000
    with pytest.raises(seismo_mcp.NotFetched):
        seismo_mcp._take_turn("a.edu")
    fresh_cache[0] += 300
    seismo_mcp._take_turn("a.edu")


def test_a_paper_is_fetched_once(monkeypatch):
    calls = []

    def get(url, **_):
        calls.append(url)
        return httpx.Response(200, json={})

    def fetch(client, url):
        calls.append(url)
        return httpx.Response(200, text="velocity model " * 100, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(seismo_mcp, "_fetch", fetch)
    first = seismo_mcp.read_paper("10.1/ABC")
    assert first["length"] > 500 and len(calls) == 2
    assert seismo_mcp.read_paper("https://doi.org/10.1/abc", find="velocity model")["passages"][0] != "(no match)"
    assert len(calls) == 2


def test_a_spared_paper_is_not_remembered_as_unreadable(monkeypatch):
    monkeypatch.setattr(seismo_mcp, "HUB_LIMITS", (1.0, 0))
    assert "spare its server" in seismo_mcp.read_paper("10.1/x")["error"]
    assert seismo_mcp._cached("paper:10.1/x") is None


def test_seisbench_never_reaches_its_repository():
    from types import SimpleNamespace

    util = SimpleNamespace()
    seismo_mcp._no_remote(util)
    for f in (util.ls_webdav, util.download_http):
        with pytest.raises(RuntimeError, match="not contacted"):
            f("https://example.org")
