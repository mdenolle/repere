"""read_paper checks each address before requesting it (needs the MCP server library)."""
from __future__ import annotations

import pytest

pytest.importorskip("mcp.server.mcpserver")
httpx = pytest.importorskip("httpx")

from repere_suites.agentseismo import seismo_mcp  # noqa: E402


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
