"""repere.netproxy: the sandbox's web proxy cannot be talked into reaching a blocked host."""
from __future__ import annotations

import asyncio
import ssl

import pytest

from repere import netproxy
from repere.netproxy import FilteringProxy, _plain_request, ip_literal


def _hello(name: str | None) -> bytes:
    """A real TLS ClientHello, as Python's ssl module writes it."""
    ctx = ssl.create_default_context()
    if name is None:
        ctx.check_hostname = False
    out = ssl.MemoryBIO()
    obj = ctx.wrap_bio(ssl.MemoryBIO(), out, server_hostname=name)
    with pytest.raises(ssl.SSLWantReadError):
        obj.do_handshake()
    return out.read()


def _through_proxy(tmp_path, monkeypatch, request: bytes, then: bytes = b"", **options):
    """Send request (and, once a tunnel is open, then). Returns (reply, what the server got, log)."""
    got: list[bytes] = []

    async def go():
        async def upstream(r, w):
            got.append(await r.read(65536))
            w.write(b"HTTP/1.1 200 OK\r\n\r\nupstream")
            await w.drain()
            w.close()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def addr(host, _port):
            return "127.0.0.1"

        monkeypatch.setattr(netproxy, "_public_addr", addr)
        proxy = FilteringProxy(str(tmp_path / "p.sock"), ("answers.org",), **options)
        await proxy.start()
        r, w = await asyncio.open_unix_connection(proxy.socket_path)
        w.write(request.replace(b"PORT", str(port).encode()))
        reply = b""
        if then:
            reply = await r.readuntil(b"\r\n\r\n")
            w.write(then[:7])  # in two pieces, as a network may deliver it
            await w.drain()
            await asyncio.sleep(0.05)
            w.write(then[7:])
        reply += await asyncio.wait_for(r.read(), 10)
        w.close()
        await asyncio.sleep(0.05)
        await proxy.stop()
        server.close()
        return reply, b"".join(got), proxy.log

    return asyncio.run(go())


@pytest.mark.parametrize("host", ["104.18.0.1", "[2606:4700::1]", "2606:4700::1", "1746010113", "0x68.0x12.0.1", "104.1", "104.18.0.1."])
def test_numeric_addresses_are_recognized(host):
    assert ip_literal(host)


@pytest.mark.parametrize("host", ["pypi.org", "3.python.org", "a1.net", "xn--bcher-kva.example"])
def test_names_are_not_numeric_addresses(host):
    assert not ip_literal(host)


def test_numeric_address_is_refused(tmp_path, monkeypatch):
    reply, got, log = _through_proxy(tmp_path, monkeypatch, b"CONNECT 104.18.0.1:PORT HTTP/1.1\r\n\r\n")
    assert reply.startswith(b"HTTP/1.1 403") and not got
    assert log[0]["allowed"] is False and log[0]["reason"] == "numeric address"


def test_tunnel_to_its_own_host_works(tmp_path, monkeypatch):
    hello = _hello("docs.example.org")
    reply, got, log = _through_proxy(tmp_path, monkeypatch, b"CONNECT docs.example.org:PORT HTTP/1.1\r\n\r\n", hello)
    assert got == hello and reply.endswith(b"upstream") and log[0]["allowed"] is True


@pytest.mark.parametrize("then,host,reason", [
    (_hello("data.answers.org"), "data.answers.org", "blocked host"),
    (_hello("other.example.org"), "docs.example.org", "tunnel is not TLS to the named host"),
    (_hello(None), "docs.example.org", "tunnel is not TLS to the named host"),
    (b"GET / HTTP/1.1\r\nHost: data.answers.org\r\n\r\n", "docs.example.org", "tunnel is not TLS to the named host"),
])
def test_tunnel_for_another_host_is_refused(tmp_path, monkeypatch, then, host, reason):
    _, got, log = _through_proxy(tmp_path, monkeypatch, b"CONNECT docs.example.org:PORT HTTP/1.1\r\n\r\n", then)
    assert not got
    assert (log[0]["host"], log[0]["allowed"], log[0]["reason"]) == (host, False, reason)


def test_plain_request_carries_the_checked_host(tmp_path, monkeypatch):
    _, got, _ = _through_proxy(tmp_path, monkeypatch,
                               b"GET http://docs.example.org:PORT/a?b=1 HTTP/1.1\r\nHost: data.answers.org\r\n"
                               b"Connection: keep-alive\r\nAccept: */*\r\n\r\n")
    assert got.startswith(b"GET /a?b=1 HTTP/1.1\r\nHost: docs.example.org:")
    assert b"answers.org" not in got and b"Connection: close" in got and b"Accept: */*" in got


def test_plain_request_without_headers():
    assert _plain_request(b"GET http://a.org/ HTTP/1.1\r\n\r\n", "GET", "/", "HTTP/1.1", "a.org") == (
        b"GET / HTTP/1.1\r\nHost: a.org\r\nConnection: close\r\n\r\n")


@pytest.mark.parametrize("options,reason", [({"allowed": ("pypi.org",)}, "host not on the allow list"),
                                            ({"max_per_host": 0}, "too many connections to this host")])
def test_hosts_are_spared(tmp_path, monkeypatch, options, reason):
    reply, got, log = _through_proxy(tmp_path, monkeypatch, b"CONNECT data.university.edu:PORT HTTP/1.1\r\n\r\n", **options)
    assert reply.startswith(b"HTTP/1.1 403") and not got and log[0]["reason"] == reason


def test_allowed_host_and_its_subdomains_work(tmp_path, monkeypatch):
    hello = _hello("files.example.org")
    _, got, _ = _through_proxy(tmp_path, monkeypatch, b"CONNECT files.example.org:PORT HTTP/1.1\r\n\r\n", hello,
                               allowed=("example.org",), max_per_host=1)
    assert got == hello
