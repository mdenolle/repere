"""A filtering web proxy for sandboxes that may use the internet, but not everywhere.

The sandbox keeps its own empty network: no route out. The only way out is this
proxy, which listens on a Unix socket (never on a network port) that is mounted
into the sandbox. A small relay inside the sandbox (``_sandbox_relay.py``) makes
the socket reachable as ``http://127.0.0.1:3128``, and ``HTTP(S)_PROXY`` point
there, so pip, ``requests``, ``urllib`` and ObsPy's clients work unchanged.
Code that ignores the proxy has nowhere to go.

The proxy refuses
  * hosts on the task's block list (suffix match: ``usgs.gov`` blocks
    ``earthquake.usgs.gov``), returned as ``403`` with a one-line reason;
  * any address that is not public: loopback, private, link-local, so the
    machine's own services (model servers, databases) stay out of reach;
  * numeric addresses, which would sidestep the block list;
  * connections that name one host to the proxy and another to the server: a
    tunnel must open with a TLS hello for the host it was opened to, and a plain
    request is sent on with that host in its ``Host`` header. (Many sites share
    one CDN address, so the server would otherwise answer for a blocked host.)

  * with an allow list, every host that is not on it, and after ``max_per_host``
    connections to one host, any more to that host. An evaluation repeats the same
    task hundreds of times; servers run by universities and data centres are not
    there to absorb that, so agents get only hosts built for automated traffic.

A refused request never leaves this machine.

Without an allow list, the block list is all there is: a site that mirrors or relays a blocked host is not
caught until it is added.

Every request is logged (host, port, allowed or not, bytes), so a transcript
can show what the agent reached for.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import socket
import time
from pathlib import Path
from typing import Any

BLOCK_REASON = "blocked by the evaluation: this host can serve the benchmark's answers"


def host_blocked(host: str, blocked: tuple[str, ...]) -> bool:
    h = host.lower().rstrip(".")
    return any(h == b or h.endswith("." + b) for b in blocked)


def ip_literal(host: str) -> bool:
    """Whether host is a numeric address, in any spelling the resolver takes (``1.2.3.4``, ``::1``, ``0x7f.1``)."""
    h = host.strip("[]").rstrip(".").split("%")[0]
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        pass
    try:
        socket.inet_aton(h)
        return True
    except (OSError, UnicodeError):
        return False


async def _client_hello(reader: asyncio.StreamReader) -> tuple[bytes, str | None]:
    """The first TLS message of a tunnel: (bytes read, server name). None when it is not a TLS
    hello or names no server."""
    raw, msg = b"", b""
    while len(msg) < 4 or len(msg) < 4 + int.from_bytes(msg[1:4], "big"):
        head = await reader.readexactly(5)
        raw += head
        if head[0] != 0x16 or len(raw) > 65536:  # not a handshake record, or absurdly long
            return raw, None
        body = await reader.readexactly(int.from_bytes(head[3:5], "big"))
        raw, msg = raw + body, msg + body
        if msg[:1] not in (b"", b"\x01"):
            return raw, None
    return raw, _server_name(msg[4:4 + int.from_bytes(msg[1:4], "big")])


def _server_name(hello: bytes) -> str | None:
    try:
        i = 34                                                 # version, random
        i += 1 + hello[i]                                      # session id
        i += 2 + int.from_bytes(hello[i:i + 2], "big")         # cipher suites
        i += 1 + hello[i]                                      # compression methods
        i += 2                                                 # length of the extensions
        while i + 4 <= len(hello):
            kind, n = int.from_bytes(hello[i:i + 2], "big"), int.from_bytes(hello[i + 2:i + 4], "big")
            if kind == 0:                                      # server_name: list length, type, length, name
                size = int.from_bytes(hello[i + 7:i + 9], "big")
                return hello[i + 9:i + 9 + size].decode("ascii").lower().rstrip(".") or None
            i += 4 + n
    except (IndexError, UnicodeDecodeError):
        pass
    return None


def _plain_request(head: bytes, method: str, path: str, version: str, netloc: str) -> bytes:
    """The request as the server gets it: for this host only, one request per connection."""
    keep = [ln for ln in head.rstrip(b"\r\n").split(b"\r\n")[1:]
            if ln.split(b":", 1)[0].strip().lower() not in (b"host", b"connection", b"proxy-connection", b"keep-alive")]
    first = [f"{method} {path} {version}".encode("latin-1"), f"Host: {netloc}".encode("latin-1"), b"Connection: close"]
    return b"\r\n".join(first + keep) + b"\r\n\r\n"


async def _public_addr(host: str, port: int) -> str | None:
    """An address for host that is public (not loopback, private or link-local), else None."""
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return None
    for *_, addr in infos:
        ip = ipaddress.ip_address(addr[0])
        if ip.is_global and not ip.is_multicast:
            return addr[0]
    return None


class FilteringProxy:
    def __init__(self, socket_path: str, blocked: tuple[str, ...], allowed: tuple[str, ...] = (),
                 max_per_host: int | None = None):
        self.socket_path = socket_path
        self.blocked = tuple(b.lower() for b in blocked)
        self.allowed = tuple(a.lower() for a in allowed)
        self.max_per_host = max_per_host
        self._count: dict[str, int] = {}
        self.log: list[dict[str, Any]] = []
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket_path)
        self._server = await asyncio.start_unix_server(self._handle, path=self.socket_path)
        os.chmod(self.socket_path, 0o600)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 5)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket_path)

    def _record(self, host: str, port: int, allowed: bool, reason: str = "", sent: int = 0, got: int = 0) -> None:
        self.log.append({"t": round(time.time(), 2), "host": host, "port": port, "allowed": allowed,
                         "reason": reason, "bytes_out": sent, "bytes_in": got})

    async def _refuse(self, writer: asyncio.StreamWriter, code: int, text: str) -> None:
        body = (text + "\n").encode()
        writer.write(f"HTTP/1.1 {code} {'Forbidden' if code == 403 else 'Bad Gateway'}\r\n"
                     f"Content-Type: text/plain\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                     .encode() + body)
        with contextlib.suppress(Exception):
            await writer.drain()
            writer.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        except Exception:  # noqa: BLE001 - a client that sends nothing useful
            writer.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        try:
            method, target, version = line.split(" ", 2)
        except ValueError:
            await self._refuse(writer, 400, "bad request")
            return
        if method.upper() == "CONNECT":
            host, _, port_s = target.rpartition(":")
            rest = b""
        else:  # plain http: absolute URL in the request line
            from urllib.parse import urlsplit
            u = urlsplit(target)
            host, port_s = u.hostname or "", str(u.port or 80)
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            rest = _plain_request(head, method, path, version, u.netloc.rpartition("@")[2])
        host = host.strip("[]")
        try:
            port = int(port_s)
        except ValueError:
            await self._refuse(writer, 400, "bad port")
            return
        if host_blocked(host, self.blocked):
            self._record(host, port, False, "blocked host")
            await self._refuse(writer, 403, f"{host}: {BLOCK_REASON}")
            return
        if ip_literal(host):
            self._record(host, port, False, "numeric address")
            await self._refuse(writer, 403, f"{host}: numeric addresses are not allowed, use the host name")
            return
        if self.allowed and not host_blocked(host, self.allowed):  # the same suffix match
            self._record(host, port, False, "host not on the allow list")
            await self._refuse(writer, 403, f"{host}: not available in this evaluation; allowed: "
                                            + ", ".join(self.allowed))
            return
        key = host.lower().rstrip(".")
        if self.max_per_host is not None and self._count.get(key, 0) >= self.max_per_host:
            self._record(host, port, False, "too many connections to this host")
            await self._refuse(writer, 403, f"{host}: the limit of {self.max_per_host} connections is used up")
            return
        self._count[key] = self._count.get(key, 0) + 1
        addr = await _public_addr(host, port)
        if addr is None:
            self._record(host, port, False, "not a public address")
            await self._refuse(writer, 403, f"{host}: not a public internet address")
            return
        try:
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(addr, port), 20)
        except Exception as e:  # noqa: BLE001
            self._record(host, port, False, f"connect failed: {type(e).__name__}")
            await self._refuse(writer, 502, f"{host}: could not connect")
            return
        if method.upper() == "CONNECT":
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            try:
                rest, name = await asyncio.wait_for(_client_hello(reader), 30)
            except Exception:  # noqa: BLE001 - closed or silent before the hello
                rest, name = b"", None
            if name != host.lower().rstrip("."):
                other = name is not None and host_blocked(name, self.blocked)
                self._record(name if other and name else host, port, False,
                             "blocked host" if other else "tunnel is not TLS to the named host", len(rest))
                for w in (up_w, writer):
                    with contextlib.suppress(Exception):
                        w.close()
                return
        up_w.write(rest)
        counts = [len(rest), 0]

        async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter, i: int) -> None:
            try:
                while data := await r.read(65536):
                    counts[i] += len(data)
                    w.write(data)
                    await w.drain()
            except Exception:  # noqa: BLE001 - either side hung up
                pass
            finally:
                with contextlib.suppress(Exception):
                    w.close()

        await asyncio.gather(pipe(reader, up_w, 0), pipe(up_r, writer, 1))
        self._record(host, port, True, "", counts[0], counts[1])


def socket_dir() -> Path:
    """A private folder for proxy sockets (Unix socket paths must stay short)."""
    d = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/repere-{os.getuid()}") / "repere-proxy"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d
