"""Seismic data centres are asked once, slowly, and only for what an evaluation needs.

An evaluation repeats one task over models and repeats, so a model that downloads a waveform
turns into hundreds of identical downloads from EarthScope (IRIS). This module sits below
ObsPy's FDSN client and

* keeps every answer on disk, shared by all runs on this machine;
* spaces new requests to one host, caps them per day, and leaves a host alone for at least an
  hour after it answers 429 or 503;
* lets through only the hosts in ``HOSTS``, and waveform requests for one named station over at
  most ``MAX_HOURS``.

``patch_obspy()`` does this for the current process. ``install()`` also closes the rest of the
network and is for model-written code that runs on the host (``sta_lta/sandbox.py``). It is a
guard against load, not a security boundary: code that starts another program gets past it.

Standard library only, and loadable by path: the snippet's Python need not have Repère installed.
"""
from __future__ import annotations

import hashlib
import io
import os
import socket
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

HOSTS = ("service.earthscope.org", "service.iris.edu", "earthquake.usgs.gov")
ENV_CACHE = "REPERE_FDSN_CACHE"
GAP_S = 2.0         # between two requests to a host
PER_DAY = 300       # requests to a host in 24 hours
MAX_WAIT_S = 30.0   # longer queues are refused rather than waited for
MAX_HOURS = 24.0
ERROR_DAYS = 7      # an answer such as "no data" is asked again after this long
_ANSWERS = (200, 204, 400, 404, 413)  # definite answers, kept; anything else may be a passing fault

_ours = threading.local()


def cache_path() -> str:
    if os.environ.get(ENV_CACHE):
        return os.environ[ENV_CACHE]
    if os.environ.get("REPERE_EVAL_DATA_DIR"):
        return str(Path(os.environ["REPERE_EVAL_DATA_DIR"]) / "cache" / "fdsn.sqlite")
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return str(Path(root) / "repere" / "fdsn.sqlite")


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    path = Path(cache_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS answer (key TEXT PRIMARY KEY, code INTEGER, text INTEGER, body BLOB, t REAL)")
        con.execute("CREATE TABLE IF NOT EXISTS request (host TEXT, t REAL)")
        con.execute("CREATE TABLE IF NOT EXISTS pause (host TEXT PRIMARY KEY, until REAL)")
        yield con
    finally:
        con.close()


def _key(url: str, data: bytes | None) -> str:
    u = urlsplit(url)
    q = urlencode(sorted(parse_qsl(u.query, keep_blank_values=True)))
    return f"{u.scheme}://{u.netloc}{u.path}?{q}#{hashlib.sha256(data).hexdigest() if data else ''}"


def _cached(key: str) -> tuple[int, Any] | None:
    with _db() as con:
        row = con.execute("SELECT code, text, body, t FROM answer WHERE key = ?", (key,)).fetchone()
    if row is None or (row[0] != 200 and time.time() - row[3] > ERROR_DAYS * 86400):
        return None
    return row[0], (row[2].decode() if row[1] else row[2])


def refusal(url: str, data: bytes | None = None) -> str | None:
    """Why this request may not be made; None when it may."""
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    if host not in HOSTS:
        return f"{host}: not available in this evaluation; use EARTHSCOPE (IRIS)"
    if "/dataselect/" not in u.path or not u.path.rstrip("/").endswith(("query", "queryauth")):
        return None
    if data:
        return "bulk waveform requests are not available in this evaluation; ask for one station and time window"
    q = {k.lower(): v for k, v in parse_qsl(u.query)}
    for long, short in (("network", "net"), ("station", "sta")):
        v = q.get(long) or q.get(short) or "*"
        if any(c in v for c in "*?,"):
            return f"waveform requests must name one {long}, not {v!r}"
    try:
        t0, t1 = (datetime.fromisoformat((q.get(a) or q.get(b) or "").rstrip("Z"))
                  for a, b in (("starttime", "start"), ("endtime", "end")))
    except ValueError:
        return "waveform requests need a start and an end time"
    if (t1 - t0).total_seconds() > MAX_HOURS * 3600:
        return f"waveform requests may cover at most {MAX_HOURS:g} hours"
    return None


def _turn(host: str) -> bool:
    """Wait for the host's next free slot; False when it may not be asked now. Shared by all processes."""
    now = time.time()
    with _db() as con:
        con.execute("BEGIN IMMEDIATE")
        n, last = con.execute("SELECT count(*), max(t) FROM request WHERE host = ? AND t > ?",
                              (host, now - 86400)).fetchone()
        paused = con.execute("SELECT until FROM pause WHERE host = ?", (host,)).fetchone()
        slot = max(now, (last or 0) + GAP_S)
        ok = n < PER_DAY and not (paused and paused[0] > now) and slot - now <= MAX_WAIT_S
        if ok:
            con.execute("INSERT INTO request VALUES (?, ?)", (host, slot))
        con.execute("COMMIT")
    if ok:
        time.sleep(slot - now)
    return ok


def _guarded(original: Any) -> Any:
    def download_url(url: str, opener: Any, *args: Any, return_string: bool = True, data: Any = None, **kw: Any) -> Any:
        def give(code: int, body: Any) -> tuple[int, Any]:
            return code, (io.BytesIO(body) if isinstance(body, bytes) and not return_string else body)

        why = refusal(url, data)
        if why:
            return 403, why
        key, host = _key(url, data), (urlsplit(url).hostname or "").lower()
        if (hit := _cached(key)) is not None:
            return give(*hit)
        if not _turn(host):
            return 429, f"not requested, to spare {host}: its request limit for this evaluation is used up"
        if (hit := _cached(key)) is not None:  # someone else asked while we waited
            return give(*hit)
        _ours.on = True
        try:
            code, body = original(url, opener, *args, return_string=True, data=data, **kw)
        finally:
            _ours.on = False
        if code in (429, 503):
            with _db() as con:
                con.execute("INSERT OR REPLACE INTO pause VALUES (?, ?)", (host, time.time() + 3600))
        if code not in _ANSWERS or not isinstance(body, (bytes, str, type(None))):
            return code, body
        raw = body.encode() if isinstance(body, str) else (body or b"")
        with _db() as con:
            con.execute("INSERT OR REPLACE INTO answer VALUES (?, ?, ?, ?, ?)",
                        (key, code, int(isinstance(body, str)), raw, time.time()))
        return give(code, body if body is not None else b"")

    download_url.guarded = True  # type: ignore[attr-defined]
    return download_url


def patch_obspy() -> None:
    """Send this process's FDSN requests through the guard. ImportError without ObsPy."""
    from obspy.clients.fdsn import client

    if not getattr(client.download_url, "guarded", False):
        client.download_url = _guarded(client.download_url)


def _close_network() -> None:
    """Connections leave this process only while the guard makes a request."""
    def closed(address: Any, family: Any) -> bool:
        if getattr(_ours, "on", False) or family == getattr(socket, "AF_UNIX", None):
            return False
        host = str(address[0]) if isinstance(address, tuple) else ""
        return not (host.startswith("127.") or host in ("::1", "localhost", ""))

    for name in ("connect", "connect_ex"):
        real = getattr(socket.socket, name)

        def guarded(self: Any, address: Any, _real: Any = real) -> Any:
            if closed(address, self.family):
                raise PermissionError("no network in this evaluation, except FDSN requests through ObsPy's Client")
            return _real(self, address)

        setattr(socket.socket, name, guarded)


def install(code: str = "") -> None:
    """For a snippet of model-written code: close the network, and guard ObsPy when the snippet uses it."""
    _close_network()
    if "obspy" in code:
        try:
            patch_obspy()
        except ImportError:  # the snippet will report it
            pass
