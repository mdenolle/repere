"""repere.fdsn_guard: data centres are asked once, slowly, and only for what is needed."""
from __future__ import annotations

import io

import pytest

from repere import fdsn_guard as g
from repere_suites.sta_lta.sandbox import run_snippet

URL = ("https://service.earthscope.org/fdsnws/dataselect/1/query?network=UW&station=JCW&location=--&channel=EHZ"
       "&starttime=2024-01-01T00%3A00%3A00.000000&endtime=2024-01-01T00%3A10%3A00.000000")


@pytest.fixture
def clock(monkeypatch, tmp_path):
    now = [1_800_000_000.0]
    monkeypatch.setenv(g.ENV_CACHE, str(tmp_path / "fdsn.sqlite"))
    monkeypatch.setattr(g.time, "time", lambda: now[0])
    monkeypatch.setattr(g.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


def _server(*replies):
    asked, queue = [], list(replies)

    def download_url(url, opener, return_string=True, data=None, **_):
        asked.append(url)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return g._guarded(download_url), asked


def test_the_same_request_is_made_once(clock):
    get, asked = _server((200, b"mseed"))
    code, body = get(URL, None, return_string=False)
    assert code == 200 and isinstance(body, io.BytesIO) and body.read() == b"mseed"
    base, query = URL.split("?")
    assert get(base + "?" + "&".join(reversed(query.split("&"))), None) == (200, b"mseed")
    assert len(asked) == 1


def test_no_data_is_remembered_for_a_week_and_faults_are_not(clock):
    get, asked = _server((204, None), (500, "broken"), (200, b"x"))
    assert get(URL, None)[0] == get(URL, None)[0] == 204
    clock[0] += 8 * 86400
    assert get(URL, None) == (500, "broken")
    assert get(URL, None) == (200, b"x")
    assert len(asked) == 3


def test_new_requests_are_spaced_and_capped(clock, monkeypatch):
    monkeypatch.setattr(g, "PER_DAY", 3)
    get, asked = _server((200, b"x"))
    start = clock[0]
    codes = [get(URL.replace("JCW", f"S{i}"), None)[0] for i in range(4)]
    assert codes == [200, 200, 200, 429] and len(asked) == 3
    assert clock[0] - start == pytest.approx(2 * g.GAP_S)


def test_a_busy_host_is_left_alone(clock):
    get, asked = _server((503, "busy"), (200, b"x"))
    assert get(URL, None)[0] == 503
    assert get(URL, None)[0] == 429 and len(asked) == 1
    clock[0] += 3601
    assert get(URL, None)[0] == 200


@pytest.mark.parametrize("url", [
    URL.replace("service.earthscope.org", "geofon.gfz.de"),
    URL.replace("station=JCW", "station=*"),
    URL.replace("network=UW", "network=UW,CC"),
    URL.replace("&station=JCW", ""),
    URL.replace("endtime=2024-01-01", "endtime=2024-02-01"),
    URL.split("&starttime")[0],
])
def test_wide_and_foreign_requests_are_refused(clock, url):
    get, asked = _server((200, b"x"))
    assert get(url, None)[0] == 403 and not asked


def test_bulk_waveforms_are_refused_and_metadata_is_not():
    base = "https://service.earthscope.org/fdsnws/"
    assert "bulk" in g.refusal(base + "dataselect/1/query", b"UW JCW -- EHZ 2024-01-01 2024-01-02")
    assert g.refusal(base + "dataselect/1/version") is None
    assert g.refusal(base + "station/1/query?network=UW&station=JCW&level=response") is None


def test_snippets_on_the_host_have_no_other_network(tmp_path, monkeypatch):
    monkeypatch.delenv("REPERE_USE_DOCKER_SANDBOX", raising=False)
    monkeypatch.setenv(g.ENV_CACHE, str(tmp_path / "fdsn.sqlite"))
    r = run_snippet("import socket\n"
                    "try:\n    socket.create_connection(('192.0.2.1', 443), timeout=5)\n"
                    "except PermissionError as e:\n    record(error=str(e))\n"
                    "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
                    "socket.create_connection(s.getsockname()).close()\nrecord(local=True)")
    assert r.ok, r.stderr
    assert "no network" in r.artifacts["error"] and r.artifacts["local"] is True


def test_obspy_in_a_snippet_goes_through_the_guard(tmp_path, monkeypatch):
    pytest.importorskip("obspy")
    monkeypatch.delenv("REPERE_USE_DOCKER_SANDBOX", raising=False)
    monkeypatch.setenv(g.ENV_CACHE, str(tmp_path / "fdsn.sqlite"))
    r = run_snippet("from obspy.clients.fdsn import client\nrecord(guarded=client.download_url.guarded)")
    assert r.ok, r.stderr
    assert r.artifacts["guarded"] is True
