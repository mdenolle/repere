"""Seismology tools for the AgentSeismo "tools" condition, served over MCP (stdio).

Runs in the ``seismo`` pixi environment (SeisBench, PyOcto, CPU torch), as a standalone
script, so the harness environment needs none of them:

    .pixi/envs/seismo/bin/python src/repere_suites/agentseismo/seismo_mcp.py

The tools are the ones the AgentSeismo agent relies on, at the level of one question:

* ``run_phase_picker``: a SeisBench picker (PhaseNet or EQTransformer) with weights the agent
  chooses, run on the raw three-component record behind one phase-picking question (read
  from the local SeisBench PNW dataset). It returns the picker's picks in samples of the
  question's window, and nothing else: never the reference picks or other metadata.
* ``check_pyocto_parameters``: builds PyOcto's associator from the agent's settings and
  reports whether PyOcto accepts them (AgentSeismo's planner validates its choice the same way).
* ``search_literature`` and ``read_paper``: literature search (OpenAlex, keyless) and the
  text of a paper by DOI, standing in for AgentSeismo's web and corpus search.

Environment: ``AGENTSEISMO_TRACE_INDEX`` (the record index built by the harness, which holds
no reference picks) and ``PNW_DATASET_DIR`` (a SeisBench PNW folder with ``waveforms.hdf5``).
"""
from __future__ import annotations

import html
import io
import ipaddress
import json
import logging
import os
import re
import socket
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Weights AgentSeismo's guidance lists as runnable (three components, 100 Hz); obs and diting are not.
PICKERS: dict[str, tuple[str, ...]] = {
    "PhaseNet": ("instance", "stead", "ethz", "scedc", "original", "iquique", "geofon", "neic", "lendb", "jma",
                 "jma_wc", "phasenet_sn", "volpick", "pisdl", "aq2009"),
    "EQTransformer": ("instance", "stead", "ethz", "scedc", "original", "original_nonconservative", "iquique",
                      "geofon", "neic", "lendb", "volpick"),
}
BLOCKED_HOSTS = ("huggingface.co", "hf.co", "github.com", "githubusercontent.com", "kaggle.com")
# The AgentSeismo paper itself (it points to the datasets whose answers are being tested).
BLOCKED_DOIS = ("10.31223/x5h248",)
BLOCKED_TITLE = re.compile(r"agentseismo|accelerating data-driven seismic discovery", re.I)
UA = {"User-Agent": "repere-eval/0.1 (research evaluation; literature lookup)"}

server = MCPServer(name="seismo", instructions="Seismology tools: SeisBench phase pickers, PyOcto checks, literature.")
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# phase picking
# ---------------------------------------------------------------------------
@cache
def _traces() -> dict[str, dict[str, Any]]:
    """Question id (``vp000001_w2000``) -> where its record sits in the PNW file and its window
    (built by the harness: repere_suites.agentseismo.data.pnw_index)."""
    return json.loads(Path(os.environ["AGENTSEISMO_TRACE_INDEX"]).read_text())


def _stream(t: dict[str, Any]):
    import h5py
    import obspy

    bucket, idx = t["trace_name"].split("$")
    i = int(idx.split(",")[0])
    with h5py.File(Path(os.environ["PNW_DATASET_DIR"]) / "waveforms.hdf5", "r") as f:
        order = f["data_format"]["component_order"][()].decode()
        data = f["data"][bucket][i]
    st = obspy.Stream()
    for comp, x in zip(order, data, strict=True):
        st.append(obspy.Trace(data=x.astype("float32"), header={
            "network": t["net"], "station": t["sta"], "location": t["loc"], "channel": t["cha"] + comp,
            "sampling_rate": t["fs"], "starttime": obspy.UTCDateTime(t["trace_start"])}))
    return st


def _no_remote(util: Any) -> None:
    """Weights come from the local cache only: an evaluation must not query SeisBench's servers (DESY, GFZ)."""
    def refuse(*_: Any, **__: Any) -> Any:
        raise RuntimeError("weights are not in the local SeisBench cache, and the remote repository is not contacted")

    util.ls_webdav = util.download_http = refuse


@cache
def _model(name: str, weights: str):
    import seisbench
    import seisbench.models as sbm
    import torch

    torch.set_num_threads(4)
    _no_remote(seisbench.util)
    m = getattr(sbm, name).from_pretrained(weights)
    m.eval()
    return m


@server.tool()
def run_phase_picker(question_id: str, weights: str, model: str = "PhaseNet", p_threshold: float = 0.3,
                     s_threshold: float = 0.3) -> dict[str, Any]:
    """Run a SeisBench deep-learning phase picker on the raw three-component record of one question.

    question_id: the id given in the question (e.g. vp000001_w2000).
    weights: SeisBench pretrained weights, e.g. instance, stead, ethz, scedc, original.
    model: PhaseNet (default) or EQTransformer.
    p_threshold, s_threshold: minimum pick probability, between 0 and 1 (default 0.3).
    Returns the picks inside the question's window, in samples from the window start, with their
    probabilities. The picker sees the full record (150 s), so its context is not cut at the window edges.
    """
    import obspy

    if model not in PICKERS:
        return {"error": f"model must be one of {sorted(PICKERS)}"}
    if weights not in PICKERS[model]:
        return {"error": f"{model} weights must be one of {list(PICKERS[model])}"}
    if not (0 < p_threshold < 1 and 0 < s_threshold < 1):
        return {"error": "thresholds must be between 0 and 1"}
    t = _traces().get(question_id)
    if t is None:
        return {"error": f"unknown question_id {question_id!r}"}
    with _lock:  # one picker at a time; the server answers several agents
        out = _model(model, weights).classify(_stream(t), P_threshold=p_threshold, S_threshold=s_threshold)
    w0 = obspy.UTCDateTime(t["window_start"])
    picks = []
    for p in out.picks:
        s = round((p.peak_time - w0) * t["fs"])
        if 0 <= s < t["window_samples"]:
            picks.append({"phase": p.phase, "sample": int(s), "probability": round(float(p.peak_value), 3)})
    picks.sort(key=lambda p: p["sample"])
    return {"model": model, "weights": weights, "p_threshold": p_threshold, "s_threshold": s_threshold,
            "window_samples": t["window_samples"], "sampling_rate_hz": t["fs"], "picks": picks}


# ---------------------------------------------------------------------------
# PyOcto
# ---------------------------------------------------------------------------
@server.tool()
def check_pyocto_parameters(min_latitude: float, max_latitude: float, min_longitude: float, max_longitude: float,
                            velocity_model: dict[str, Any], n_picks: int | None = None,
                            n_p_picks: int | None = None, n_s_picks: int | None = None,
                            n_p_and_s_picks: int | None = None, zmax_km: float = 50.0,
                            time_before: float = 300.0) -> dict[str, Any]:
    """Check association settings with PyOcto: build its OctoAssociator for the study area.

    velocity_model: {"type": "VelocityModel0D", "p_velocity": km/s, "s_velocity": km/s, "tolerance": s}
    or {"type": "VelocityModel1D", "layers": [{"depth": km, "vp": km/s, "vs": km/s}, ...], "tolerance": s,
    "reference": "Author et al. (year)"}. Null pick thresholds keep PyOcto's defaults
    (n_picks 10, n_p_picks 3, n_s_picks 3, n_p_and_s_picks 3).
    Returns whether PyOcto accepts the settings, the values it would use, or the error.
    """
    import pandas as pd
    import pyocto

    try:
        tol = float(velocity_model.get("tolerance") or 2.0)
        kind = velocity_model.get("type")
        if kind == "VelocityModel0D":
            vm = pyocto.VelocityModel0D(p_velocity=float(velocity_model["p_velocity"]),
                                        s_velocity=float(velocity_model["s_velocity"]), tolerance=tol)
        elif kind == "VelocityModel1D":
            layers = velocity_model.get("layers")
            if not layers:
                return {"accepted": None, "note": "a 1D model is identified by its reference; give its layers "
                        "(depth, vp, vs) to have PyOcto build the travel-time table"}
            df = pd.DataFrame(layers)[["depth", "vp", "vs"]].astype(float)
            if not df["depth"].is_monotonic_increasing or (df["vp"] <= df["vs"]).any():
                return {"accepted": False, "error": "layers must deepen downward with vp > vs"}
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "model"
                pyocto.VelocityModel1D.create_model(df, delta=1.0, xdist=400.0, zdist=max(zmax_km, 10.0), path=path)
                vm = pyocto.VelocityModel1D(path, tolerance=tol)
        else:
            return {"accepted": False, "error": "velocity_model type must be VelocityModel0D or VelocityModel1D"}
        kw = {k: int(v) for k, v in {"n_picks": n_picks, "n_p_picks": n_p_picks, "n_s_picks": n_s_picks,
                                     "n_p_and_s_picks": n_p_and_s_picks}.items() if v is not None}
        assoc = pyocto.OctoAssociator.from_area(lat=(min_latitude, max_latitude), lon=(min_longitude, max_longitude),
                                                zlim=(0.0, float(zmax_km)), velocity_model=vm,
                                                time_before=float(time_before), **kw)
        return {"accepted": True, "velocity_model": kind, "tolerance_s": tol,
                "n_picks": assoc.n_picks, "n_p_picks": assoc.n_p_picks, "n_s_picks": assoc.n_s_picks,
                "n_p_and_s_picks": assoc.n_p_and_s_picks,
                "xlim_km": [round(v, 1) for v in assoc.xlim], "ylim_km": [round(v, 1) for v in assoc.ylim]}
    except Exception as e:  # noqa: BLE001 - the agent reads the error and fixes its settings
        return {"accepted": False, "error": f"{type(e).__name__}: {e}"[:400]}


# ---------------------------------------------------------------------------
# literature
# ---------------------------------------------------------------------------
# Papers sit on servers of universities, societies and publishers. Each page is fetched once and kept;
# requests to one host are spaced out and capped per day, over all runs on this machine.
HUBS = ("api.openalex.org", "doi.org")   # services built for automated lookups
HUB_LIMITS = (1.0, 2000)                 # seconds between requests to a host, requests per day
HOST_LIMITS = (5.0, 100)
MAX_WAIT = 60.0
ERROR_DAYS = 7                           # a page that could not be read is not tried again for this long


class NotFetched(Exception):
    """The request was not made, to spare the host."""


@cache
def _db_path() -> str:
    return os.environ.get("AGENTSEISMO_LITERATURE_CACHE") or str(Path(tempfile.mkdtemp()) / "literature.sqlite")


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(_db_path(), timeout=30, isolation_level=None)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS page (key TEXT PRIMARY KEY, value TEXT, t REAL, ok INTEGER)")
        con.execute("CREATE TABLE IF NOT EXISTS request (host TEXT, t REAL)")
        con.execute("CREATE TABLE IF NOT EXISTS pause (host TEXT PRIMARY KEY, until REAL)")
        yield con
    finally:
        con.close()


def _cached(key: str) -> dict[str, Any] | None:
    with _db() as con:
        row = con.execute("SELECT value, t, ok FROM page WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row and (row[2] or time.time() - row[1] < ERROR_DAYS * 86400) else None


def _keep(key: str, value: dict[str, Any], ok: bool = True) -> dict[str, Any]:
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO page VALUES (?, ?, ?, ?)", (key, json.dumps(value), time.time(), int(ok)))
    return value


def _take_turn(host: str) -> None:
    """Wait for this host's next free slot; NotFetched when its day is used up, it asked us to stop, or
    the queue is too long. The slots are shared by every process on this machine."""
    gap, per_day = HUB_LIMITS if host in HUBS else HOST_LIMITS
    now = time.time()
    with _db() as con:
        con.execute("BEGIN IMMEDIATE")
        n, last = con.execute("SELECT count(*), max(t) FROM request WHERE host = ? AND t > ?",
                              (host, now - 86400)).fetchone()
        paused = con.execute("SELECT until FROM pause WHERE host = ?", (host,)).fetchone()
        slot = max(now, (last or 0) + gap)
        refused = n >= per_day or (paused and paused[0] > now) or slot - now > MAX_WAIT
        if not refused:
            con.execute("INSERT INTO request VALUES (?, ?)", (host, slot))
        con.execute("COMMIT")
    if refused:
        raise NotFetched(host)
    time.sleep(slot - now)


def _heed(host: str, resp: Any) -> None:
    """A host that answers 429 or 503 gets no request for as long as it asks, at least an hour."""
    if resp.status_code in (429, 503):
        after = resp.headers.get("retry-after", "")
        with _db() as con:
            con.execute("INSERT OR REPLACE INTO pause VALUES (?, ?)",
                        (host, time.time() + max(3600, int(after) if after.isdigit() else 0)))
        raise NotFetched(host)


LATER = "not fetched, to spare its server; work with what you have or try another source"


def _abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


@server.tool()
def search_literature(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the scientific literature (OpenAlex). Returns title, year, authors, venue, DOI and abstract."""
    import httpx

    n = max(1, min(int(max_results), 8))
    key = f"search:{n}:{' '.join(query.lower().split())}"
    if (hit := _cached(key)) is not None:
        return {"query": query, "results": hit["results"]}
    try:
        _take_turn("api.openalex.org")
        r = httpx.get("https://api.openalex.org/works", headers=UA, timeout=30, params={
            "search": query, "per_page": n,
            "select": "doi,title,publication_year,authorships,primary_location,abstract_inverted_index"})
        _heed("api.openalex.org", r)
        r.raise_for_status()
    except NotFetched:
        return {"error": f"search {LATER}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"search failed: {type(e).__name__}"}
    works = []
    for w in r.json().get("results", []):
        doi = (w.get("doi") or "").lower().removeprefix("https://doi.org/")
        if doi in BLOCKED_DOIS or BLOCKED_TITLE.search(w.get("title") or ""):
            continue
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        works.append({"title": w.get("title"), "year": w.get("publication_year"),
                      "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:4]],
                      "venue": src, "doi": (w.get("doi") or "").removeprefix("https://doi.org/") or None,
                      "abstract": _abstract(w.get("abstract_inverted_index"))[:700]})
    _keep(key, {"results": works})
    return {"query": query, "results": works}


def _may_fetch(url: Any) -> bool:
    """Whether read_paper may request this URL: http(s), a named host that is not blocked, and only
    public addresses behind it (this server runs outside the sandbox, next to the machine's own services)."""
    host = (url.host or "").lower().rstrip(".")
    if url.scheme not in ("http", "https") or not host:
        return False
    if any(host == b or host.endswith("." + b) for b in BLOCKED_HOSTS):
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, url.port or (443 if url.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return False
    ips = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos]
    return bool(ips) and all(ip.is_global and not ip.is_multicast for ip in ips)


def _fetch(client: Any, url: str, max_redirects: int = 10) -> Any:
    """GET that checks every address, redirects included, before requesting it. None when one is refused."""
    import httpx

    target = httpx.URL(url)
    for _ in range(max_redirects + 1):
        if not _may_fetch(target):
            return None
        _take_turn(target.host)
        resp = client.get(target, follow_redirects=False)
        _heed(target.host, resp)
        if resp.next_request is None:
            return resp
        target = resp.next_request.url
    return None


def _text_from(resp: Any) -> str:
    ctype = resp.headers.get("content-type", "")
    if "pdf" in ctype or resp.content[:4] == b"%PDF":
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(resp.content)).pages[:40])
    t = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", resp.text)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t))


@server.tool()
def read_paper(doi: str, find: str | None = None) -> dict[str, Any]:
    """Read a paper by DOI: the open-access full text when there is one, else the publisher page.

    find: optional words to look for (e.g. "velocity model, minimum picks"); returns the passages
    around them instead of the opening of the text.
    """
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(), flags=re.I)
    if doi.lower() in BLOCKED_DOIS:
        return {"doi": doi, "error": "not available in this evaluation"}
    paper = _paper(doi)
    if "text" not in paper:
        return {"doi": doi, "error": paper["error"]}
    text, source = paper["text"], paper["source"]
    if find:
        # comma-separated phrases; a single phrase without commas is also tried word by word
        terms = [w.strip() for w in re.split(r"[,;]", find) if w.strip()]
        if len(terms) == 1:
            terms += [w for w in terms[0].split() if len(w) > 3]
        spans: list[tuple[int, int]] = []
        for term in terms:
            for m in list(re.finditer(re.escape(term), text, re.I))[:3]:
                a, b = max(0, m.start() - 400), m.end() + 400
                if not any(a < y and b > x for x, y in spans):  # skip overlapping passages
                    spans.append((a, b))
        spans.sort()
        return {"doi": doi, "source": source, "passages": [text[a:b] for a, b in spans[:6]] or ["(no match)"]}
    return {"doi": doi, "source": source, "text": text[:4000], "length": len(text),
            "note": "first 4000 characters; pass find=... to get the passages about a topic"}


def _paper(doi: str) -> dict[str, Any]:
    """The text of a paper and where it came from, or an error; from the cache when it was asked before."""
    import httpx

    key = f"paper:{doi.lower()}"
    if (hit := _cached(key)) is not None:
        return hit
    spared = False
    urls = []
    try:
        _take_turn("api.openalex.org")
        r = httpx.get(f"https://api.openalex.org/works/doi:{doi}", headers=UA, timeout=30)
        _heed("api.openalex.org", r)
        meta = r.json()
        oa = meta.get("best_oa_location") or {}
        urls += [u for u in (oa.get("pdf_url"), oa.get("landing_page_url")) if u]
    except NotFetched:
        spared = True
    except Exception:  # noqa: BLE001
        pass
    urls.append(f"https://doi.org/{doi}")
    for u in urls:
        try:
            with httpx.Client(headers=UA, timeout=45) as client:  # one client per paper: cookies survive redirects
                resp = _fetch(client, u)
        except NotFetched:
            spared = True
            continue
        except Exception:  # noqa: BLE001
            continue
        if resp is None or resp.status_code != 200:
            continue
        try:
            text = _text_from(resp)
        except Exception:  # noqa: BLE001
            continue
        if len(text) >= 500:
            return _keep(key, {"source": str(resp.url), "text": text})
    if spared:  # not the paper's fault: ask again another time
        return {"error": LATER}
    return _keep(key, {"error": "no readable text (closed access or blocked)"}, ok=False)


def export_records(out_dir: str) -> int:
    """Write each question's raw record for the open and scratch conditions: ``{id}.mseed`` (three
    components, 150 s) and ``{id}.npz`` (data in ENZ order, sampling rate, record start, and the
    sample where the question's window starts). Like run_phase_picker, no picks are written."""
    import numpy as np
    import obspy

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for qid, t in _traces().items():
        st = _stream(t)
        st.write(str(out / f"{qid}.mseed"), format="MSEED")
        st.sort(keys=["channel"])  # E, N, Z
        start = obspy.UTCDateTime(t["trace_start"])
        offset = round((obspy.UTCDateTime(t["window_start"]) - start) * t["fs"])
        np.savez(out / f"{qid}.npz", data=np.stack([tr.data for tr in st]), components="ENZ",
                 sampling_rate_hz=t["fs"], record_start=str(start), window_start_sample=offset,
                 window_samples=t["window_samples"])
        n += 1
    return n


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--export-records":
        print(export_records(sys.argv[2]), "records")
    else:
        server.run()
