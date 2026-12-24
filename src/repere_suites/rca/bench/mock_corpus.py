"""A small, entirely SYNTHETIC knowledge base standing in for RCA Atlas during development.

Nothing here describes a real instrument. The network code ``XX`` is the FDSN
code reserved for temporary/test use, the stations ``SYN01``/``SYN03`` and the
``SYNTH-*`` sensors are invented. It exists so the retrieval conditions
(keyword, vector, graph, expert) can be developed and tested end to end while
the real Atlas Graph-RAG API (``coszo-hub/Atlas``, ``src/graphrag_runtime``)
is not reachable from this machine.

It mirrors the *shape* of Atlas, not its content: documents and figures are
chunks with stable ids (Atlas ``SearchHit.chunk_id``), and the graph has typed
nodes and predicates (Atlas ``edge_facts``; ``USES_SENSOR`` and
``MENTIONS_SENSOR`` are Atlas predicate names).

Deliberate gaps: there is no record of a station ``SYN02``. The abstention case
asks about it, and the correct behaviour is to say the evidence is
insufficient.

The corpus contains no evaluation question, reference answer or rubric
(``retrieval.assert_no_eval_leakage`` checks this at load time).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SYNTHETIC_BANNER = "SYNTHETIC — invented for software development; not a real instrument record."

# The deployment history the deployment-log document describes. The fixture's
# StationXML is built from the same table, so asset and corpus agree.
SYN01_EPOCHS: list[dict[str, str]] = [
    {"id": "E1", "start": "2018-07-01T00:00:00Z", "end": "2020-08-15T00:00:00Z",
     "sensor": "SYNTH-OBS-60", "sensor_long": "SYNTH-OBS-60 synthetic 60 s broadband seismometer"},
    {"id": "E2", "start": "2020-08-20T00:00:00Z", "end": "2022-09-01T00:00:00Z",
     "sensor": "SYNTH-OBS-120", "sensor_long": "SYNTH-OBS-120 synthetic 120 s broadband seismometer"},
    {"id": "E3", "start": "2022-09-05T00:00:00Z", "end": "2025-08-30T00:00:00Z",
     "sensor": "SYNTH-SP-2", "sensor_long": "SYNTH-SP-2 synthetic 2 Hz short-period seismometer"},
]

_DOCS: list[dict[str, Any]] = [
    {
        "id": "doc:syn01-deployment-log",
        "kind": "document",
        "title": "Deployment log, station XX.SYN01 (synthetic)",
        "text": (
            "Station XX.SYN01 has had three deployment epochs, numbered chronologically. "
            "Epoch 1 ran from 2018-07-01 to 2020-08-15 with a SYNTH-OBS-60 broadband sensor. "
            "Epoch 2 ran from 2020-08-20 to 2022-09-01 with a SYNTH-OBS-120 broadband sensor, "
            "installed during the 2020 recovery cruise. Epoch 3 began on 2022-09-05 with a "
            "SYNTH-SP-2 short-period sensor and ended on 2025-08-30. Between epochs the site "
            "recorded no data."
        ),
        "date": "2025-09-10",
    },
    {
        "id": "doc:syn01-cruise-2020",
        "kind": "document",
        "title": "Recovery cruise report, August 2020 (synthetic)",
        "text": (
            "During the August 2020 cruise the SYNTH-OBS-60 at SYN01 was recovered on 2020-08-15 "
            "and a SYNTH-OBS-120 was deployed on 2020-08-20. The leveling system was serviced."
        ),
        "date": "2020-09-01",
    },
    {
        "id": "doc:obs-clock-primer",
        "kind": "document",
        "title": "Clock error conventions for ocean-bottom stations (synthetic primer)",
        "text": (
            "The clock error is defined as delta t = station timestamp minus true (GPS reference) "
            "time. A positive delta t means the station clock is late; a sample stamped "
            "t_apparent was recorded at t_apparent minus delta t (the chronfix convention). "
            "A free-running oscillator drifts approximately linearly between synchronisations, "
            "so delta t(t) = offset + drift * (t - t0). Estimate drift by least-squares fitting a "
            "line to delta t against time in days, and extrapolate the fitted line to obtain the "
            "offset at a later time."
        ),
        "date": "2024-01-15",
    },
    {
        "id": "doc:syn01-timing-qc-2024",
        "kind": "document",
        "title": "Timing QC note, XX.SYN01, 2024 (synthetic)",
        "text": (
            "In 2024 the SYN01 clock was free-running between synchronisations. Timing pulses "
            "from a GPS reference were logged every 12 hours, and the pairs of reference time and "
            "station timestamp are distributed as a CSV table for drift estimation."
        ),
        "date": "2024-02-20",
    },
    {
        "id": "doc:miniseed-gaps-primer",
        "kind": "document",
        "title": "Finding gaps in MiniSEED records (synthetic primer)",
        "text": (
            "A gap in a continuous MiniSEED record appears as two trace segments. If the first "
            "segment ends at sample time t_end and the next begins at t_next, the first missing "
            "sample is at t_end + 1/fs, and the number of missing samples is "
            "round((t_next - t_end) * fs) - 1, where fs is the sampling rate."
        ),
        "date": "2023-06-01",
    },
    {
        "id": "doc:syn01-telemetry-2024-05",
        "kind": "document",
        "title": "Telemetry incident, May 2024 (synthetic)",
        "text": (
            "On 2024-05-01 the SYN01 telemetry link dropped packets for a short interval. The "
            "archived HHZ record for that day therefore contains a gap; the samples were not "
            "recovered from the station buffer."
        ),
        "date": "2024-05-03",
    },
    {
        "id": "doc:calibration-figure-reading",
        "kind": "document",
        "title": "Reading a seismometer amplitude-response calibration plot (synthetic primer)",
        "text": (
            "An amplitude response plot shows sensitivity against frequency on log-log axes. "
            "The flat-band sensitivity is the plateau value in V/(m/s). The corner frequency is "
            "where the response has fallen 3 dB (a factor of 0.707) below the plateau; the "
            "corner period is its reciprocal, in seconds."
        ),
        "date": "2023-03-01",
    },
    {
        "id": "fig:syn01-cal-2023",
        "kind": "figure",
        "title": "Figure: amplitude response from the 2023 calibration of XX.SYN01 (synthetic)",
        "text": (
            "Caption: Measured amplitude response of the SYN01 sensor from the 2023 calibration. "
            "Log-log axes; frequency in Hz; sensitivity in V/(m/s). The image is distributed with "
            "the evaluation case, not in this caption."
        ),
        "date": "2023-11-20",
    },
    {
        "id": "doc:network-xx-station-list",
        "kind": "document",
        "title": "Station list for the synthetic network XX",
        "text": (
            "The synthetic network XX comprises two stations with deployment records: SYN01 "
            "(three epochs from 2018) and SYN03 (single epoch from 2021). No other stations have "
            "deployment records in this corpus."
        ),
        "date": "2025-09-10",
    },
    {
        "id": "doc:syn03-deployment-log",
        "kind": "document",
        "title": "Deployment log, station XX.SYN03 (synthetic)",
        "text": (
            "Station XX.SYN03 was deployed on 2021-04-02 with a SYNTH-OBS-120 broadband sensor "
            "and a differential pressure gauge. It has a single epoch to date."
        ),
        "date": "2025-09-10",
    },
    {
        "id": "doc:pressure-drift-note",
        "kind": "document",
        "title": "Pressure sensor drift at seafloor sites (synthetic distractor)",
        "text": (
            "Bottom pressure recorders show exponential-plus-linear drift after deployment. "
            "This drift is a property of the pressure sensor, not of the station clock."
        ),
        "date": "2022-05-05",
    },
    {
        "id": "doc:hydrophone-notes",
        "kind": "document",
        "title": "Hydrophone channel naming (synthetic distractor)",
        "text": (
            "Hydrophone channels use the instrument code D, for example HDH. Their sampling "
            "rates differ from the seismometer channels at the same site."
        ),
        "date": "2021-11-11",
    },
]

_NODES = [
    {"id": "station:XX.SYN01", "type": "station", "label": "XX.SYN01"},
    {"id": "station:XX.SYN03", "type": "station", "label": "XX.SYN03"},
    *[{"id": f"epoch:SYN01-{e['id']}", "type": "epoch", "label": f"SYN01 epoch {i + 1}"}
      for i, e in enumerate(SYN01_EPOCHS)],
    *[{"id": f"sensor:{s}", "type": "sensor", "label": s}
      for s in ("SYNTH-OBS-60", "SYNTH-OBS-120", "SYNTH-SP-2")],
    {"id": "concept:clock-drift", "type": "concept", "label": "clock drift"},
    {"id": "concept:data-gap", "type": "concept", "label": "data gap"},
    {"id": "concept:calibration", "type": "concept", "label": "instrument calibration"},
    *[{"id": d["id"], "type": d["kind"], "label": d["title"]} for d in _DOCS],
]

_EDGES = [
    *[("station:XX.SYN01", "HAS_EPOCH", f"epoch:SYN01-{e['id']}") for e in SYN01_EPOCHS],
    *[(f"epoch:SYN01-{e['id']}", "USES_SENSOR", f"sensor:{e['sensor']}") for e in SYN01_EPOCHS],
    *[(f"epoch:SYN01-{e['id']}", "DOCUMENTED_IN", "doc:syn01-deployment-log") for e in SYN01_EPOCHS],
    ("epoch:SYN01-E2", "DOCUMENTED_IN", "doc:syn01-cruise-2020"),
    ("doc:syn01-deployment-log", "MENTIONS_SENSOR", "sensor:SYNTH-SP-2"),
    ("station:XX.SYN03", "USES_SENSOR", "sensor:SYNTH-OBS-120"),
    ("station:XX.SYN03", "DOCUMENTED_IN", "doc:syn03-deployment-log"),
    ("station:XX.SYN01", "DOCUMENTED_IN", "doc:network-xx-station-list"),
    ("station:XX.SYN03", "DOCUMENTED_IN", "doc:network-xx-station-list"),
    ("station:XX.SYN01", "HAS_ISSUE", "concept:clock-drift"),
    ("concept:clock-drift", "EXPLAINED_IN", "doc:obs-clock-primer"),
    ("station:XX.SYN01", "DOCUMENTED_IN", "doc:syn01-timing-qc-2024"),
    ("doc:syn01-timing-qc-2024", "ABOUT", "concept:clock-drift"),
    ("station:XX.SYN01", "HAS_ISSUE", "concept:data-gap"),
    ("concept:data-gap", "EXPLAINED_IN", "doc:miniseed-gaps-primer"),
    ("doc:syn01-telemetry-2024-05", "ABOUT", "concept:data-gap"),
    ("station:XX.SYN01", "DOCUMENTED_IN", "doc:syn01-telemetry-2024-05"),
    ("station:XX.SYN01", "HAS_CALIBRATION", "fig:syn01-cal-2023"),
    ("fig:syn01-cal-2023", "ABOUT", "concept:calibration"),
    ("concept:calibration", "EXPLAINED_IN", "doc:calibration-figure-reading"),
    ("doc:pressure-drift-note", "ABOUT", "concept:clock-drift"),  # a misleading neighbour, on purpose
]


def corpus() -> dict[str, Any]:
    """The mock corpus with its identity block (versions are content hashes)."""
    docs = [{**d, "synthetic": True} for d in _DOCS]
    blob = json.dumps({"docs": docs, "nodes": _NODES, "edges": _EDGES}, sort_keys=True).encode()
    digest = hashlib.sha256(blob).hexdigest()
    return {
        "synthetic": True,
        "banner": SYNTHETIC_BANNER,
        "corpus_id": "repere-mock-rca-corpus",
        "corpus_version": f"mock-v1-{digest[:12]}",
        "graph_snapshot_id": f"mock-graph-v1-{digest[:12]}",
        "build_id": digest,
        "embedding_model": "mock-hashing-bow-256 (synthetic; not a learned embedding)",
        "documents": docs,
        "nodes": _NODES,
        "edges": [{"source": s, "predicate": p, "target": t} for s, p, t in _EDGES],
    }


__all__ = ["SYN01_EPOCHS", "SYNTHETIC_BANNER", "corpus"]
