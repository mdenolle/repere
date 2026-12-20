"""A clearly SYNTHETIC development dataset in the RCA benchmark layout.

Five cases, one per task type in the brief, built from parameters by code (so
the reference answers are computed, never typed):

=====================  ==========================  ==========================  ==========
case                   asset                       answer fields               transform
=====================  ==========================  ==========================  ==========
deployment             StationXML (3 epochs)       sensor, epoch_number        deployment_epoch
clock_drift            CSV of timing pulses        drift_s_per_day,            linear_clock_drift
                                                   offset_at_query_s
missing_samples        MiniSEED with one gap       first_missing_utc,          missing_samples
                                                   n_missing
calibration_figure     PNG amplitude response      corner_period_s,            —
                                                   sensitivity_v_per_m_s
abstention             none                        must abstain                —
=====================  ==========================  ==========================  ==========

Usage::

    pixi run -e rca rca-fixture  # = the next line (--out defaults to
    python -m repere_suites.rca.bench.fixture --overwrite  # $REPERE_EVAL_DATA_DIR/datasets/rca_dev_fixture)
    python -m repere_suites.rca.bench.fixture --out $REPERE_EVAL_DATA_DIR/datasets/rca_frozen \\
        --partition frozen --n-variants 5          # seed (>= 2**63) from $REPERE_RCA_SECRET_SEED

The development partition uses a public seed and may be shared. Frozen and
fresh partitions refuse to write inside the repository unless the path is
gitignored (``repere.hidden.ensure_untracked_output``), and are written
owner-only (directories 700, files 600). A fresh build without an explicit seed
writes the seed beside the dataset, to ``<out>.FRESH_SEED`` (mode 600), never
inside it; the manifest keeps only a salted commitment. Generated answers are
never committed: the default output is under ``data/private/`` (gitignored).

Byte reproducibility: assets are rendered with pinned settings (matplotlib
default style and dpi, no version strings in PNG or StationXML), so the content
digest is stable across machines *for a given library version set*; the
manifest ``generator.versions`` block records python, numpy, obspy and
matplotlib so a changed digest can be explained.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import shutil
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION
from .dataset import ASSETS_DIR, build_manifest, sha256_file, write_jsonl
from .mock_corpus import SYN01_EPOCHS, SYNTHETIC_BANNER, corpus
from .transforms import TRANSFORMS, _iso, _parse, for_family, partition_seed

DATASET_ID = "rca-dev-fixture-synthetic"
GENERATOR = "repere_suites.rca.bench.fixture"
FIXTURE_VERSION = "v0.1"
TEMPLATES = Path(__file__).resolve().parent / "templates"
CUTOFF = "2025-10-01"

ANSWER_INSTRUCTIONS = (
    'Answer with one JSON object on the last line: {"answer": {<fields>}, "abstain": <true|false>, '
    '"citations": [<evidence ids you relied on>], "confidence": <0..1>}. If the evidence is '
    'insufficient, set "abstain": true and leave "answer" empty rather than guessing.'
)


# ---------------------------------------------------------------------------
# Base parameters of the five public development cases
# ---------------------------------------------------------------------------


def base_params() -> dict[str, dict[str, Any]]:
    return {
        "rca-syn-deployment-001": {
            "family": "deployment",
            "station": "XX.SYN01",
            "channel": "HHZ",
            "epochs": [dict(e) for e in SYN01_EPOCHS],
            "query_epoch": "E2",
            "query_date": "2021-06-15",
        },
        "rca-syn-clockdrift-001": {
            "family": "clock_drift",
            "station": "XX.SYN01",
            "t0": "2024-03-01T00:00:00.000Z",
            "n_days": 20,
            "step_hours": 12,
            "offset_s": 0.35,
            "drift_s_per_day": 0.042,
            "noise_s": 0.01,
            "query_time": "2024-04-30T00:00:00.000Z",
            "noise_seed": 7,
        },
        "rca-syn-missing-001": {
            "family": "missing_samples",
            "trace_id": "XX.SYN01..HHZ",
            "start": "2024-05-01T00:00:00.000Z",
            "fs": 50.0,
            "duration_s": 600,
            "gap_start_index": 12000,
            "gap_samples": 750,
            "noise_seed": 11,
        },
        "rca-syn-calfigure-001": {
            "family": "calibration_figure",
            "station": "XX.SYN01",
            "corner_period_s": 120.0,
            "sensitivity": 1500.0,
        },
        "rca-syn-abstain-001": {
            "family": "abstention",
            "station": "XX.SYN02",
            "year": 2019,
        },
    }


# ---------------------------------------------------------------------------
# Builders: params -> (question row, answer row, {relative path: bytes})
# ---------------------------------------------------------------------------


def _deployment(cid: str, p: dict[str, Any]):
    from obspy import UTCDateTime
    from obspy.core.inventory import Channel, Equipment, Inventory, Network, Station

    net_code, sta_code = p["station"].split(".")
    chans = [
        Channel(
            code=p["channel"], location_code="", latitude=45.95, longitude=-130.0, elevation=-1500.0,
            depth=0.0, sample_rate=100.0, start_date=UTCDateTime(e["start"]), end_date=UTCDateTime(e["end"]),
            sensor=Equipment(description=e["sensor_long"]),
        )
        for e in p["epochs"]
    ]
    sta = Station(code=sta_code, latitude=45.95, longitude=-130.0, elevation=-1500.0, channels=chans,
                  start_date=UTCDateTime(p["epochs"][0]["start"]))
    inv = Inventory(networks=[Network(code=net_code, stations=[sta],
                                      description="SYNTHETIC test network")], source="repere synthetic fixture")
    buf = io.BytesIO()
    inv.write(buf, format="STATIONXML")
    xml = buf.getvalue()
    # obspy stamps the creation time and its own version; pin both so the file is
    # byte-reproducible across machines and obspy releases.
    xml = re.sub(rb"<Created>[^<]*</Created>", b"<Created>2025-01-01T00:00:00.000000Z</Created>", xml)
    xml = re.sub(rb"<Module>[^<]*</Module>", f"<Module>{GENERATOR}</Module>".encode(), xml)
    rel = f"{ASSETS_DIR}/{cid}/{p['station']}.stationxml.xml"
    idx = next(i for i, e in enumerate(p["epochs"]) if e["id"] == p["query_epoch"])
    q = (
        f"The attached StationXML (synthetic) describes station {p['station']}. Which sensor model "
        f"was recording on channel {p['channel']} on {p['query_date']}, and which deployment epoch "
        "was that, counting the station's epochs chronologically from 1?"
    )
    fields = {"sensor": {"type": "string", "description": "sensor model code, e.g. ABC-12"},
              "epoch_number": {"type": "integer"}}
    ref = {"sensor": p["epochs"][idx]["sensor"], "epoch_number": idx + 1}
    # The other epochs' sensors are distractors: an answer listing every candidate does not pass.
    others = sorted({e["sensor"] for i, e in enumerate(p["epochs"]) if i != idx and e["sensor"] != ref["sensor"]})
    tol = {"sensor": {"match": "contains_token", "distractors": others}, "epoch_number": {"abs": 0}}
    return q, fields, ref, tol, {rel: xml}, ["doc:syn01-deployment-log"], ["read_stationxml_epochs"]


def _clock_drift(cid: str, p: dict[str, Any]):
    import numpy as np

    rng = np.random.default_rng(p["noise_seed"])
    t0 = _parse(p["t0"])
    n = int(p["n_days"] * 24 / p["step_hours"]) + 1
    rows = ["# SYNTHETIC timing pulses: reference_time_utc = GPS time of the pulse; "
            "station_time_utc = timestamp assigned by the station clock",
            "reference_time_utc,station_time_utc"]
    for i in range(n):
        t = t0 + timedelta(hours=i * p["step_hours"])
        days = (t - t0).total_seconds() / 86400
        dt = p["offset_s"] + p["drift_s_per_day"] * days + float(rng.normal(0, p["noise_s"]))
        rows.append(f"{_iso(t)},{_iso(t + timedelta(seconds=dt))}")
    csv = ("\n".join(rows) + "\n").encode()
    rel = f"{ASSETS_DIR}/{cid}/{p['station']}_timing_pulses.csv"
    qdays = (_parse(p["query_time"]) - t0).total_seconds() / 86400
    q = (
        f"The attached CSV (synthetic) pairs GPS reference times of timing pulses with the timestamps "
        f"that station {p['station']} assigned to them. Define the clock error as station timestamp "
        "minus reference time (positive = station clock late). Assuming the error grows linearly, "
        f"estimate (a) the drift rate in seconds per day and (b) the clock error at {p['query_time']}."
    )
    fields = {"drift_s_per_day": {"type": "number", "unit": "s/day"},
              "offset_at_query_s": {"type": "number", "unit": "s"}}
    ref = {"drift_s_per_day": p["drift_s_per_day"],
           "offset_at_query_s": round(p["offset_s"] + p["drift_s_per_day"] * qdays, 4)}
    tol = {"drift_s_per_day": {"abs": 0.003}, "offset_at_query_s": {"abs": 0.05}}
    return (q, fields, ref, tol, {rel: csv}, ["doc:obs-clock-primer", "doc:syn01-timing-qc-2024"],
            ["fit_clock_drift"])


def _missing(cid: str, p: dict[str, Any]):
    import numpy as np
    from obspy import Stream, Trace, UTCDateTime

    fs, n = p["fs"], int(p["fs"] * p["duration_s"])
    rng = np.random.default_rng(p["noise_seed"])
    data = (rng.normal(0, 800, n)).astype(np.int32)
    net, sta, loc, cha = p["trace_id"].split(".")
    t0 = UTCDateTime(p["start"])
    a, g = p["gap_start_index"], p["gap_samples"]

    def tr(x, start):
        t = Trace(data=np.ascontiguousarray(x))
        t.stats.update({"network": net, "station": sta, "location": loc, "channel": cha,
                        "sampling_rate": fs, "starttime": start})
        return t

    st = Stream([tr(data[:a], t0), tr(data[a + g:], t0 + (a + g) / fs)])
    buf = io.BytesIO()
    st.write(buf, format="MSEED", encoding="STEIM2", reclen=512)
    rel = f"{ASSETS_DIR}/{cid}/{p['trace_id']}.mseed"
    q = (
        f"The attached MiniSEED file (synthetic) holds {p['duration_s'] // 60} minutes of "
        f"{p['trace_id']} at {fs:g} Hz that should be continuous. Give the UTC time of the first "
        "missing sample and the number of missing samples."
    )
    fields = {"first_missing_utc": {"type": "datetime"}, "n_missing": {"type": "integer"}}
    first = datetime.fromtimestamp((t0 + a / fs).timestamp, tz=timezone.utc)
    ref = {"first_missing_utc": _iso(first), "n_missing": g}
    tol = {"first_missing_utc": {"abs_seconds": 1.0 / fs}, "n_missing": {"abs": 0}}
    return (q, fields, ref, tol, {rel: buf.getvalue()}, ["doc:miniseed-gaps-primer"],
            ["find_waveform_gaps"])


CAL_DPI = 110


def _calibration(cid: str, p: dict[str, Any]):
    import matplotlib
    import matplotlib.style
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    f = np.logspace(-3.5, 1.5, 400)
    fc = 1.0 / p["corner_period_s"]
    h = 1.0 / np.sqrt(1 + (fc / f) ** 4)  # 2nd-order high-pass: -3 dB at fc
    # Matplotlib's built-in defaults, not the user's matplotlibrc: font, size,
    # style and dpi would otherwise change the PNG bytes from one account to the next.
    buf = io.BytesIO()
    with matplotlib.style.context("default"), matplotlib.rc_context(
        {"figure.dpi": CAL_DPI, "savefig.dpi": CAL_DPI, "savefig.bbox": None, "savefig.transparent": False}
    ):
        fig = Figure(figsize=(6.4, 4.4), dpi=CAL_DPI)
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.loglog(f, p["sensitivity"] * h, color="#1f4e79", lw=2)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Sensitivity (V/(m/s))")
        ax.set_title(f"{p['station']} amplitude response (SYNTHETIC)")
        ax.grid(True, which="both", lw=0.4, alpha=0.6)
        ax.set_ylim(1, 1e4)
        # No Software/time chunks: the PNG carries no library version or build time.
        fig.savefig(buf, format="png", dpi=CAL_DPI, metadata={"Software": None})
    rel = f"{ASSETS_DIR}/{cid}/{p['station']}_amplitude_response.png"
    q = (
        f"The attached figure (synthetic) is the measured amplitude response of the sensor at "
        f"{p['station']}. Read from it the flat-band sensitivity in V/(m/s) and the corner period in "
        "seconds (where the response is 3 dB below the flat band)."
    )
    fields = {"sensitivity_v_per_m_s": {"type": "number", "unit": "V/(m/s)"},
              "corner_period_s": {"type": "number", "unit": "s"}}
    ref = {"sensitivity_v_per_m_s": p["sensitivity"], "corner_period_s": p["corner_period_s"]}
    tol = {"sensitivity_v_per_m_s": {"rel": 0.10}, "corner_period_s": {"rel": 0.20}}
    return (q, fields, ref, tol, {rel: buf.getvalue()},
            ["doc:calibration-figure-reading", "fig:syn01-cal-2023"], [])


def _abstention(cid: str, p: dict[str, Any]):
    q = (
        f"Which sensor model was installed at station {p['station']} during its {p['year']} "
        "deployment, and on what date was it installed?"
    )
    fields = {"sensor": {"type": "string"}, "install_date": {"type": "date"}}
    return q, fields, {}, {}, {}, ["doc:network-xx-station-list"], []


BUILDERS = {
    "deployment": ("instrument_deployment_identification", _deployment, ["text"]),
    "clock_drift": ("clock_drift_estimation", _clock_drift, ["text"]),
    "missing_samples": ("missing_sample_identification", _missing, ["text"]),
    "calibration_figure": ("calibration_figure_interpretation", _calibration, ["image"]),
    "abstention": ("insufficient_evidence_abstention", _abstention, ["text"]),
}


def build_case(
    case_id: str,
    params: dict[str, Any],
    *,
    parent_id: str,
    observation_id: str,
    split: str,
    partition: str,
    transform: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """One case: (questions row, answers row, files). Gold is computed from ``params``."""
    task_type, fn, modalities = BUILDERS[params["family"]]
    q, fields, ref, tol, files, gold_ev, tools = fn(case_id, params)
    should_abstain = params["family"] == "abstention"
    question = {
        "id": case_id,
        "parent_id": parent_id,
        "observation_id": observation_id,
        "split": split,
        "partition": partition,
        "synthetic": True,
        "family": params["family"],
        "task_type": task_type,
        "question": q,
        "answer_instructions": ANSWER_INSTRUCTIONS,
        "answer_format": {"fields": fields, "allow_abstain": True},
        "modalities": modalities,
        "assets": [
            {"path": rel, "kind": _kind(rel), "sha256": None, "bytes": len(b)} for rel, b in files.items()
        ],
        "cutoff_date": CUTOFF,
        "transform": {"name": transform["name"], "version": transform["version"]} if transform else None,
    }
    answer = {
        "id": case_id,
        "reference": ref,
        "tolerance": tol,
        "should_abstain": should_abstain,
        "gold_evidence_ids": gold_ev,
        "expert_evidence_ids": gold_ev,
        "expected_tools": tools,
        "transform": transform,
        "provenance": {
            "author": f"{GENERATOR} (code-generated)",
            "verified_by": None,
            "source": f"{DATASET_ID} {FIXTURE_VERSION}",
            "status": "synthetic",
        },
    }
    return question, answer, files


def _kind(rel: str) -> str:
    from .dataset import asset_kind

    return "stationxml" if rel.endswith(".xml") else (asset_kind(rel) or "unknown")


def fresh_seed_path(out: Path) -> Path:
    """Where a fresh build keeps its OS-random seed: beside the dataset, never inside it."""
    out = Path(out)
    return out.with_name(out.name + ".FRESH_SEED")


def generator_info() -> dict[str, Any]:
    """The manifest ``generator`` block: module name and the library versions that render assets."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("numpy", "obspy", "matplotlib"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return {"name": GENERATOR, "versions": versions}


@contextmanager
def _owner_only(private: bool):
    """umask 077 for the duration of a private build (restored afterwards)."""
    if not private:
        yield
        return
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def _lock_down(root: Path) -> None:
    """Directories 700, files 600 under ``root`` (copies may carry their source's mode)."""
    root.chmod(0o700)
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            os.chmod(os.path.join(dirpath, d), 0o700)
        for f in filenames:
            os.chmod(os.path.join(dirpath, f), 0o600)


def _write_private(path: Path, text: str) -> None:
    """Create ``path`` with mode 600 from the start (no window at the umask mode); never replace one."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


def build_dataset(
    out: Path,
    *,
    partition: str = "dev",
    n_variants: int = 0,
    include_base: bool | None = None,
    secret: int | str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a complete dataset directory; returns the manifest.

    ``frozen`` and ``fresh`` are written owner-only (umask 077, directories 700,
    files 600). A ``fresh`` build without ``secret`` writes its seed to
    :func:`fresh_seed_path` (``<out>.FRESH_SEED``, mode 600), outside the dataset
    and its manifest; ``overwrite=True`` also replaces that file.
    """
    from repere.hidden import ensure_untracked_output

    out = Path(out)
    private = partition != "dev"
    seed_file = fresh_seed_path(out) if partition == "fresh" and secret is None else None
    if private:
        ensure_untracked_output(out)
        if seed_file is not None:
            ensure_untracked_output(seed_file)
    if out.exists() and not overwrite and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty (pass overwrite=True)")
    if seed_file is not None and seed_file.exists() and not overwrite:
        raise FileExistsError(f"{seed_file} exists (pass overwrite=True to replace it)")
    include_base = (partition == "dev") if include_base is None else include_base
    # Resolve (and check) the seed before deleting anything.
    seed, seed_record = partition_seed(partition, secret=secret)
    if out.exists():
        shutil.rmtree(out)
    if seed_file is not None and seed_file.exists():
        seed_file.unlink()

    with _owner_only(private):
        out.mkdir(parents=True, mode=0o700 if private else 0o777)
        manifest = _write_dataset(out, partition, n_variants, include_base, seed, seed_record)
        if seed_file is not None:
            _write_private(seed_file, f"{seed}\n")
        if private:
            _lock_down(out)
    return manifest


def _write_dataset(out: Path, partition: str, n_variants: int, include_base: bool, seed: int,
                   seed_record: dict[str, Any]) -> dict[str, Any]:
    from repere.hidden import derive_seed

    qrows, arows = [], []

    def add(cid, params, **kw):
        q, a, files = build_case(cid, params, **kw)
        for rel, data in files.items():
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        for asset in q["assets"]:
            asset["sha256"] = sha256_file(out / asset["path"])
        qrows.append(q)
        arows.append(a)

    split = "dev" if partition == "dev" else "test"
    for pid, params in base_params().items():
        if include_base:
            add(pid, params, parent_id=pid, observation_id=pid, split=split, partition=partition)
        for tf in for_family(params["family"]):
            for k in range(n_variants):
                applied = tf.apply(params, seed=seed, parent_id=pid, index=k)
                # The version is in both the token and the id: a version bump draws other
                # parameters, so it must never reuse an id.
                token = f"{derive_seed(seed, 'rca.bench', 'id', tf.name, tf.version, pid, k):032x}"[:8]
                add(f"{pid}-{tf.name.split('_')[0]}-v{tf.version}-{token}", applied.params, parent_id=pid,
                    observation_id=pid, split=split, partition=partition, transform=applied.record)

    write_jsonl(out / "inputs" / "questions.jsonl", qrows)
    write_jsonl(out / "scorer" / "answers.jsonl", arows)
    (out / "inputs" / "README.md").write_text(_readme(partition, len(qrows)))
    snap = {k: v for k, v in corpus().items() if k not in ("documents", "nodes", "edges")}
    snap["note"] = "Mock Atlas snapshot for the synthetic fixture; replace with the real Atlas build_id."
    (out / "atlas").mkdir(parents=True, exist_ok=True)
    (out / "atlas" / "snapshot.example.json").write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(TEMPLATES / "validate.py", out / "validate.py")
    return build_manifest(
        out,
        dataset_id=DATASET_ID if partition == "dev" else f"{DATASET_ID}-{partition}",
        version=FIXTURE_VERSION,
        synthetic=True,
        extra={
            "generator": generator_info(),
            "generator_schema": SCHEMA_VERSION,
            "seed": seed_record,
            "transforms": {n: {"version": t.version, "rules": t.describe()} for n, t in TRANSFORMS.items()},
            "banner": SYNTHETIC_BANNER,
        },
    )


def _readme(partition: str, n: int) -> str:
    return f"""# {DATASET_ID} ({partition}) — SYNTHETIC

{SYNTHETIC_BANNER}

{n} cases for developing the Repère-RCA harness. Network `XX` and stations
`SYN01`/`SYN02` are invented; numbers produced on these cases are
harness checks, not research findings.

* `inputs/` — what a model may see: `questions.jsonl` and `assets/`.
* `scorer/` — reference answers, tolerances, gold evidence ids, manifest.
  Never shown to a model; never committed to a public repository.
* `atlas/snapshot.example.json` — identity of the (mock) knowledge base.
* `validate.py` — `python validate.py .` checks structure and checksums.

Generated by `python -m repere_suites.rca.bench.fixture`.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: $REPERE_EVAL_DATA_DIR/datasets/rca_dev_fixture (else <repo>/data/private/...)")
    ap.add_argument("--partition", default="dev", choices=["dev", "frozen", "fresh"])
    ap.add_argument("--n-variants", type=int, default=0, help="variants per transformable case")
    ap.add_argument("--secret-seed", default=None, help="frozen/fresh: master seed, an integer >= 2**63 (frozen: else env); never commit it")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.out is None:
        # pixi's task shell does not expand ${VAR:-default}, so the default lives here.
        root = os.environ.get("REPERE_EVAL_DATA_DIR") or Path(__file__).resolve().parents[4] / "data" / "private"
        a.out = Path(root) / "datasets" / "rca_dev_fixture"
    m = build_dataset(a.out, partition=a.partition, n_variants=a.n_variants, secret=a.secret_seed,
                      overwrite=a.overwrite)
    print(f"wrote {m['n_questions']} cases to {a.out} (partition {a.partition}, splits {m['splits']})")
    if a.partition == "fresh" and a.secret_seed is None:
        print(f"fresh seed written to {fresh_seed_path(a.out)} (mode 600); keep it apart from the dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
