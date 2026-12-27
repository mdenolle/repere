"""Pinned downloads of the AgentSeismo test splits.

Each dataset is pinned to a full Hub commit, which fixes every file's content.
Only the test split is fetched. Files stay in the Hugging Face cache ($HF_HOME);
Repère never commits or redistributes a row (CC BY-NC 4.0).
"""
from __future__ import annotations

import csv
import json
from functools import cache
from pathlib import Path
from typing import Any

PINS: dict[str, dict[str, str]] = {
    "phase_association": {"repo": "AgentSeismo/phase-association-parameters",
                          "revision": "28b793e73a99a5d9e000a9759a9a2ef549480502"},
    "phase_picking": {"repo": "AgentSeismo/vlm-phase-picking",
                      "revision": "8b47135fcdb2e5db5e6cd80aa9fbe4c3bdf1a76e"},
    "event_verification": {"repo": "AgentSeismo/event-verification",
                           "revision": "a1d9b6fa655f663b1736407962d670752c48fbbb"},
}
CANARY = "324c917e-c72e-4ac9-ba83-ce3447afae38"


def _snapshot(name: str, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    pin = PINS[name]
    if len(pin["revision"]) != 40:
        raise ValueError(f"{name}: pin a full 40-character commit")
    return Path(snapshot_download(pin["repo"], repo_type="dataset", revision=pin["revision"],
                                  allow_patterns=patterns))


@cache
def phase_association() -> list[dict[str, Any]]:
    root = _snapshot("phase_association", ["data/test.jsonl"])
    return [json.loads(line) for line in (root / "data" / "test.jsonl").read_text().splitlines() if line.strip()]


@cache
def phase_picking() -> tuple[Path, list[dict[str, Any]]]:
    root = _snapshot("phase_picking", ["data/test/*"])
    rows = [json.loads(line) for line in (root / "data/test/metadata.jsonl").read_text().splitlines() if line.strip()]
    return root / "data" / "test", rows


@cache
def event_verification() -> tuple[Path, list[dict[str, Any]]]:
    from huggingface_hub import hf_hub_download

    pin = PINS["event_verification"]
    test_csv = hf_hub_download(pin["repo"], "splits/test.csv", repo_type="dataset", revision=pin["revision"])
    rows = list(csv.DictReader(open(test_csv)))
    root = _snapshot("event_verification", ["splits/test.csv"] + [f"images/{r['event_uid']}_*" for r in rows])
    return root, rows


EVENT_FIGURES = ("map", "moveout_Z", "moveout_1N", "moveout_2E")


# ---------------------------------------------------------------------------
# raw records behind the phase-picking questions (for the "tools" condition)
# ---------------------------------------------------------------------------
PNW_DEFAULT = "/fd2/niyiyu_data/PNWML"  # SeisBench PNW dataset on the evaluation server


def pnw_dir() -> Path:
    import os

    return Path(os.environ.get("PNW_DATASET_DIR") or PNW_DEFAULT)


@cache
def pnw_index() -> Path:
    """JSON index: question id (vp000001_w2000) -> the record in the SeisBench PNW dataset that the
    picking image was drawn from, and its window. Built once into the evaluation data folder.

    The index keeps where the record is and the station position; it never holds the
    reference picks, so the tool server that reads it cannot hand them out."""
    import os

    import pandas as pd

    base = Path(os.environ.get("REPERE_EVAL_DATA_DIR") or Path(__file__).resolve().parents[3] / "data" / "private")
    out = base / "cache" / f"agentseismo_pnw_index_{PINS['phase_picking']['revision'][:12]}.json"
    if out.is_file():
        return out
    _, rows = phase_picking()
    md = pd.read_csv(pnw_dir() / "metadata.csv", low_memory=False,
                     usecols=["event_id", "station_network_code", "station_code", "station_channel_code",
                              "station_latitude_deg", "station_longitude_deg", "trace_name", "trace_start_time",
                              "trace_sampling_rate_hz"])
    md = md[md.event_id.isin({r["source_event_id"] for r in rows})]
    idx = {}
    for r in rows:
        net, sta, loc, cha = r["station_id"].split(".")
        hit = md[(md.event_id == r["source_event_id"]) & (md.station_network_code == net)
                 & (md.station_code == sta) & (md.station_channel_code == cha)]
        if hit.empty:
            continue
        h = hit.iloc[0]
        idx[Path(r["file_name"]).stem] = {
            "trace_name": h.trace_name, "trace_start": h.trace_start_time, "fs": float(h.trace_sampling_rate_hz),
            "window_start": r["window_start_time"], "window_samples": int(r["window_length_samples"]),
            "net": net, "sta": sta, "loc": "" if loc == "--" else loc, "cha": cha,
            "station_latitude_deg": float(h.station_latitude_deg),
            "station_longitude_deg": float(h.station_longitude_deg)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx))
    tmp.replace(out)
    return out


def window_offset(entry: dict[str, Any]) -> int:
    """The sample of the raw record where a question's window starts (index entry from pnw_index)."""
    from datetime import datetime

    def t(v: str) -> datetime:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))

    return round((t(entry["window_start"]) - t(entry["trace_start"])).total_seconds() * entry["fs"])


def _cache_dir() -> Path:
    import os

    return Path(os.environ.get("REPERE_EVAL_DATA_DIR") or Path(__file__).resolve().parents[3] / "data" / "private") / "cache"


def pnw_records() -> Path:
    """Each question's raw record as files (``{id}.mseed``, ``{id}.npz``), for the open and scratch
    conditions; written once by ``seismo_mcp.py --export-records`` (seismo environment). No picks."""
    out = _cache_dir() / f"agentseismo_records_{PINS['phase_picking']['revision'][:12]}"
    if not out.is_dir() or not any(out.glob("*.npz")):
        raise FileNotFoundError(f"{out}: export the records first: .pixi/envs/seismo/bin/python "
                                "src/repere_suites/agentseismo/seismo_mcp.py --export-records " + str(out))
    return out


def literature_cache() -> Path:
    """What the literature tools have fetched (one SQLite file, written by the tool server only), so that
    a paper or search is requested once from its server, not once per question, model and run."""
    out = _cache_dir() / "literature.sqlite"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def wheelhouse() -> Path | None:
    """Local copies of the packages agents install most, mounted read-only, so that each question does not
    download them again. Never written by a sandbox; None when not built (``python -m
    repere_suites.agentseismo.data --wheels``)."""
    out = _cache_dir() / "wheels"
    return out if out.is_dir() and any(out.glob("*.whl")) else None


def build_wheelhouse(python: str, packages: tuple[str, ...] = ("seisbench", "obspy", "torch")) -> Path:
    """Download the packages and what they need, for the sandbox's Python."""
    import subprocess

    out = _cache_dir() / "wheels"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([python, "-m", "pip", "download", "-q", "--only-binary", ":all:", "-d", str(out),
                    "--extra-index-url", "https://download.pytorch.org/whl/cpu", *packages], check=True)
    prefer_local(out)
    return out


def prefer_local(folder: Path) -> None:
    """Give each wheel a build number: of two equal versions pip takes the higher build, and without one
    it takes the package index's copy and downloads it."""
    for w in folder.glob("*.whl"):
        parts = w.name.split("-")
        if len(parts) == 5:  # name, version, python, abi, platform: no build number yet
            w.rename(w.with_name("-".join([*parts[:2], "1", *parts[2:]])))


def seisbench_cache() -> Path:
    """SeisBench weights for the open sandbox (read-only; the sandbox has no network): a copy of ~/.seisbench."""
    out = _cache_dir() / "seisbench"
    if not (out / "models").is_dir():
        raise FileNotFoundError(f"{out}: copy ~/.seisbench there (cp -r ~/.seisbench/. {out}/)")
    return out


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--wheels"]:
        env = Path(__file__).resolve().parents[3] / ".pixi" / "envs" / "agent-scratch"
        print(build_wheelhouse(str(env / "bin" / "python")))
    else:
        raise SystemExit("usage: python -m repere_suites.agentseismo.data --wheels")
