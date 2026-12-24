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
