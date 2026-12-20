"""Repère benchmark suites for dv/v processing, backed by codameter.

Thin adapter: all synthesis, pipeline execution and scoring live in
``codameter.frugalmind`` (codameter's own module name, unrelated to this
project's rename); this wraps the rows in Repère's
``DenolleGroupSuite`` / ``BenchmarkRow`` contract.

Two suites, one per output type:

- ``DVVParamRecommendationSuite`` (``param_recommendation``) -- the model returns
  a processing-choice config; the scorer runs it on the hidden synthetic and
  grades recovery of the known dv/v. Cheap, deterministic, sandbox-free.
- ``DVVSeriesSuite`` (``dvv_series``) -- the model returns the recovered dv/v(t)
  series (a ReAct agent runs codameter in the sandbox and prints the array); the
  scorer regresses it against the truth, anchored so a no-change series scores ~0.

``codameter`` is imported lazily, so this module imports even when codameter is
absent; building rows or scoring then raises a clear error. Install the
backend to enable it: ``pip install -r requirements-dvv.txt``.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from repere import DenolleGroupSuite, TaskKind
from repere.export import BenchmarkRow

DATASET_ID = "codameter"  # was "dvv_processing" before codameter v0.3.0
VERSION = "v0.1"
_VALID_SPLITS = ("validation", "test")

# Hidden split written by `pixi run build-hidden codameter` (repere_suites.dvv.hidden):
# a codameter golden directory (cases.json + manifest.json) under
# $REPERE_EVAL_DATA_DIR. codameter reads CODAMETER_GOLDEN_DIR once, at import.
_REPO = Path(__file__).resolve().parents[3]
PRIVATE_DIR = Path(os.environ.get("REPERE_EVAL_DATA_DIR", _REPO / "data" / "private"))
HIDDEN_GOLDEN_DIR = PRIVATE_DIR / "codameter_golden"


def use_hidden_golden_if_present() -> bool:
    """Point codameter at the pulled hidden split, unless the caller already chose.

    An explicit CODAMETER_GOLDEN_DIR wins. Must run before codameter.golden is
    first imported; returns whether the hidden directory is in use.
    """
    if "CODAMETER_GOLDEN_DIR" not in os.environ and (HIDDEN_GOLDEN_DIR / "cases.json").exists():
        os.environ["CODAMETER_GOLDEN_DIR"] = str(HIDDEN_GOLDEN_DIR)
    return os.environ.get("CODAMETER_GOLDEN_DIR") == str(HIDDEN_GOLDEN_DIR)


def _cfm():
    """Import codameter's Repère adapter lazily, with an actionable error.

    The submodule is literally named ``codameter.frugalmind`` upstream (in the
    separate codameter repo, pinned by commit SHA in pyproject.toml) — that
    module path is codameter's to rename, not ours, so it stays as-is here.
    """
    use_hidden_golden_if_present()
    try:
        from ._testbench import frugalmind

        cfm = frugalmind()
    except ImportError as exc:  # pragma: no cover - exercised only without codameter
        raise ImportError(
            "the dv/v suite needs codameter; install it with "
            "`pip install -r requirements-dvv.txt`, which carries the pinned "
            "commit the scores are defined against."
        ) from exc
    return cfm


def _env_split(explicit: str | None) -> str | None:
    split = explicit if explicit is not None else os.environ.get("REPERE_DVV_SPLIT")
    if split in (None, "", "all"):
        return None
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS} or None; got {split!r}")
    return split


class _DVVSuite(DenolleGroupSuite):
    task: str = ""
    task_kind = TaskKind.CODE_GENERATION
    dataset_id = DATASET_ID
    version = VERSION

    def __init__(self, split: str | None = None, visibility: str | None = None) -> None:
        self.split = _env_split(split)
        self.visibility = visibility

    def _rows(self) -> list[dict]:
        return _cfm().build_rows(self.task, split=self.split, visibility=self.visibility)

    def items(self) -> Iterable[tuple[str, Any, Callable[[str, Any], float]]]:
        make = _cfm().make_scorer_from_spec
        for r in self._rows():
            yield (r["prompt"], r["gold"], make(r["scorer_spec"]))

    def export_rows(self) -> Iterable[BenchmarkRow]:
        for r in self._rows():
            yield BenchmarkRow(**r)


class DVVParamRecommendationSuite(_DVVSuite):
    task = "param_recommendation"
    suite_id = "param_recommendation"


class DVVSeriesSuite(_DVVSuite):
    task = "dvv_series"
    suite_id = "dvv_series"


ALL_SUITES = [DVVParamRecommendationSuite(), DVVSeriesSuite()]
