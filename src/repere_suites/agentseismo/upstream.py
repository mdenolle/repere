"""AgentSeismo's own prompts and agent instructions, read at run time from a local copy.

The AgentSeismo code repository is not public yet, so none of its
text is copied into Repère, which is public. Point ``AGENTSEISMO_SRC`` at a checkout (the
evaluation server keeps one at ``$REPERE_EVAL_DATA_DIR/external/agentseismo``); the
run records its commit. Used for:

* ``benchmarks/vlm_phase_picking/prompt.txt``: the VLM picking prompt;
* ``plugin/skills/seismo-catalog/references/{picker-selection,association-parameters}.md``:
  the agent's instructions for choosing a picker and the PyOcto parameters;
* ``training/event_verifier/verifier/{prompts,labels}.py``: the verifier's system prompts,
  the per-event metadata text and the answer parser.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

ENV = "AGENTSEISMO_SRC"


def root() -> Path:
    raw = os.environ.get(ENV)
    if not raw:
        base = os.environ.get("REPERE_EVAL_DATA_DIR")
        raw = str(Path(base) / "external" / "agentseismo") if base else ""
    p = Path(raw) if raw else None
    if p is None or not (p / "benchmarks").is_dir():
        raise FileNotFoundError(
            f"set {ENV} to a checkout of the AgentSeismo repository (private; not copied into Repère)")
    return p


def commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root()), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return None


def picking_prompt() -> str:
    return (root() / "benchmarks" / "vlm_phase_picking" / "prompt.txt").read_text()


def guidance(name: str) -> str:
    """``picker-selection`` or ``association-parameters``: the agent's instructions."""
    return (root() / "plugin" / "skills" / "seismo-catalog" / "references" / f"{name}.md").read_text()


@cache
def _module(name: str) -> ModuleType:
    path = root() / "training" / "event_verifier" / "verifier" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"agentseismo_upstream_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verifier_prompt(kind: str) -> str:
    """``direct``, ``criteria`` or ``criteria_reasoning``."""
    return _module("prompts").SYSTEM_PROMPTS[kind]


def verifier_metadata_text(row: dict[str, Any]) -> str:
    vals = {}
    for k in _module("prompts").EVENT_METADATA_FIELDS:
        v = row.get(k)
        try:
            vals[k] = float(v) if k.endswith(("_deg", "_km")) else int(float(v))
        except (TypeError, ValueError):
            vals[k] = v
    return _module("prompts").build_event_metadata_text(vals)


def verifier_label(text: str) -> str | None:
    """AgentSeismo's parser: FALSE POSITIVE, TRUE SEISMIC EVENT, EARTHQUAKE / NON-EARTHQUAKE, or None."""
    return _module("labels").parse_predicted_label(text or "")


def expert_label(row: dict[str, Any]) -> str:
    """An event's canonical label, from AgentSeismo's own mapping of the dataset columns."""
    lab = _module("labels").canonical_expert_label(row["expert_label"], row.get("expert_event_type"))
    if lab is None:
        raise ValueError(f"{row.get('event_uid')}: no complete expert label")
    return lab


@cache
def verifier_metrics() -> ModuleType:
    """AgentSeismo's metrics module. It imports its siblings, so it is loaded inside a package that
    points at their folder (their own package's __init__ is not run)."""
    pkg = ModuleType("agentseismo_upstream_verifier")
    pkg.__path__ = [str(root() / "training" / "event_verifier" / "verifier")]
    sys.modules[pkg.__name__] = pkg
    return importlib.import_module(f"{pkg.__name__}.metrics")
