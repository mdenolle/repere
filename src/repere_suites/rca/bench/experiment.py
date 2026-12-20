"""Experimental conditions E0-E5 and the experiment configuration.

=====  ====================================  ==============  ============
id     condition                             retrieval mode  tools
=====  ====================================  ==============  ============
E0     base language model                   none            no
E1     + keyword retrieval                   keyword         no
E2     + vector retrieval                    vector          no
E3     + graph retrieval                     graph           no
E4     + expert-selected evidence            expert          no
E5     + graph retrieval + scientific tools  graph           yes (tools.py)
=====  ====================================  ==============  ============

What is held fixed across the conditions of one experiment, by construction
(there is one ``generation`` block, one ``retrieval.k``, one ``tool_budget``
and one model per config, and :func:`load_config` refuses per-condition
overrides): the model and its revision, the question set, the system prompt,
temperature / max tokens / seed / thinking mode, the number of evidence items
``k``, and the tool-call budget. Only the retrieval mode and tool access vary.

A config names no secret and no private seed. ``${VAR}`` and
``${VAR:-default}`` are expanded from the environment.

``config_sha256`` identifies the experiment, not the machine: it hashes the
YAML text as written (before environment expansion) plus the overrides that
change the experiment (epochs, conditions, ids, model endpoint), and leaves out
``output_dir`` and expanded host paths. The expanded values are in
:attr:`ExperimentConfig.expanded` (what ``run.json`` records as ``config``).

The tool budget has one knob, ``tool_budget.max_tool_calls``; any other key
under ``tool_budget`` is refused rather than silently ignored.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Condition:
    id: str
    retrieval: str
    tools: bool
    description: str


CONDITIONS: dict[str, Condition] = {
    c.id: c
    for c in (
        Condition("E0", "none", False, "base language model"),
        Condition("E1", "keyword", False, "language model + keyword retrieval"),
        Condition("E2", "vector", False, "language model + vector retrieval"),
        Condition("E3", "graph", False, "language model + graph retrieval"),
        Condition("E4", "expert", False, "language model + expert-selected evidence"),
        Condition("E5", "graph", True, "language model + graph retrieval + scientific tools"),
    )
}

SYSTEM_PROMPT = (
    "You are a careful geophysicist answering questions about seafloor observatory instruments and data. "
    "Use only the information provided in this conversation (question, attached data, evidence, tool "
    "results) and your general scientific knowledge. When you rely on an evidence item, cite its id in "
    "square brackets. Report numbers with units. If the information is insufficient to answer, abstain "
    "instead of guessing."
)
TOOLS_ADDENDUM = (
    " You can call scientific tools to inspect the attached files; call a tool rather than estimating by "
    "eye when a tool computes what is asked."
)

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


@dataclass
class GenerationSettings:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2048
    seed: int | None = 1234
    enable_thinking: bool = False
    timeout_s: int = 600

    def inspect_config(self) -> Any:
        from inspect_ai.model import GenerateConfig

        return GenerateConfig(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed,
            timeout=self.timeout_s,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
        )


@dataclass
class ExperimentConfig:
    experiment_id: str
    description: str
    dataset: dict[str, Any]
    model: dict[str, Any]
    generation: GenerationSettings
    retrieval: dict[str, Any]
    tool_budget: dict[str, Any]
    conditions: list[str]
    epochs: int = 1
    ids: list[str] | None = None
    output_dir: str | None = None
    allow_paid: bool = False
    source_path: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)
    # What the hash is computed from (set by load_config; not part of to_dict()).
    raw_text: str | None = field(default=None, repr=False, compare=False)
    raw_model_endpoint: str | None = field(default=None, repr=False, compare=False)
    overrides: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("source_path", "raw_text", "raw_model_endpoint", "overrides"):
            d.pop(k, None)
        return d

    @property
    def expanded(self) -> dict[str, Any]:
        """The effective configuration after environment expansion and overrides."""
        return self.to_dict()

    def hash_basis(self) -> dict[str, Any]:
        """What :attr:`config_sha256` covers: the YAML as written plus the effective
        experiment-changing settings. No expanded path, no ``output_dir``."""
        if self.raw_text is None:  # built in code, not loaded from a file
            d = self.to_dict()
            d.pop("output_dir", None)
            return {"config": d}
        extra = {k: v for k, v in self.overrides.items() if k not in _UNHASHED_OVERRIDES}
        return {
            "yaml_sha256": hashlib.sha256(self.raw_text.encode()).hexdigest(),
            "effective": {"epochs": self.epochs, "conditions": list(self.conditions), "ids": self.ids,
                          "model_endpoint": self.overrides.get("model", self.raw_model_endpoint)},
            "overrides": extra,
        }

    @property
    def config_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.hash_basis(), sort_keys=True, default=str).encode()).hexdigest()

    def condition_objs(self) -> list[Condition]:
        return [CONDITIONS[c] for c in self.conditions]


_UNHASHED_OVERRIDES = {"output_dir", "model", "epochs", "conditions", "ids"}  # host-only, or in "effective"
_TOOL_BUDGET_KEYS = {"max_tool_calls"}

_ALLOWED_TOP = {
    "schema", "experiment_id", "description", "dataset", "model", "generation", "retrieval",
    "tool_budget", "conditions", "epochs", "ids", "output_dir", "allow_paid", "notes",
}


def load_config(path: Path | str, *, model: str | None = None, **overrides: Any) -> ExperimentConfig:
    """Load an experiment config. ``model`` (the ``--model`` endpoint name) replaces
    ``model.endpoint``; other keyword overrides (epochs, conditions, ids,
    output_dir, ...) replace top-level keys. ``None`` means "not overridden"."""
    text = Path(path).read_text()
    raw = yaml.safe_load(text)
    unknown = set(raw) - _ALLOWED_TOP
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (per-condition overrides are not allowed)")
    raw_endpoint = (raw.get("model") or {}).get("endpoint")
    raw = _expand(raw)
    given = {k: v for k, v in overrides.items() if v is not None}
    raw.update(given)
    model_cfg = dict(raw.get("model") or {})
    if model is not None:
        model_cfg["endpoint"] = model
        given["model"] = model
    conds = raw.get("conditions") or list(CONDITIONS)
    if any(not isinstance(c, str) for c in conds):
        raise ValueError("conditions are ids only; settings are shared across conditions")
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise ValueError(f"unknown conditions {bad}; known: {sorted(CONDITIONS)}")
    budget = raw.get("tool_budget") or {}
    extra = set(budget) - _TOOL_BUDGET_KEYS
    if extra:
        raise ValueError(f"{path}: unknown tool_budget keys {sorted(extra)}; the only budget is max_tool_calls "
                         "(E5's message limit is derived from it)")
    return ExperimentConfig(
        experiment_id=raw["experiment_id"],
        description=raw.get("description", ""),
        dataset=raw["dataset"],
        model=model_cfg,
        generation=GenerationSettings(**(raw.get("generation") or {})),
        retrieval={"backend": "mock", "k": 4, "graph_hops": 2, **(raw.get("retrieval") or {})},
        tool_budget={"max_tool_calls": 8, **budget},
        conditions=conds,
        epochs=int(raw.get("epochs", 1)),
        ids=raw.get("ids"),
        output_dir=raw.get("output_dir"),
        allow_paid=bool(raw.get("allow_paid", False)),
        source_path=str(path),
        notes=raw.get("notes") or {},
        raw_text=text,
        raw_model_endpoint=raw_endpoint,
        overrides=given,
    )


__all__ = [
    "CONDITIONS",
    "Condition",
    "ExperimentConfig",
    "GenerationSettings",
    "SYSTEM_PROMPT",
    "TOOLS_ADDENDUM",
    "load_config",
]
