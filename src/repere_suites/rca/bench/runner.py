"""Run an RCA benchmark experiment: conditions x cases x epochs through Inspect AI.

    python -m repere_suites.rca.bench.runner --config config/rca/pilot.yaml
    python -m repere_suites.rca.bench.runner --config config/rca/pilot.yaml --model mockllm   # offline

One Inspect eval per condition (so wall-clock and GPU memory are attributable
to a condition), all with the same model object, generation config, epochs,
retrieval ``k`` and tool budget. Retrieval runs in the solver (harness side);
reference answers are read only by the scorer.

Row status: ``scored``; ``error`` (model-side or sample error, a failed attempt
in the primary means); ``void`` (harness-side: ``retrieval_error`` or
``kb_leak``; the model is not called and the row is excluded from means);
``unsupported_modality``. In E5 the tool budget (``max_tool_calls``) is counted
exactly in the solver; when it is spent the model answers once more without
tools and the row carries ``budget_exhausted``.

Output, under ``$REPERE_EVAL_DATA_DIR/runs/<experiment_id>/<run_id>/`` (mode
700; files 600 because they contain prompts and private reference values)::

    run.json            experiment, config and its sha256, git commit and dirty flag,
                        host, model pin, endpoint, dataset provenance, KB identity
    results.jsonl       one row per (condition, case, epoch); schema rca.bench.result.v0.1
    results.parquet     the same rows, nested fields as JSON strings
    summary.csv         per-condition aggregates (no free text)
    summary_by_case.csv per (condition, case) aggregates
    failures.csv        every non-successful row with its failure reason
    plots/*.png         accuracy, latency, reliability and cost by condition
    inspect/            the Inspect logs (full traces)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import SCHEMA_VERSION
from .dataset import DEFAULT_HF_REPO, RCADataset, load_hf, load_local, render_asset
from .endpoints import inspect_model_for, load_endpoints
from .experiment import SYSTEM_PROMPT, TOOLS_ADDENDUM, Condition, ExperimentConfig, load_config
from .retrieval import (
    LeakageIndex,
    MockKnowledgeBase,
    assert_no_eval_leakage,
    check_record_leakage,
    make_retriever,
)
from .scoring import failure_reason, score_response

RESULT_SCHEMA = "rca.bench.result.v0.1"
REPO = Path(__file__).resolve().parents[4]


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def eval_data_dir() -> Path:
    return Path(os.environ.get("REPERE_EVAL_DATA_DIR") or REPO / "data" / "private")


# ---------------------------------------------------------------------------
# GPU memory sampling (host-bound, recorded per condition)
# ---------------------------------------------------------------------------


def _int_or_none(x: str) -> int | None:
    try:
        return int(x.strip())
    except ValueError:
        return None


class GPUSampler:
    def __init__(self, gpus: str | None, interval_s: float = 1.0):
        self.gpus, self.interval = gpus, interval_s
        self.samples: list[tuple[float, int, int | None]] = []  # (t, used MiB summed over gpus, util %)
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def _poll(self) -> tuple[int, int | None] | None:
        cmd = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        if self.gpus:
            cmd[1:1] = ["-i", self.gpus]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        rows = [[_int_or_none(x) for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]
        mem = [r[0] for r in rows if r and r[0] is not None]
        util = [r[1] for r in rows if len(r) > 1 and r[1] is not None]
        # '[N/A]' (MIG slices, some datacenter GPUs) gives None; no memory reading means no sample.
        return (sum(mem), max(util) if util else None) if mem else None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                p = self._poll()
            except Exception:  # one bad reading must not end sampling for the condition
                p = None
            if p:
                self.samples.append((time.time(), *p))
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.gpus is not None:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=10)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"gpus": self.gpus, "peak_memory_used_mib": None, "mean_utilization_pct": None, "n": 0}
        util = [s[2] for s in self.samples if s[2] is not None]
        return {"gpus": self.gpus, "peak_memory_used_mib": max(s[1] for s in self.samples),
                "mean_utilization_pct": round(sum(util) / len(util), 1) if util else None,
                "n": len(self.samples)}


# ---------------------------------------------------------------------------
# Prompt construction (shared by every condition)
# ---------------------------------------------------------------------------


def _fields_text(q: dict[str, Any]) -> str:
    fields = (q.get("answer_format") or {}).get("fields") or {}
    parts = []
    for name, spec in fields.items():
        unit = f", unit {spec['unit']}" if spec.get("unit") else ""
        parts.append(f'"{name}" ({spec.get("type", "string")}{unit})')
    return "Answer fields: " + "; ".join(parts) + "." if parts else ""


def build_user_content(dataset: RCADataset, q: dict[str, Any], evidence: str, *, vision: bool,
                       tools: bool) -> tuple[list[Any], str, list[str]]:
    """(Inspect content parts, the same as plain text for logging, image notes)."""
    from inspect_ai.model import ContentImage, ContentText

    parts: list[Any] = []
    text = [f"Question: {q['question']}"]
    images: list[str] = []
    if q.get("assets"):
        text.append("Attached data:")
        for a in q["assets"]:
            r = render_asset(dataset.asset_path(a), a["path"], a["kind"])
            if r.image_data_uri is not None:
                text.append(f"File {a['path']} ({a['kind']}): image attached below.")
                images.append(r.image_data_uri)
            else:
                text.append(f"File {a['path']} ({a['kind']}):\n{r.text}")
    if evidence:
        text.append(evidence)
    if tools and q.get("assets"):
        text.append("Tools accept the file paths listed above.")
    text.append(_fields_text(q))
    text.append(q.get("answer_instructions", ""))
    body = "\n\n".join(t for t in text if t)
    parts.append(ContentText(text=body))
    notes = []
    for uri in images:
        if vision:
            parts.append(ContentImage(image=uri))
        notes.append(f"<image sha256={hashlib.sha256(uri.encode()).hexdigest()[:16]}>")
    return parts, body + ("\n\n" + "\n".join(notes) if notes else ""), notes


def _tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    results = {}
    for m in messages:
        if getattr(m, "role", None) == "tool":
            err = getattr(m, "error", None)
            results[getattr(m, "tool_call_id", None)] = {
                "output": str(getattr(m, "text", "") or "")[:2000],
                "error": (getattr(err, "message", None) or str(err)) if err else None,
            }
    calls = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            res = results.get(tc.id, {})
            calls.append({"id": tc.id, "function": tc.function, "arguments": tc.arguments,
                          "output": res.get("output"), "error": res.get("error")})
    return calls


# ---------------------------------------------------------------------------
# Inspect task per condition
# ---------------------------------------------------------------------------


BUDGET_LIMIT_TYPE = "tool_calls"
BUDGET_SPENT = ("Tool budget spent: you have used all {n} tool calls allowed. Tools are no longer available. "
                "Give your final answer now, in the required JSON format.")


def make_retrievers(cfg: ExperimentConfig) -> dict[str, Any]:
    """One retriever per condition; each is preflighted (fail fast on a 401 or an unreachable KB)."""
    rcfg = cfg.retrieval
    out: dict[str, Any] = {}
    for cond in cfg.condition_objs():
        kw = {"graph_hops": rcfg.get("graph_hops", 2)} if cond.retrieval != "none" else {}
        r = make_retriever(cond.retrieval, backend=rcfg.get("backend", "mock"), **kw)
        r.preflight()  # raises RuntimeError: the run stops before any model call
        out[cond.id] = r
    return out


def effective_message_limit(cfg: ExperimentConfig) -> int:
    """Inspect message limit for tool conditions: a generous backstop, the tool budget is counted exactly.

    Worst case of the tool loop: system + user, one assistant and one tool message per
    allowed call, the budget notice and the final answer (4 + 2 * max_tool_calls); 4 more as margin.
    """
    return 8 + 2 * int(cfg.tool_budget.get("max_tool_calls", 8))


def _leak_flags(rec: Any, *, questions: list[dict[str, Any]], answer: dict[str, Any], case_id: str,
                index: LeakageIndex | None = None) -> list[str]:
    """Items of one retrieval call that leak evaluation material; they are dropped from ``rec.items``."""
    if not (rec.items or rec.graph_nodes or rec.graph_edges):
        flagged: list[str] = []
    else:
        flagged = [str(i) for i in check_record_leakage(rec, questions=questions, answers=[answer],
                                                        case_id=case_id, index=index)]
    if flagged:
        bad = set(flagged)
        rec.items = [it for it in rec.items if it.id not in bad]
        rec.graph_nodes = [n for n in rec.graph_nodes if str(n.get("id")) not in bad]
        rec.graph_edges = [e for e in rec.graph_edges
                           if f"{e.get('source')}--{e.get('predicate')}-->{e.get('target')}" not in bad]
    rec.leak_flags = flagged
    return flagged


async def _tool_loop(state: Any, generate: Any, max_calls: int) -> Any:
    """Generate with tools, executing at most ``max_calls`` tool calls in total.

    Calls past the budget (also within one parallel batch) are dropped from the
    assistant message before execution. When the budget is reached the model is
    told so and generates once more with the tools removed.
    """
    from inspect_ai.model import ChatMessageUser, execute_tools

    used = dropped = 0
    while used < max_calls:
        state = await generate(state, tool_calls="none")
        last = state.messages[-1] if state.messages else None
        calls = list(getattr(last, "tool_calls", None) or [])
        if not calls or state.completed:
            break
        allowed = calls[: max_calls - used]
        dropped += len(calls) - len(allowed)
        if len(allowed) < len(calls):
            state.messages[-1] = last.model_copy(update={"tool_calls": allowed})
        res = await execute_tools(state.messages, state.tools)
        state.messages.extend(res.messages)
        if res.output is not None:
            state.output = res.output
        used += len(allowed)
    exhausted = used >= max_calls and not state.completed
    state.store.set("n_tool_calls_executed", used)
    state.store.set("tool_calls_dropped", dropped)
    state.store.set("budget_exhausted", exhausted)
    if exhausted:
        state.messages.append(ChatMessageUser(content=BUDGET_SPENT.format(n=max_calls)))
        state.tools = []
        state.tool_choice = "none"
        state = await generate(state, tool_calls="none")
    return state


def make_task(cfg: ExperimentConfig, cond: Condition, dataset: RCADataset, questions: list[dict[str, Any]],
              answers: dict[str, dict[str, Any]], *, vision: bool, retriever: Any = None) -> Any:
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser
    from inspect_ai.scorer import Score, Target, mean, scorer
    from inspect_ai.solver import Generate, TaskState, solver

    from .tools import make_tools

    rcfg = cfg.retrieval
    if retriever is None:
        kw = {"graph_hops": rcfg.get("graph_hops", 2)} if cond.retrieval != "none" else {}
        retriever = make_retriever(cond.retrieval, backend=rcfg.get("backend", "mock"), **kw)
    # Expert evidence is an input chosen by an expert: the harness, not the model, reads it.
    expert = {i: a.get("expert_evidence_ids") or [] for i, a in answers.items()}
    k = int(rcfg.get("k", 4))
    max_calls = int(cfg.tool_budget.get("max_tool_calls", 8))
    # One leakage index per case (all questions, that case's answer row), compiled once.
    leak_index = {i: LeakageIndex.build(questions, [a]) for i, a in answers.items()}

    @solver
    def bench_solver():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            q = state.metadata["question"]
            # Atlas retrieval is a blocking HTTP call (up to 30 s): off the event loop
            rec = await asyncio.to_thread(retriever.retrieve, q["question"], k=k,
                                          expert_ids=expert.get(q["id"]) if cond.retrieval == "expert" else None)
            # Every backend call is checked against this case's answers and all questions.
            flagged = (_leak_flags(rec, questions=questions, answer=answers[q["id"]], case_id=q["id"],
                                   index=leak_index.get(q["id"]))
                       if cond.retrieval != "none" else [])
            # reading the attached files (CSV, MiniSEED, StationXML, PDF, ...) is blocking work too
            parts, prompt_text, _ = await asyncio.to_thread(
                build_user_content, dataset, q, rec.evidence_block(), vision=vision, tools=cond.tools)
            system = SYSTEM_PROMPT + (TOOLS_ADDENDUM if cond.tools else "")
            state.messages = [ChatMessageSystem(content=system), ChatMessageUser(content=parts)]
            state.store.set("retrieval", {**rec.to_dict(), "leak_flags": flagged})
            state.store.set("prompt_text", f"[system]\n{system}\n\n[user]\n{prompt_text}")
            # Infrastructure failure: the model is not called and the row is void, not a model failure.
            void = "retrieval_error" if rec.error else ("kb_leak" if flagged else None)
            if void:
                state.store.set("void", void)
                state.completed = True
                return state
            if cond.tools:
                state.tools = make_tools(dataset.root, [a["path"] for a in q.get("assets") or []])
                state.tool_choice = "auto"
                return await _tool_loop(state, generate, max_calls)
            return await generate(state, tool_calls="none")

        return solve

    @scorer(metrics=[mean()])
    def bench_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            void = state.store.get("void")
            if void:
                return Score(value=0.0, answer="", explanation=f"void: {void}",
                             metadata={"void": void, "failure_reason": void, "scientific_score": None})
            q = state.metadata["question"]
            ref = answers[q["id"]]
            rec = state.store.get("retrieval") or {}
            completion = state.output.completion if state.output else ""
            budget = bool(state.store.get("budget_exhausted"))
            m = score_response(q, ref, completion, retrieved_ids=rec.get("retrieved_ids"),
                               condition_retrieval=cond.retrieval, tools_offered=cond.tools,
                               tool_calls=_tool_calls(state.messages),
                               stop_reason=getattr(state.output, "stop_reason", None) if state.output else None,
                               limit_type=BUDGET_LIMIT_TYPE if budget else None)
            return Score(value=m["scientific_score"], answer=completion[-4000:],
                         explanation=m["failure_reason"] or "ok", metadata=m)

        return score

    samples = [Sample(id=q["id"], input=q["question"], metadata={"question": q}) for q in questions]
    return Task(
        dataset=MemoryDataset(samples=samples, name=f"rca-bench-{cond.id}"),
        solver=bench_solver(),
        scorer=bench_scorer(),
        name=f"rca_bench_{cond.id}",
        # The tool budget is enforced by _tool_loop; this is only a backstop (recorded in run.json).
        message_limit=effective_message_limit(cfg) if cond.tools else None,
        metadata={"condition": cond.id, "retrieval": cond.retrieval, "tools": cond.tools},
    )


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _usage_totals(model_usage: dict[str, Any] | None) -> dict[str, int]:
    # cache reads/writes are separate from input_tokens in Inspect's usage (Anthropic counts
    # cached prompt text there), so they must be kept to price a run correctly
    tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0,
           "input_tokens_cache_read": 0, "input_tokens_cache_write": 0}
    for u in (model_usage or {}).values():
        d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
        for key in tot:
            tot[key] += int(d.get(key) or 0)
    return tot


def _iso(t: Any) -> str | None:
    if t is None:
        return None
    if isinstance(t, datetime):
        t = t.astimezone(timezone.utc).isoformat()
    return str(t).replace("+00:00", "Z")


def _row_base(run: dict[str, Any], cond: Condition, q: dict[str, Any], *, started: Any = None,
              completed: Any = None) -> dict[str, Any]:
    """Row identity and provenance. ``timestamp`` is when the sample completed, when known."""
    exported = _now()
    return {
        "schema": RESULT_SCHEMA,
        "experiment_id": run["experiment_id"],
        "run_id": run["run_id"],
        "timestamp": _iso(completed) or exported,
        "sample_started_at": _iso(started),
        "sample_completed_at": _iso(completed),
        "exported_at": exported,
        "git_commit": run["harness"]["commit"],
        "git_dirty": run["harness"]["dirty"],
        "model_id": run["model"]["model_id"],
        "model_revision": run["model"]["revision"],
        "model_endpoint": run["model"]["endpoint"],
        "inference_config": run["generation"],
        "dataset_id": run["dataset"]["dataset_id"],
        "dataset_revision": run["dataset"].get("hf_revision") or run["dataset"]["content_sha256"],
        "kg_revision": run["knowledge_base"].get("graph_snapshot_id") or run["knowledge_base"].get("corpus_version"),
        "kg_synthetic": run["knowledge_base"].get("synthetic"),
        "condition": cond.id,
        "condition_retrieval": cond.retrieval,
        "condition_tools": cond.tools,
        "case_id": q["id"],
        "parent_id": q.get("parent_id"),
        "observation_id": q.get("observation_id") or q.get("parent_id") or q["id"],
        "task_type": q.get("task_type"),
        "modalities": q.get("modalities"),
        "synthetic_case": q.get("synthetic", False),
    }


_SCORE_FIELDS = (
    "answer_accuracy", "numerical_accuracy", "abstained", "should_abstain", "abstention_correct",
    "false_abstention", "missed_abstention", "well_formed", "task_success", "confidence",
    "cited_ids", "fabricated_citations", "citation_validity", "citation_support",
    "retrieval_recall", "retrieval_precision", "retrieval_mrr", "n_tool_calls", "n_tool_errors",
    "tool_selection", "tool_execution", "stop_reason")


def rows_from_log(log: Any, run: dict[str, Any], cond: Condition, by_id: dict[str, dict[str, Any]],
                  gpu: dict[str, Any], price: Any) -> list[dict[str, Any]]:
    """One row per sample. Status: scored | error (model side; a failed attempt) | void (harness side)."""
    rows = []
    for s in log.samples or []:
        q = by_id[str(s.id)]
        sc = (s.scores or {}).get("bench_scorer")
        m = dict(sc.metadata or {}) if sc else {}
        store = dict(s.store or {})
        tok = _usage_totals(s.model_usage)
        err = str(s.error.message if hasattr(s.error, "message") else s.error) if s.error else None
        void = store.get("void")
        limit = getattr(s, "limit", None)
        limit_type = getattr(limit, "type", None) if limit else None
        if limit and not err and not void and not str(m.get("failure_reason") or "").startswith("budget_exhausted"):
            # An Inspect limit (message backstop, time, tokens) ended the sample: the scorer saw a cut-off run.
            m["scorer_failure_reason"] = m.get("scorer_failure_reason") or m.get("failure_reason")
            m["failure_reason"] = failure_reason(m, None, limit_type=str(limit_type or limit))
        if err:
            status, m["failure_reason"] = "error", f"error: {err[:200]}"
            m.update(scientific_score=0.0, task_success=False, well_formed=False)
        elif void:
            status, m["failure_reason"] = "void", void
            m = {"failure_reason": void}
        else:
            status = "scored"
        priced = price(tok)
        retrieval = store.get("retrieval")
        rows.append({
            **_row_base(run, cond, q, started=getattr(s, "started_at", None),
                        completed=getattr(s, "completed_at", None)),
            "epoch": s.epoch,
            "status": status,
            "prompt": store.get("prompt_text"),
            "retrieval": retrieval,
            "retrieved_ids": (retrieval or {}).get("retrieved_ids"),
            "retrieval_latency_s": (retrieval or {}).get("latency_s"),
            "retrieval_error": (retrieval or {}).get("error"),
            "leak_flags": (retrieval or {}).get("leak_flags") or [],
            "response": s.output.completion if s.output and not void else None,
            "model_reported": getattr(s.output, "model", None) if s.output else None,
            "tool_calls": _tool_calls(s.messages or []),
            "reference_comparison": m.get("per_field"),
            "scientific_score": m.get("scientific_score"),
            **{k: m.get(k) for k in _SCORE_FIELDS},
            "failure_reason": m.get("failure_reason"),
            "scorer_failure_reason": m.get("scorer_failure_reason"),
            "budget_exhausted": bool(store.get("budget_exhausted")) or limit is not None,
            "sample_limit": {"type": limit_type, "limit": getattr(limit, "limit", None)} if limit else None,
            "tool_calls_dropped": store.get("tool_calls_dropped"),
            "input_tokens": tok["input_tokens"],
            "output_tokens": tok["output_tokens"],
            "total_tokens": tok["total_tokens"],
            "reasoning_tokens": tok["reasoning_tokens"],
            "wall_clock_s": s.total_time,
            "working_time_s": s.working_time,
            "gpu_peak_memory_mib_condition": gpu.get("peak_memory_used_mib"),
            "gpu_mean_utilization_pct_condition": gpu.get("mean_utilization_pct"),
            "cost_usd": priced.cost_usd if priced else None,
            "cost_notes": priced.notes if priced else None,
            "error": err,
            "trace": {"log": log.location, "sample_uuid": s.uuid},
        })
    return rows


def unsupported_rows(run: dict[str, Any], cond: Condition, q: dict[str, Any], epochs: int,
                     reason: str) -> list[dict[str, Any]]:
    return [{**_row_base(run, cond, q), "epoch": e, "status": "unsupported_modality",
             "failure_reason": reason, "scientific_score": None} for e in range(1, epochs + 1)]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def load_dataset(cfg: ExperimentConfig) -> RCADataset:
    d = cfg.dataset
    if d.get("source", "local") == "hf":
        return load_hf(d.get("repo") or DEFAULT_HF_REPO, revision=d["revision"])
    path = Path(d["path"]).expanduser()
    if not (path / "scorer" / "manifest.json").is_file():
        if d.get("build_if_missing") == "fixture":
            from .fixture import build_dataset

            build_dataset(path, partition=d.get("partition", "dev"), n_variants=int(d.get("n_variants", 0)))
        else:
            raise FileNotFoundError(f"no dataset at {path}")
    return load_local(path)


def harness_identity(warnings: list[str]) -> dict[str, Any]:
    """Commit, dirty flag and branch. A failed git lookup gives None (unknown), never 'clean'."""
    commit = _git(["rev-parse", "HEAD"])
    porcelain = _git(["status", "--porcelain"])
    dirty = None if commit is None or porcelain is None else bool(porcelain)
    if commit is None:
        warnings.append("git commit unknown (git lookup failed): the harness code that ran is not identified")
    elif dirty is None:
        warnings.append("git dirty state unknown (git status failed)")
    elif dirty:
        warnings.append("harness tree dirty: the commit does not fully describe the code that ran")
    return {"commit": commit, "dirty": dirty, "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"])}


def knowledge_base_identity(cfg: ExperimentConfig, dataset: RCADataset, questions: list[dict[str, Any]],
                            answers: dict[str, dict[str, Any]], warnings: list[str],
                            retriever: Any = None) -> dict[str, Any]:
    """KB identity for run.json, with the leakage guard (mock) and the version checks (real KB).

    ``retriever`` is an already preflighted Atlas retriever (its identity then
    includes what ``/health`` reported, synthetic flag included); without one a
    keyword retriever is built and preflighted here.

    A non-synthetic KB must report a corpus version (else refuse, unless
    ``retrieval.allow_unversioned_kb: true``), and it must match the Atlas build
    the dataset was authored against when the dataset records one (else refuse,
    unless ``retrieval.allow_kb_mismatch: true``).
    """
    backend = cfg.retrieval.get("backend", "mock")
    if backend == "mock":
        kb = MockKnowledgeBase()
        assert_no_eval_leakage(kb.corpus["documents"], questions, list(answers.values()))
        ident: dict[str, Any] = {**kb.identity, "synthetic": True, "backend": "mock"}
    else:
        r = retriever
        if r is None:
            r = make_retriever("keyword", backend=backend)
            r.preflight()
        ident = {"synthetic": False, **dict(r.identity), "backend": backend, "url_env": "ATLAS_API_URL"}
    snap = dataset.provenance.atlas_snapshot or {}
    ds_build = snap.get("build_id")
    ident["dataset_atlas_build_id"] = ds_build
    if ident.get("synthetic"):
        ident["version_check"] = "not applicable (synthetic KB)"
        warnings.append("SYNTHETIC knowledge base (mock Atlas): retrieval numbers do not describe Atlas")
        return ident
    version = ident.get("corpus_version")
    if version is None:
        if not cfg.retrieval.get("allow_unversioned_kb"):
            raise SystemExit("knowledge base reports no corpus_version (set ATLAS_BUILD_ID); refusing to run. "
                             "Set retrieval.allow_unversioned_kb: true in the experiment config to run anyway.")
        ident["version_check"] = "unversioned (allowed by retrieval.allow_unversioned_kb)"
        warnings.append("UNVERSIONED knowledge base: corpus_version is null, so retrieval results cannot be "
                        "tied to an Atlas build (allowed by retrieval.allow_unversioned_kb)")
    elif ds_build and str(ds_build) != str(version):
        if not cfg.retrieval.get("allow_kb_mismatch"):
            raise SystemExit(f"knowledge base corpus_version {version} differs from the dataset's Atlas build "
                             f"{ds_build}; refusing to run. Set retrieval.allow_kb_mismatch: true to run anyway.")
        ident["version_check"] = "mismatch (allowed by retrieval.allow_kb_mismatch)"
        warnings.append(f"KB MISMATCH: corpus_version {version} is not the dataset's Atlas build {ds_build}")
    else:
        ident["version_check"] = "match" if ds_build else "versioned; dataset records no Atlas build"
    return ident


def served_status(ep: Any) -> tuple[dict[str, Any] | None, Path | None]:
    """The status file scripts/rca_serve_vllm.sh wrote for this endpoint's port, if its server is alive.

    Returns (status or None, path checked or None for a non-loopback endpoint).
    """
    u = urlparse(ep.base_url or "")
    if u.hostname not in ("127.0.0.1", "localhost", "::1") or not u.port:
        return None, None
    p = eval_data_dir() / "logs" / f"vllm_{u.port}.json"
    try:
        st = json.loads(p.read_text())
    except (OSError, ValueError):
        return None, p
    try:
        os.kill(int(st["pid"]), 0)
    except PermissionError:
        pass  # alive, owned by another user
    except (OSError, KeyError, TypeError, ValueError):
        return None, p  # stale: the server that wrote it is gone
    return st, p


def _make_dirs(paths: list[Path]) -> None:
    """mkdir each path; chmod 700 only the directories created here (never a user's existing dir)."""
    for p in paths:
        if not p.exists():
            p.mkdir(parents=False)
            p.chmod(0o700)


def run_experiment(cfg: ExperimentConfig, *, model_override: str | None = None,
                   max_connections: int | None = None) -> Path:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from repere.hidden import ensure_untracked_output
    from repere.provenance import ModelPin, capture_host
    from repere_suites.rca.cost import load_price_map, price_usage

    from .probe import hf_snapshot_info
    from .report import aggregate

    # Rows carry prompts and reference values: refuse a tracked output path before any work.
    out_root = Path(cfg.output_dir) if cfg.output_dir else eval_data_dir() / "runs"
    ensure_untracked_output(out_root, repo=REPO)
    if model_override and (cfg.model or {}).get("endpoint") != model_override:
        # The model is part of the experiment: it goes into the config (and its sha256).
        cfg = replace(cfg, model={**(cfg.model or {}), "endpoint": model_override},
                      overrides={**cfg.overrides, "model": model_override})

    warnings: list[str] = []
    endpoints = load_endpoints()
    dataset = load_dataset(cfg)
    if cfg.ids:
        dataset = dataset.filter(ids=cfg.ids)
    answers = dataset.reference_answers()
    questions = dataset.questions

    # Preflight every retriever, then the KB identity (as the preflighted KB reports it),
    # the whole-corpus leakage guard (mock) and the version checks.
    retrievers = make_retrievers(cfg)
    kb_retriever = next((retrievers[c.id] for c in cfg.condition_objs() if c.retrieval != "none"), None)
    kb_ident = knowledge_base_identity(cfg, dataset, questions, answers, warnings, retriever=kb_retriever)

    # Model.
    gen = cfg.generation
    gconf = gen.inspect_config()
    if max_connections:
        gconf.max_connections = max_connections
    mname = cfg.model.get("endpoint", "local")
    vision_source = "config" if "vision" in cfg.model else None
    if mname.startswith("mockllm"):
        model = get_model("mockllm/model", config=gconf)
        vision, gpus, pin = bool(cfg.model.get("vision", False)), None, None
        vision_source = vision_source or "mockllm (no vision)"
        model_info = {"endpoint": "mockllm", "model_id": "mockllm/model", "revision": None, "synthetic": True,
                      "vision": vision, "vision_source": vision_source}
    else:
        ep = endpoints[mname]
        if ep.extra.get("paid") and not cfg.allow_paid:
            raise SystemExit(f"endpoint {mname} is a paid provider; set allow_paid: true in the experiment "
                             "config deliberately (there is no command-line flag)")
        if ep.extra.get("paid"):
            from .endpoints import load_paid_keys

            load_paid_keys()  # the key comes from .env.paid, never .env; not printed or logged
        reach: dict[str, Any] = {}
        served = None
        if ep.kind == "openai_compatible":
            reach = ep.reachable()
            if not reach["ok"]:
                raise SystemExit(f"endpoint {mname} unreachable: {reach.get('error')} "
                                 "(start it, or rerun with --model mockllm for an offline check)")
            if ep.model_id not in (reach.get("models") or []):
                raise SystemExit(f"{mname} serves {reach.get('models')}, not {ep.model_id}")
            served, status_path = served_status(ep)
            if served is None:
                where = f"no live vLLM status file at {status_path}" if status_path else "remote endpoint"
                warnings.append(f"served revision not verified ({where}): model_revision is the runner's "
                                "configured value, not necessarily what the server loaded")
            elif ep.revision and served.get("revision") and served["revision"] != ep.revision:
                raise SystemExit(f"{mname} was started with revision {served['revision']} but the runner "
                                 f"expects {ep.revision} (LOCAL_MODEL_REVISION); refusing to run")
        model = inspect_model_for(ep, config=gconf)
        snap = hf_snapshot_info(ep.model_id, ep.revision) if mname == "local" else {}
        if mname == "local" and snap.get("snapshot_present") is not True:
            warnings.append(f"model snapshot for {ep.model_id}@{ep.revision} not found under {snap.get('hf_home')}: "
                            "dtype, quantization, vision and weights index are unverified")
        if "vision" in cfg.model:
            vision = bool(cfg.model["vision"])
        elif "has_vision" in snap:
            vision, vision_source = bool(snap["has_vision"]), "model config.json on disk"
        else:
            vision = False
        gpus = os.environ.get(ep.extra.get("gpus_env") or "", ep.extra.get("gpus_default")) if mname == "local" else None
        pin = ModelPin(ep.model_id, "vllm" if mname == "local" else "remote",
                       digest=f"hf:{ep.revision}" if ep.revision else None,
                       quantization=str(snap.get("quantization")) if snap else None)
        model_info = {"endpoint": mname, "model_id": ep.model_id, "revision": ep.revision,
                      "endpoint_public": ep.public(), "served_max_model_len": (reach.get("max_model_len") or {}).get(ep.model_id)
                      if ep.kind == "openai_compatible" else None,
                      "served_status": served, "snapshot_present": snap.get("snapshot_present"),
                      "dtype": snap.get("dtype"), "quantization": snap.get("quantization"),
                      "weights_index_sha256": snap.get("weights_index_sha256"), "vision": vision,
                      "vision_source": vision_source or "undetermined (assumed none)",
                      "pinned": bool(pin and pin.pinned)}
    image_cases = [q["id"] for q in questions if "image" in (q.get("modalities") or [])]
    if image_cases and not vision and vision_source is None:
        msg = (f"vision could not be determined (model.vision unset and no config.json under HF_HOME); "
               f"{len(image_cases)} image case(s) become unsupported_modality: {', '.join(image_cases)}. "
               "Set model.vision in the experiment config or HF_HOME.")
        warnings.append(msg)
        print(f"WARNING: {msg}", file=sys.stderr, flush=True)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    run_dir = out_root / cfg.experiment_id / run_id
    out_root.parent.mkdir(parents=True, exist_ok=True)
    _make_dirs([out_root, out_root / cfg.experiment_id, run_dir])

    host = capture_host()
    harness = harness_identity(warnings)
    if dataset.provenance.synthetic:
        warnings.append("SYNTHETIC dataset: results are harness checks, not research findings")
    run: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "experiment_id": cfg.experiment_id,
        "run_id": run_id,
        "created": _now(),
        "config": cfg.expanded,
        "config_path": cfg.source_path,
        "config_sha256": cfg.config_sha256,
        "harness": harness,
        "host": {"host_id": host.host_id, "gpu_summary": host.gpu_summary, "platform": host.platform},
        "model": model_info,
        "generation": {"temperature": gen.temperature, "top_p": gen.top_p, "max_tokens": gen.max_tokens,
                       "seed": gen.seed, "enable_thinking": gen.enable_thinking,
                       "max_connections": gconf.max_connections, "epochs": cfg.epochs,
                       "retrieval_k": cfg.retrieval.get("k"), "tool_budget": cfg.tool_budget,
                       "tool_budget_enforcement": "exact count in the solver; final answer without tools",
                       "message_limit_backstop": effective_message_limit(cfg)},
        "dataset": dataset.provenance.to_dict(),
        "knowledge_base": kb_ident,
        "conditions": [c.__dict__ for c in cfg.condition_objs()],
        "warnings": warnings,
    }

    price_map = load_price_map()

    def price(tok: dict[str, int]):
        if model_info["endpoint"] == "mockllm":
            return None
        totals = {"input_tokens": tok["input_tokens"], "output_tokens": tok["output_tokens"],
                  "input_tokens_cache_read": tok.get("input_tokens_cache_read", 0),
                  "input_tokens_cache_write": tok.get("input_tokens_cache_write", 0)}
        provider = "vllm" if model_info["endpoint"] == "local" else model_info["endpoint"]
        return price_usage(totals, model_requested=f"{provider}/{model_info['model_id']}", model_reported=None,
                           price_map=price_map, allow_unverified=True,
                           local_digest=pin.digest if pin else None)

    by_id = {q["id"]: q for q in questions}
    all_rows: list[dict[str, Any]] = []
    per_condition: dict[str, Any] = {}
    for cond in cfg.condition_objs():
        supported = [q for q in questions if vision or "image" not in (q.get("modalities") or [])]
        for q in questions:
            if q not in supported:
                all_rows += unsupported_rows(run, cond, q, cfg.epochs,
                                             "unsupported_modality: image input, model has no vision")
        task = make_task(cfg, cond, dataset, supported, answers, vision=vision, retriever=retrievers[cond.id])
        t0 = time.time()
        with GPUSampler(gpus) as sampler:
            logs = inspect_eval(task, model=model, epochs=cfg.epochs, log_dir=str(run_dir / "inspect"),
                                log_format="json", display="none", fail_on_error=False, score_display=False)
        gpu = sampler.summary()
        log = logs[0]
        rows = rows_from_log(log, run, cond, by_id, gpu, price)
        all_rows += rows
        per_condition[cond.id] = {"wall_clock_s": round(time.time() - t0, 2), "gpu": gpu,
                                  "inspect_status": log.status, "n_samples": len(rows)}
        (agg,) = aggregate(rows) if rows else ({},)
        prim, comp = agg.get("scientific_score_mean"), agg.get("scientific_score_mean_completed")
        print(f"{cond.id} ({cond.description}): {len(rows)} samples "
              f"(error {agg.get('n_error', 0)}, void {agg.get('n_void', 0)}), scientific score "
              f"{'n/a' if prim is None else f'{prim:.3f}'} over attempted observations (errors as 0), "
              f"{'n/a' if comp is None else f'{comp:.3f}'} completed only, "
              f"{per_condition[cond.id]['wall_clock_s']} s, GPU peak {gpu.get('peak_memory_used_mib')} MiB",
              flush=True)
    run["per_condition"] = per_condition
    run["finished"] = _now()

    from .report import write_outputs

    write_outputs(run_dir, run, all_rows)
    for f in [run_dir, *run_dir.rglob("*")]:
        f.chmod(0o700 if f.is_dir() else 0o600)
    print(f"wrote {run_dir}")
    for w in run["warnings"]:
        print(f"  WARNING: {w}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None, help="endpoint name from config/rca/endpoints.yaml, or mockllm")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--conditions", default=None, help="comma-separated, e.g. E0,E1,E4")
    ap.add_argument("--ids", default=None, help="comma-separated case ids")
    ap.add_argument("--max-connections", type=int, default=None)
    ap.add_argument("--output-dir", default=None,
                    help="default: config output_dir, else $REPERE_EVAL_DATA_DIR/runs (runs-offline for mockllm)")
    a = ap.parse_args(argv)
    if a.output_dir is None and a.model == "mockllm":
        # Keep harness self-checks apart from real runs (the notebook picks the newest run).
        a.output_dir = str(eval_data_dir() / "runs-offline")
    kw = {"epochs": a.epochs, "output_dir": a.output_dir,
          "conditions": a.conditions.split(",") if a.conditions else None,
          "ids": a.ids.split(",") if a.ids else None}
    # --model is part of the experiment: it goes into the config (and its sha256).
    cfg = load_config(a.config, model=a.model, **kw)
    run_experiment(cfg, model_override=a.model, max_connections=a.max_connections)
    return 0


if __name__ == "__main__":
    sys.exit(main())
