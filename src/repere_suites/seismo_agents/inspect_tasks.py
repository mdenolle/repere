"""Inspect task for seismo_agents: Claude Code, with or without the seismo-agents plugin.

Live run (needs Docker, the image from ``docker/seismo_agents.Dockerfile`` and an API key on the
harness side; one row of the leaderboard is one model x one condition)::

    inspect eval src/repere_suites/seismo_agents/inspect_tasks.py@seismo_agents \\
        -T split=validation -T condition=claude-code+seismo-agents-0.1.0 \\
        --model anthropic/claude-sonnet-5-5

Offline (no model, no Docker; what the tests run)::

    inspect eval src/repere_suites/seismo_agents/inspect_tasks.py@seismo_agents \\
        -T baseline=do_nothing -T sandbox_kind=local --model mockllm/model

Isolation: a Sample carries the prompt and the public part of its row only (``public_view``).
Checkers, judges, the generator's parameters (a planted count is one), the fixture hashes and
the maintainers' description stay in the scorer's closure, keyed by sample id. The agent sees the
staged files and nothing else; the plugin's own eval files are not in the image.

Void vs fail: when the harness cannot score (no row for the sample, the sandbox cannot be read,
a trajectory checker with no trajectory to read, no judge rubric) the score is 0 with
``metadata.void = True`` and a reason; a plain 0 is a real failure.

Requires the ``[eval]`` extra (inspect_ai; inspect_swe for the live solver) and, to build the
validation fixtures, the ``[seismo]`` extra. Imports are absolute so ``inspect eval <file>``
works.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, TaskState, solver

from repere.agents.metrics import with_tool_metrics
from repere_suites.seismo_agents import (
    CONDITION_PLUGIN,
    CONDITION_PLUGIN_V1,
    CONDITIONS,
    FIXTURES_V1,
    MANIFEST_PATH,
    PUBLIC_SEED,
    TEST_FIXTURES_DIR,
    cases_for_condition,
    load_cases,
    load_replay,
)
from repere_suites.seismo_agents.checkers import (
    RunView,
    evaluate,
    file_paths_read,
    last_assistant_text,
    needs_trajectory,
    tool_calls_from_inspect,
)
from repere_suites.seismo_agents.plugin_loading import arm_of, condition_setup
from repere_suites.seismo_agents.staging import public_view, staging_plan

_REPO = Path(__file__).resolve().parents[3]
# One image per plugin condition (each pins its plugin commit); REPERE_SEISMO_COMPOSE overrides both.
COMPOSE_BY_CONDITION = {CONDITION_PLUGIN_V1: _REPO / "docker" / "seismo_agents_v1.compose.yaml"}
COMPOSE_DEFAULT = _REPO / "docker" / "seismo_agents.compose.yaml"
COMPOSE_PATH = Path(os.environ.get("REPERE_SEISMO_COMPOSE", COMPOSE_DEFAULT))


def compose_for(condition: str) -> Path:
    """The compose file of a condition: $REPERE_SEISMO_COMPOSE if set, else the condition's own image."""
    if os.environ.get("REPERE_SEISMO_COMPOSE"):
        return Path(os.environ["REPERE_SEISMO_COMPOSE"])
    return Path(COMPOSE_BY_CONDITION.get(condition, COMPOSE_DEFAULT))
REPLAY_ENV = "REPERE_SEISMO_REPLAY_DIR"
FIXTURES_ENV = "REPERE_SEISMO_FIXTURES_DIR"
BASELINES = ("do_nothing", "good", "bad")

__all__ = ["public_view", "seismo_agents", "seismo_judge", "seismo_scorer", "validation_fixtures"]


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def _mismatches(root: Path, sha: dict[str, str]) -> list[str]:
    return sorted(rel for rel, h in sha.items()
                  if not (root / rel).is_file() or _sha256(root / rel) != h)


def validation_fixtures(root: Path | None = None, *, build: bool = True) -> Path:
    """The public-seed fixture tree, built on first use and checked against the manifest."""
    root = Path(root or os.environ.get(FIXTURES_ENV) or
                Path.home() / ".cache" / "repere" / "seismo_agents" / f"validation-{PUBLIC_SEED}")
    m = _manifest()
    bad = _mismatches(root, m["sha256"])
    if bad and build:
        from repere_suites.seismo_agents import generator  # needs the [seismo] extra
        generator.build(root, m["seed"], m["params"])
        bad = _mismatches(root, m["sha256"])
    if bad:
        raise RuntimeError(f"validation fixtures under {root} do not match the manifest "
                           f"({len(bad)} file(s), e.g. {bad[:3]}); rebuild with the [seismo] extra")
    # the v1 cases (generator_v1, its own public seed and manifest) share the same root
    from repere_suites.seismo_agents.rows_v1 import _manifest_v1
    m1 = _manifest_v1()
    bad = _mismatches(root, m1["sha256"])
    if bad and build:
        from repere_suites.seismo_agents import generator_v1
        generator_v1.build(root, m1["seed"])
        bad = _mismatches(root, m1["sha256"])
    if bad:
        raise RuntimeError(f"v1 validation fixtures under {root} do not match the v1 manifest "
                           f"({len(bad)} file(s), e.g. {bad[:3]}); rebuild with the [seismo] extra")
    return root


def _fixture_dir(row: dict, split: str, root: Path) -> Path:
    if split == "replay":
        d = root / row["inputs"]["replay_case"] / "inputs"
        md5 = row["inputs"].get("md5") or {}
        bad = sorted(rel for rel, h in md5.items() if not (d / rel).is_file()
                     or hashlib.md5((d / rel).read_bytes()).hexdigest() != h)
        if bad:
            raise RuntimeError(f"replay inputs for {row['id']} differ from the staged MD5s: {bad[:3]}")
        return d
    d = root / row["inputs"]["generator"]
    if split == "test" and row["inputs"]["generator"] in FIXTURES_V1:
        from repere_suites.seismo_agents.rows_v1 import TEST_V1_FIXTURES_DIR
        d = TEST_V1_FIXTURES_DIR / row["inputs"]["generator"]
    if split == "test":
        bad = _mismatches(d, row["inputs"].get("sha256") or {})
        if bad:
            raise RuntimeError(f"test fixtures for {row['id']} differ from their hashes ({len(bad)})")
    return d


# ---------------------------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------------------------

def samples_for(rows: list[dict], split: str, root: Path, condition: str,
                plugin_mode: str) -> MemoryDataset:
    extra = condition_setup(condition, plugin_mode)
    samples = []
    for row in rows:
        plan = staging_plan(row, _fixture_dir(row, split, root))
        samples.append(Sample(
            id=row["id"], input=row["prompt"], target="",
            metadata=public_view(row, condition),
            files={rel: str(path) for rel, path in plan.files.items()},
            setup=plan.setup + extra,
        ))
    return MemoryDataset(samples=samples, name="seismo_agents")


# ---------------------------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------------------------


@solver
def seismo_agent(rows_by_id: dict[str, dict], agent_model: str | None = None,
                 turn_limit_factor: float | None = None, attempts: int = 1):
    """Claude Code through inspect_swe, with the row's time limit (and optional turn limit).

    The plugin is loaded (or withheld) by the sample's setup script, not here. Turn limits are
    off by default: inspect counts every bridged generation, subagents and background calls
    included, which is stricter than the plugin's ``max_turns`` and harder on the plugin arm.
    """
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        from inspect_ai.agent import as_solver
        from inspect_ai.util import time_limit, turn_limit
        from inspect_swe import claude_code  # optional extra, imported only for a live run

        row = rows_by_id[str(state.sample_id)]
        limits = [time_limit(row["limits"]["timeout_s"])]
        if turn_limit_factor:
            limits.append(turn_limit(int(row["limits"]["max_turns"] * turn_limit_factor)))
        agent = claude_code(model=agent_model, disallowed_tools=list(row["tools"]["disallowed"]),
                            attempts=attempts)
        return await as_solver(agent, limits=limits)(state, generate)

    return solve


@solver
def do_nothing():
    """Baseline: the agent stops at once. Scores 0 on every case (planted and control)."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        from inspect_ai.model import ModelOutput
        state.output = ModelOutput.from_content(model="do_nothing", content="")
        return state

    return solve


@solver
def scripted(rows_by_id: dict[str, dict], which: str):
    """Baseline: replay the self-test script (``good`` or ``bad``) for each validation case."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        from inspect_ai.model import ChatMessageAssistant, ModelOutput
        from inspect_ai.tool import ToolCall as InspectToolCall
        from inspect_ai.util import sandbox

        from repere_suites.seismo_agents.selftest import script_for

        row = rows_by_id[str(state.sample_id)]
        if row["holdout"]["split"] != "validation":
            raise ValueError("scripted baselines exist for the validation split only")
        fixture = row["inputs"]["generator"]
        if fixture in FIXTURES_V1:
            from repere_suites.seismo_agents.rows_v1 import _manifest_v1
            expected = _manifest_v1()["expected"][fixture]
        else:
            expected = _manifest()["expected"][fixture]
        script = script_for(row["slug"], which)
        sb = sandbox()
        files: dict[str, str | None] = {}
        for rel in script.reads:
            try:
                files[rel] = await sb.read_file(rel)
            except FileNotFoundError:
                files[rel] = None
        res = script.run(files, expected)
        for rel, text in res.writes.items():
            await sb.write_file(rel, text)
        calls = [InspectToolCall(id=f"scripted-{i}", function=c.name, arguments=c.input)
                 for i, c in enumerate(res.calls)]
        if calls:
            state.messages.append(ChatMessageAssistant(content="", tool_calls=calls))
        state.messages.append(ChatMessageAssistant(content=res.message or "done"))
        state.output = ModelOutput.from_content(model=f"scripted-{which}", content=res.message)
        return state

    return solve


# ---------------------------------------------------------------------------------------------
# scorers
# ---------------------------------------------------------------------------------------------


def _void(reason: str, completion: str = "") -> Score:
    return Score(value=0.0, answer=completion, explanation=f"VOID: {reason}",
                 metadata={"void": True, "void_reason": reason})


async def _snapshot(row: dict, state: TaskState, arm: str) -> RunView:
    """Read what the checkers need from the sandbox, once, after the agent stopped."""
    from inspect_ai.log import transcript
    from inspect_ai.util import sandbox

    sb = sandbox()
    res = await sb.exec(["find", ".", "-type", "f", "-not", "-path", "./.git/*",
                         "-not", "-path", "./.claude/*", "-not", "-path", "*/__pycache__/*"])
    if not res.success:
        raise RuntimeError(f"find failed: {res.stderr[:200]}")
    listing = sorted(line[2:] for line in res.stdout.splitlines() if line.startswith("./"))
    present = set(listing)
    files: dict[str, str | None] = {}
    for rel in file_paths_read(row):
        if rel in present:
            try:
                files[rel] = await sb.read_file(rel)
            except (FileNotFoundError, UnicodeDecodeError):
                files[rel] = None
        else:
            files[rel] = None
    events = list(getattr(transcript(), "events", []) or [])
    messages = list(state.messages or [])
    completion = state.output.completion if state.output is not None else ""
    return RunView(files=files, listing=listing,
                   tool_calls=tool_calls_from_inspect(messages, events),
                   last_message=last_assistant_text(messages, completion), arm=arm,
                   trajectory_available=bool(events) or len(messages) > 1)


@scorer(metrics=[mean(), stderr()])
def seismo_scorer(rows_by_id: dict[str, dict], condition: str):
    """1 when the run succeeds as the plugin's score.py defines success, else 0 (or void)."""
    async def score(state: TaskState, target: Target) -> Score:
        row = rows_by_id.get(str(state.sample_id))
        if row is None:
            return _void(f"no row for sample {state.sample_id!r}")
        arm = arm_of(condition)
        try:
            view = await _snapshot(row, state, arm)
        except Exception as exc:  # the harness could not look; not the agent's fault
            return _void(f"could not read the sandbox: {exc}")
        if needs_trajectory(row, arm) and not view.trajectory_available:
            return _void("the run left no trajectory to check tool calls against")
        out, results = await asyncio.to_thread(evaluate, row, view)
        failed = [f"{r.name}: {r.explanation}" for r in results if r.passed is False]
        return Score(
            value=1.0 if out["success"] else 0.0,
            answer=view.last_message[:500],
            explanation="; ".join(failed[:12]) or "all checks passed",
            metadata={"outcome": out, "checks": [r.as_dict() for r in results],
                      "kind": row["kind"], "group": row["group"],
                      "split": row["holdout"]["split"], "agent_condition": condition,
                      **CONDITIONS[condition]},
        )

    return score


_VERDICT_RE = re.compile(r"\b(PASS|FAIL)\b")


@scorer(metrics=[mean()])
def seismo_judge(rows_by_id: dict[str, dict], judge_model: str):
    """OPTIONAL T4 rubric judge (the plugin's judge- graders). Off by default; UNCALIBRATED.

    The plugin's calibration plan (labelled reports, two raters, kappa >= 0.7) has not been run,
    so these scores are reported beside the deterministic score and never replace it.
    """
    async def score(state: TaskState, target: Target) -> Score:
        from inspect_ai.model import get_model
        from inspect_ai.util import sandbox

        row = rows_by_id.get(str(state.sample_id))
        judges = (row or {}).get("judges") or []
        if not judges:
            return _void("no judge rubric for this case")
        model = get_model(judge_model)
        verdicts = []
        for j in judges:
            path = (j.get("focus") or {}).get("path")
            try:
                text = await sandbox().read_file(path)
            except (FileNotFoundError, UnicodeDecodeError):
                verdicts.append({"name": j["name"], "passed": False,
                                 "explanation": f"focus file {path} does not exist"})
                continue
            prompt = (f"{j['rubric']}\n\n--- REPORT ({path}) ---\n{text[:60000]}\n--- END ---\n"
                      "Answer PASS or FAIL on the first line, then one sentence of reasons.")
            out = await model.generate(prompt)
            m = _VERDICT_RE.search(out.completion or "")
            verdicts.append({"name": j["name"], "passed": bool(m and m.group(1) == "PASS"),
                             "explanation": (out.completion or "")[:300]})
        ok = all(v["passed"] for v in verdicts)
        return Score(value=1.0 if ok else 0.0, explanation="; ".join(
            f"{v['name']}: {'PASS' if v['passed'] else 'FAIL'}" for v in verdicts),
            metadata={"uncalibrated": True, "judge_model": judge_model, "verdicts": verdicts,
                      "scorability": "T4"})

    return score


# ---------------------------------------------------------------------------------------------
# task
# ---------------------------------------------------------------------------------------------


def _split_ids(ids: str | list[str] | None) -> list[str] | None:
    if ids in (None, ""):
        return None
    if isinstance(ids, str):
        return [x.strip() for x in ids.split(",") if x.strip()]
    return list(ids)


@task
def seismo_agents(
    split: str = "validation",
    condition: str = CONDITION_PLUGIN,
    group: str | None = None,
    ids: str | None = None,
    agent_model: str | None = None,
    plugin_mode: str = "marketplace",
    baseline: str | None = None,
    sandbox_kind: str = "docker",
    judge_model: str | None = None,
    epochs: int | None = None,
    turn_limit_factor: float | None = None,
    fixtures_dir: str | None = None,
) -> Task:
    """The seismo_agents cases (or a filtered subset) under one condition.

    split: ``validation`` (public), ``test`` (held out; needs $REPERE_EVAL_DATA_DIR) or
      ``replay`` (lab-private inputs under $REPERE_SEISMO_REPLAY_DIR; reported, never ranked).
    condition: ``claude-code``, ``claude-code+seismo-agents-0.1.0`` or ``claude-code+seismo-agents-1.0.0rc1``.
      The v1 cases (generator_v1) need the v1 tools: they are dropped under the 0.1.0 condition.
    agent_model: passed to ``claude_code(model=...)``; default: the task's ``--model``.
    plugin_mode: ``marketplace`` (default) or ``unpack`` (fallback); see plugin_loading.py.
    baseline: ``do_nothing``, ``good`` or ``bad`` replaces the agent (offline self-tests).
    sandbox_kind: ``docker`` (live; the image in docker/) or ``local`` (offline tests only).
    judge_model: enables the optional, uncalibrated T4 judge scorer.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {sorted(CONDITIONS)}; got {condition!r}")
    if baseline is not None and baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}; got {baseline!r}")
    if split == "replay":
        rows = load_replay()
        root_env = os.environ.get(REPLAY_ENV)
        if not root_env:
            raise FileNotFoundError(f"set {REPLAY_ENV} to the replay staging root")
        root = Path(root_env)
        wanted = _split_ids(ids)
        if wanted:
            rows = [r for r in rows if r["id"] in wanted or r["slug"] in wanted]
    else:
        rows = cases_for_condition(load_cases(split=split, group=group, ids=_split_ids(ids)), condition)
        root = (TEST_FIXTURES_DIR if split == "test"
                else validation_fixtures(Path(fixtures_dir) if fixtures_dir else None))
    if not rows:
        raise ValueError("no seismo_agents case matched the filter")
    by_id = {r["id"]: r for r in rows}

    if baseline == "do_nothing":
        agent = do_nothing()
    elif baseline in ("good", "bad"):
        agent = scripted(by_id, baseline)
    else:
        agent = seismo_agent(by_id, agent_model=agent_model, turn_limit_factor=turn_limit_factor)

    scorers = [with_tool_metrics(seismo_scorer(by_id, condition))]
    if judge_model:
        scorers.append(seismo_judge(by_id, judge_model))
    sandbox: Any = ("docker", str(compose_for(condition))) if sandbox_kind == "docker" else sandbox_kind
    return Task(
        dataset=samples_for(rows, split, root, condition, plugin_mode),
        solver=agent,
        scorer=scorers,
        sandbox=sandbox,
        epochs=epochs or max(int(r["limits"].get("epochs", 1)) for r in rows),
        name="seismo_agents",
        metadata={"suite": "seismo_agents", "split": split, "agent_condition": condition,
                  **CONDITIONS[condition], "plugin_mode": plugin_mode, "baseline": baseline,
                  "case_ids": sorted(by_id), "ranked": split == "test"},
    )
