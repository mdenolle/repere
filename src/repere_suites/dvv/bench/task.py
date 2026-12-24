"""Inspect tasks for the dv/v benchmark: a model alone, or an agent with tools.

Two experimental conditions, everything else held fixed (same questions, same
model settings, same scoring):

``no_tools``  The model reads the question and a summary of the data file
              (array names, shapes, value ranges) and answers in one turn.
              Only for the parameter task: nobody can return 1000 daily values
              without computing them.
``agent``     The model works in a sandboxed Linux workspace (repere.bwrap_sandbox)
              with Python, numpy/scipy/ObsPy and codameter, and the data file in
              /work. It may run code as many times as its budget allows, look at
              the results, and change its mind, then hands in its answer.

Scoring is done outside the sandbox, by codameter, against the true dv/v kept
in the dataset's ``scorer/`` folder; the agent never sees it.

Run one task directly with Inspect (the runner in ``run.py`` does this for a
list of models)::

    inspect eval src/repere_suites/dvv/bench/task.py@dvv_agent \\
        -T dataset_dir=$REPERE_EVAL_DATA_DIR/datasets/dvv_agent_dev -T condition=agent \\
        -T task_type=dvv_series --model openai-api/local/Qwen/Qwen3.6-27B \\
        --model-base-url http://127.0.0.1:8010/v1
"""
from __future__ import annotations

import asyncio
import io
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate, system_message
from inspect_ai.tool import Tool, ToolDef, bash, python, tool
from inspect_ai.util import sandbox, store

from repere.bwrap_sandbox import SANDBOX_NAME, BwrapConfig
from repere_suites.rca.bench import dataset as ds

from .prompts import no_tools_instructions, tools_instructions

CONDITIONS = ("no_tools", "agent")
TASK_TYPES = ("param_recommendation", "dvv_series")
ANSWER_FILE = "/work/dvv.npy"
CONFIG_FILE = "/work/config.json"

SYSTEM = ("You are an experienced seismologist who processes ambient-noise data. Work carefully, "
          "check your intermediate results, and report only what the data support.")


# ---------------------------------------------------------------------------
# tool budget: the agent is told when it has used its tool calls
# ---------------------------------------------------------------------------
def budgeted(t: Tool, name: str, max_calls: int) -> Tool:
    """Wrap a tool so that call number ``max_calls + 1`` and later return a notice instead of running."""
    td = ToolDef(t)
    inner = td.tool

    async def run(**kwargs: Any) -> Any:
        n = store().get("tool_calls_used", 0) + 1
        store().set("tool_calls_used", n)
        if n > max_calls:
            store().set("budget_exhausted", True)
            return (f"Tool budget used up ({max_calls} calls). Do not call tools again: "
                    "hand in your answer now.")
        return await inner(**kwargs)

    return ToolDef(run, name=name, description=td.description, parameters=td.parameters).as_tool()


@tool
def answer_file_check(task_type: str = "dvv_series") -> Tool:
    if task_type == "dvv_series":
        code = ("import numpy as np; a=np.load('/work/dvv.npy'); "
                "print(a.shape, a.dtype, 'NaN:', int(np.isnan(a).sum()))")
        doc = "Check that /work/dvv.npy exists and report its length and number of NaN values."
    else:
        code = ("import json; c=json.load(open('/work/config.json')); "
                "print('valid JSON; keys:', sorted(c) if isinstance(c, dict) else type(c).__name__)")
        doc = "Check that /work/config.json exists, is valid JSON, and list its keys."

    async def execute() -> str:
        r = await sandbox().exec(["python", "-c", code])
        return (r.stdout or r.stderr).strip()

    execute.__doc__ = doc + "\n\n        Returns:\n          A one-line report.\n        "
    return execute


# ---------------------------------------------------------------------------
# dataset -> samples
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _load(dataset_dir: str) -> ds.RCADataset:
    return ds.load_local(dataset_dir, verify=True)


def samples(dataset: ds.RCADataset, *, condition: str, task_type: str, max_calls: int,
            ids: list[str] | None = None) -> list[Sample]:
    out = []
    for q in dataset.questions:
        if q["task_type"] != task_type or (ids and q["id"] not in ids):
            continue
        asset = q["assets"][0]
        host = dataset.asset_path(asset)
        text = q["question"] + "\n\n"
        files = None
        if condition == "agent":
            text += tools_instructions(task_type, q["data_file"], q["geometry"]["n_days"], max_calls)
            files = {q["data_file"]: str(host)}
        else:
            summary = ds.render_asset(host, asset["path"], "npz").text
            text += no_tools_instructions(task_type) + "\n\n" + summary
        out.append(Sample(id=q["id"], input=text, files=files,
                          metadata={"task_type": task_type, "condition": condition, "variant_id": q["variant_id"],
                                    "parent_id": q["parent_id"], "observation_id": q["observation_id"],
                                    "use_case": q["use_case"], "grade": q["grade"],
                                    "asset_host_path": str(host)}))
    return out


# ---------------------------------------------------------------------------
# scoring (host side; uses codameter)
# ---------------------------------------------------------------------------
def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@scorer(metrics=[mean()])
def dvv_scorer(dataset_dir: str):
    dataset = _load(dataset_dir)
    answers = dataset.reference_answers()

    async def score(state: TaskState, target: Target) -> Score:
        from .._testbench import frugalmind

        fm = frugalmind()

        md = state.metadata
        a = answers[state.sample_id]
        sc = a["scoring"]
        th = {"rms_ceiling": sc["rms_ceiling"], "rms_bad": sc["rms_bad"]}
        truth = _npz(dataset.root / a["truth_file"])
        text = state.output.completion or ""
        if md["task_type"] == "param_recommendation":
            obs = _npz(Path(md["asset_host_path"]))
            obs["fs"] = float(obs["fs"])
            # The agent hands in /work/config.json (its last saved draft); the final message is the fallback.
            source, given = "message", text
            if state.metadata.get("condition") == "agent":
                try:
                    raw = await sandbox().read_file(CONFIG_FILE, text=True)
                    json.loads(raw)
                    source, given = "file", raw
                except Exception:  # noqa: BLE001 - no or unreadable file: grade the message
                    pass
            # codameter runs the whole processing chain: off the event loop, so other answers keep going
            res = await asyncio.to_thread(fm.score_config_on_data, given, obs, truth["truth"], th, a["use_case"])
            res["answer_source"] = source
            answer = f"{source}: {json.dumps(res.get('config'))}"
        else:
            series = None
            try:
                raw = await sandbox().read_file(ANSWER_FILE, text=False)
                series = np.load(io.BytesIO(raw), allow_pickle=False).astype(float).ravel()
                source = "file"
            except Exception:  # noqa: BLE001 - no file: fall back to a JSON array in the final message
                source = "message"
            res = await asyncio.to_thread(fm.score_series_on_data, series if series is not None else text,
                                          truth["truth"], truth["days"], th, min_coverage=sc["min_coverage"])
            res["answer_source"] = source
            answer = f"{source}: coverage {res.get('coverage')}"
        naive = a.get("naive_rms")
        textbook = (fm._score_from_rms(naive, th["rms_ceiling"], th["rms_bad"])
                    if naive is not None and math.isfinite(naive) else 0.0)
        meta = {**{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                   for k, v in res.items() if k != "config"},
                "textbook_score": textbook, "nuisance": a["transform"]["name"],
                "tool_calls_used": state.store.get("tool_calls_used", 0),
                "budget_exhausted": bool(state.store.get("budget_exhausted", False)),
                "thresholds": th}
        return Score(value=float(res["score"]), answer=answer, explanation=res.get("reason") or "scored",
                     metadata=meta)

    return score


# ---------------------------------------------------------------------------
# the task
# ---------------------------------------------------------------------------
def make_task(dataset_dir: str, *, condition: str = "agent", task_type: str = "dvv_series",
              max_tool_calls: int = 20, tool_timeout_s: int = 180, time_limit_s: int = 1800,
              ids: list[str] | None = None, sandbox_config: BwrapConfig | None = None) -> Task:
    if condition not in CONDITIONS or task_type not in TASK_TYPES:
        raise ValueError(f"condition {condition!r} / task_type {task_type!r}")
    if condition == "no_tools" and task_type == "dvv_series":
        raise ValueError("the series task needs the agent condition (it requires computation)")
    dataset = _load(str(dataset_dir))
    data = MemoryDataset(samples(dataset, condition=condition, task_type=task_type,
                                 max_calls=max_tool_calls, ids=ids), name=f"dvv-{task_type}")
    if condition == "no_tools":
        return Task(dataset=data, solver=[system_message(SYSTEM), generate()],
                    scorer=dvv_scorer(str(dataset_dir)), name=f"dvv_{task_type}_{condition}")
    tools = [budgeted(python(timeout=tool_timeout_s), "python", max_tool_calls),
             budgeted(bash(timeout=tool_timeout_s), "bash", max_tool_calls)]
    # the check counts toward the same budget: the prompt promises a limit on all tool calls
    tools.append(budgeted(answer_file_check(task_type), "answer_file_check", max_tool_calls))
    agent = react(name="seismologist", prompt=SYSTEM, tools=tools,
                  submit=AgentSubmit(name="submit", description="Hand in your final answer."))
    return Task(dataset=data, solver=agent, scorer=dvv_scorer(str(dataset_dir)),
                sandbox=(SANDBOX_NAME, sandbox_config or BwrapConfig()),
                # backstops: each tool call is 2 messages; the budget wrapper stops calls first
                message_limit=2 * max_tool_calls + 12, time_limit=time_limit_s,
                name=f"dvv_{task_type}_{condition}")


@task
def dvv_agent(dataset_dir: str, condition: str = "agent", task_type: str = "dvv_series",
              max_tool_calls: int = 20, tool_timeout_s: int = 180, time_limit_s: int = 1800) -> Task:
    return make_task(dataset_dir, condition=condition, task_type=task_type, max_tool_calls=max_tool_calls,
                     tool_timeout_s=tool_timeout_s, time_limit_s=time_limit_s)
