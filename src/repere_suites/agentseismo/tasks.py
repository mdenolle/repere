"""Inspect tasks for three AgentSeismo test sets.

The prompts here are Repère's own: AgentSeismo's original prompts were not
available. Scores follow each dataset card where the card defines one
(phase association: exact match per parameter). Where it does not, the rule is
Repère's and stated in the scorer. Integrity is unchanged from the dv/v suite:
the answer is read from the model's final message only.

    inspect eval src/repere_suites/agentseismo/tasks.py@phase_association \\
        --model openai-api/local/Qwen/Qwen3.5-9B --model-base-url http://127.0.0.1:8010/v1
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import Metric, SampleScore, Score, Target, mean, metric, scorer
from inspect_ai.solver import TaskState, generate, system_message
from inspect_ai.tool import python

from repere.bwrap_sandbox import SANDBOX_NAME, BwrapConfig

from . import data

SYSTEM = ("You are an experienced observational seismologist. Answer from your knowledge of the "
          "data and the literature. Report only what you can support.")


def last_json(text: str) -> dict[str, Any] | None:
    """The last JSON object in a reply (fenced or bare); None when there is none."""
    for m in reversed(list(re.finditer(r"\{(?:[^{}]|\{[^{}]*\})*\}", text or "", re.S))):
        try:
            v = json.loads(m.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------
# phase association: PyOcto parameters for a study region
# ---------------------------------------------------------------------------
PA_KEYS = ("n_picks", "n_p_picks", "n_s_picks", "n_p_and_s_picks", "velocity_model")


def _pa_prompt(r: dict[str, Any]) -> str:
    (la0, la1), (lo0, lo1) = r["lat"], r["lon"]
    return (
        f"You are building an earthquake catalog for: {r['region']} "
        f"(latitude {la0} to {la1}, longitude {lo0} to {lo1}; south and west negative), using PyOcto "
        "(OctoAssociator, PyOcto 0.2.2) to associate machine-learning phase picks into events.\n\n"
        "Choose the association parameters you would use for this region:\n"
        "- n_picks: minimum picks per event\n"
        "- n_p_picks, n_s_picks: minimum P and S picks per event\n"
        "- n_p_and_s_picks: minimum stations with both a P and an S pick\n"
        "- velocity_model: either {\"type\": \"VelocityModel0D\", \"p_velocity\": km/s, \"s_velocity\": km/s, "
        "\"tolerance\": s} for a homogeneous half-space, or {\"type\": \"VelocityModel1D\", \"reference\": "
        "\"Author et al. (year)\", \"tolerance\": s} for a published layered model.\n\n"
        "Use null for a parameter you would leave at PyOcto's default. End your reply with one JSON object "
        "with exactly these keys: " + ", ".join(PA_KEYS) + "."
    )


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def velocity_model_matches(pred: Any, target: dict[str, Any]) -> bool:
    """Card rule: same type, and the same velocities (0D) or the same published model (1D).

    For 1D the published model is matched by the first author's surname and the year,
    so "Hooft et al. (2019)" and "Hooft, Nomikou et al. 2019" agree.
    """
    if not isinstance(pred, dict) or pred.get("type") != target["type"]:
        return False
    if target["type"] == "VelocityModel0D":
        try:
            return all(abs(float(pred[k]) - float(target[k])) < 1e-6 for k in ("p_velocity", "s_velocity"))
        except (KeyError, TypeError, ValueError):
            return False
    ref, got = _norm(target.get("reference") or ""), _norm(str(pred.get("reference") or ""))
    surname = ref.split()[0] if ref else ""
    year = re.findall(r"\b(1[89]\d\d|20\d\d)\b", ref)
    return bool(surname) and surname in got.split() and all(y in got for y in year)


def score_phase_association(pred: dict[str, Any] | None, target: dict[str, Any]) -> dict[str, Any]:
    keys = [k for k in PA_KEYS if target.get(k) is not None]
    per = {}
    for k in keys:
        if pred is None or k not in pred:
            per[k] = False
        elif k == "velocity_model":
            per[k] = velocity_model_matches(pred[k], target[k])
        else:
            try:
                per[k] = int(pred[k]) == int(target[k])
            except (TypeError, ValueError):
                per[k] = False
    return {"score": sum(per.values()) / len(keys) if keys else 0.0, "per_key": per,
            "reason": None if pred is not None else "unparseable"}


@scorer(metrics=[mean()])
def phase_association_scorer():
    targets = {r["id"]: r["target"] for r in data.phase_association()}

    async def score(state: TaskState, target: Target) -> Score:
        pred = last_json(state.output.completion)
        res = score_phase_association(pred, targets[state.sample_id])
        return Score(value=res["score"], answer=json.dumps(pred)[:500] if pred else None,
                     explanation=res["reason"] or "exact match per reported parameter", metadata=res)

    return score


@task
def phase_association(condition: str = "no_tools", max_tool_calls: int = 10) -> Task:
    rows = data.phase_association()
    ds = MemoryDataset([Sample(id=r["id"], input=_pa_prompt(r), metadata={"region": r["region"]}) for r in rows],
                       name="agentseismo-phase-association")
    if condition == "no_tools":
        return Task(dataset=ds, solver=[system_message(SYSTEM), generate()], scorer=phase_association_scorer(),
                    name="agentseismo_phase_association_no_tools")
    agent = react(name="seismologist", prompt=SYSTEM, tools=[python(timeout=120)],
                  submit=AgentSubmit(name="submit", description="Hand in your final answer (the JSON object)."))
    return Task(dataset=ds, solver=agent, scorer=phase_association_scorer(),
                sandbox=(SANDBOX_NAME, BwrapConfig()), message_limit=2 * max_tool_calls + 8,
                name="agentseismo_phase_association_agent")


# ---------------------------------------------------------------------------
# phase picking from an image
# ---------------------------------------------------------------------------
PICK_TOL_S = 0.5   # Repère's success window; errors are kept so any other tolerance can be computed


def score_picks(pred: dict[str, Any] | None, row: dict[str, Any]) -> dict[str, Any]:
    fs = float(row["sampling_rate_hz"])
    out: dict[str, Any] = {"reason": None if pred is not None else "unparseable"}
    hits = []
    for ph in ("p", "s"):
        ref = row[f"{ph}_arrival_sample"]
        try:
            err_s = (float(pred[f"{ph}_sample"]) - ref) / fs  # type: ignore[index]
        except (TypeError, KeyError, ValueError):
            err_s = None
        out[f"{ph}_error_s"] = err_s
        out[f"{ph}_within_analyst"] = err_s is not None and abs(err_s) <= row[f"{ph}_arrival_uncertainty_s"]
        hits.append(err_s is not None and abs(err_s) <= PICK_TOL_S)
    out["score"] = sum(hits) / 2
    return out


@scorer(metrics=[mean()])
def phase_picking_scorer():
    root, rows = data.phase_picking()
    by_id = {r["file_name"]: r for r in rows}

    async def score(state: TaskState, target: Target) -> Score:
        pred = last_json(state.output.completion)
        res = score_picks(pred, by_id[state.metadata["file_name"]])
        return Score(value=res["score"], answer=json.dumps(pred) if pred else None,
                     explanation=res["reason"] or f"share of P and S picks within {PICK_TOL_S} s", metadata=res)

    return score


@task
def phase_picking(window_length_samples: int | None = None) -> Task:
    root, rows = data.phase_picking()
    samples = []
    for r in rows:
        if window_length_samples and r["window_length_samples"] != window_length_samples:
            continue
        n = r["window_length_samples"]
        text = (f"The image shows a three-component seismogram (Z, N, E) of a local earthquake recorded at "
                f"{r['sampling_rate_hz']:g} samples per second. The horizontal axis is in samples from the left "
                f"edge of the window, 0 to {n} ({n / r['sampling_rate_hz']:g} s). Pick the first P arrival and the "
                "first S arrival. End your reply with one JSON object: {\"p_sample\": <integer>, "
                "\"s_sample\": <integer>}.")
        msg = ChatMessageUser(content=[ContentImage(image=str(root / r["file_name"])), ContentText(text=text)])
        samples.append(Sample(id=r["file_name"].split("/")[-1].removesuffix(".png"), input=[msg],
                              metadata={"file_name": r["file_name"], "trace_id": r["trace_id"],
                                        "source_event_id": r["source_event_id"],
                                        "window_length_samples": n, "images_sent": 1}))
    return Task(dataset=MemoryDataset(samples, name="agentseismo-phase-picking"),
                solver=[system_message(SYSTEM), generate()], scorer=phase_picking_scorer(),
                name="agentseismo_phase_picking")


# ---------------------------------------------------------------------------
# event verification from four figures
# ---------------------------------------------------------------------------
def score_verdict(pred: dict[str, Any] | None, row: dict[str, Any]) -> dict[str, Any]:
    verdict = str((pred or {}).get("verdict", "")).strip().lower()
    want = row["expert_label"].lower()
    ok = verdict == want
    etype_ok = None
    if want == "true seismic":
        etype_ok = ok and str((pred or {}).get("event_type", "")).strip().lower() == row["expert_event_type"]
    return {"score": float(ok), "verdict_correct": ok, "event_type_correct": etype_ok,
            "expert_label": row["expert_label"], "reason": None if pred is not None else "unparseable"}


@metric
def balanced_accuracy() -> Metric:
    """Mean of the hit rates on real events and on false positives: always giving the
    same verdict scores 0.5 whatever the class balance (43 of the 60 test events are real)."""

    def calc(scores: list[SampleScore]) -> float:
        hits: dict[str, list[float]] = {}
        for s in scores:
            md = s.score.metadata or {}
            hits.setdefault(str(md.get("expert_label")), []).append(float(s.score.value))
        return sum(sum(v) / len(v) for v in hits.values()) / len(hits) if hits else 0.0

    return calc


@scorer(metrics=[mean(), balanced_accuracy()])
def event_verification_scorer():
    _, rows = data.event_verification()
    by_id = {r["event_uid"]: r for r in rows}

    async def score(state: TaskState, target: Target) -> Score:
        pred = last_json(state.output.completion)
        res = score_verdict(pred, by_id[state.sample_id])
        return Score(value=res["score"], answer=json.dumps(pred) if pred else None,
                     explanation=res["reason"] or "verdict matches the expert label", metadata=res)

    return score


@task
def event_verification() -> Task:
    root, rows = data.event_verification()
    samples = []
    for r in rows:
        u = r["event_uid"]
        text = (f"An automated catalog (deep-learning phase picker and associator) proposed this event: "
                f"{r['num_picks']} picks on {r['num_stations']} stations, located at "
                f"{float(r['event_latitude_deg']):.3f}, {float(r['event_longitude_deg']):.3f}, depth "
                f"{float(r['event_depth_km']):.1f} km. The images are the station map and the move-out plots of "
                "the Z, N/1 and E/2 components (1 Hz high-pass, each trace normalized, machine P picks red, "
                "S picks blue). Decide whether this is a real seismic event or a false positive, and, if real, "
                "whether it is an earthquake or a non-earthquake source. End your reply with one JSON object: "
                "{\"verdict\": \"True Seismic\" or \"False Positive\", \"event_type\": \"earthquake\", "
                "\"non-earthquake\" or null}.")
        content: list[Any] = [ContentImage(image=str(root / "images" / f"{u}_{f}.png")) for f in data.EVENT_FIGURES]
        samples.append(Sample(id=u, input=[ChatMessageUser(content=[*content, ContentText(text=text)])],
                              metadata={"images_sent": len(content)}))
    return Task(dataset=MemoryDataset(samples, name="agentseismo-event-verification"),
                solver=[system_message(SYSTEM), generate()], scorer=event_verification_scorer(),
                name="agentseismo_event_verification")
