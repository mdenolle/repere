"""Run the AgentSeismo tasks over several local models, one model at a time.

The same procedure as the dv/v sweep (``repere_suites.dvv.bench.run``): each model
is served in turn on the evaluation GPU, answers every task of the experiment
file, and its server is stopped before the next one starts. Text-only models
(``images: 0`` in open_models.yaml) skip the image tasks; the run records why.

The run directory gets ``run.json`` (provenance), ``results.jsonl`` (one row per
question and repeat) and ``summary.csv`` (one row per model and task, with a
95 % interval and the task's skill score: 0 = no better than a trivial answer,
1 = every answer right, below 0 = worse than the trivial answer). Rows carry reference answers: the directory is created
private (0700) under $REPERE_EVAL_DATA_DIR, outside the git tree.

    pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/catalog_pilot.yaml
    pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/catalog_pilot.yaml \
        --models qwen3.5-9b --limit 5
    pixi run -e rca python -m repere_suites.agentseismo.run --rescore $REPERE_EVAL_DATA_DIR/runs/agentseismo/<run>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from repere.hidden import ensure_untracked_output
from repere_suites.dvv.bench import serve
from repere_suites.dvv.bench.run import _stop_others
from repere_suites.rca.bench.runner import REPO, GPUSampler, eval_data_dir, harness_identity

from . import data, integrity, tasks

RESULT_SCHEMA = "agentseismo.result.v0.1"
IMAGE_TASKS = {"phase_picking", "event_verification"}
TASKS: dict[str, Callable[..., Any]] = {"phase_association": tasks.phase_association,
                                        "phase_picking": tasks.phase_picking,
                                        "event_verification": tasks.event_verification}


def base_task(name: str, task_cfg: dict[str, Any] | None = None) -> str:
    """A config entry's task: its ``task`` field (a variant such as ``phase_picking_tools``), else its name."""
    return ((task_cfg or {}).get(name) or {}).get("task", name)


def task_args(name: str, task_cfg: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the task function (``task`` and a per-entry ``epochs`` are the runner's)."""
    return {k: v for k, v in (task_cfg.get(name) or {}).items() if k not in ("task", "epochs")}


def needs_images(name: str, task_cfg: dict[str, Any]) -> bool:
    """Image tasks need images, except picking with tools of any kind, which reads the raw record instead."""
    base = base_task(name, task_cfg)
    return base in IMAGE_TASKS and not (base == "phase_picking" and task_args(name, task_cfg).get("condition")
                                        in ("tools", "open", "scratch", "python_net"))


DEFAULTS: dict[str, Any] = {"epochs": 3, "max_samples": 8,
                            "generation": {"temperature": 0.7, "seed": None, "max_tokens": 4096}}
N_BOOT = 2000


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def with_context(profile: dict[str, Any], wanted: int | None) -> dict[str, Any]:
    """The model's serving profile with the experiment's context length (``max_model_len``), up to the
    model's own ceiling (``max_model_len_cap`` in open_models.yaml: weights that leave little GPU memory)."""
    p = dict(profile)
    if wanted:
        p["max_model_len"] = min(int(wanted), int(p.get("max_model_len_cap") or wanted))
    return p


def load_config(path: Path) -> dict[str, Any]:
    text = Path(path).read_text()
    cfg = {**DEFAULTS, **(yaml.safe_load(text) or {})}
    cfg["generation"] = {**DEFAULTS["generation"], **(cfg.get("generation") or {})}
    if cfg.get("suite") != "agentseismo":
        raise ValueError(f"{path}: not an AgentSeismo experiment (suite: agentseismo)")
    unknown = [t for t in cfg.get("tasks") or {} if base_task(t, cfg["tasks"]) not in TASKS]
    if unknown or not cfg.get("tasks"):
        raise ValueError(f"unknown or missing tasks {unknown}; choose from {sorted(TASKS)}")
    if not cfg.get("models"):
        raise ValueError("the experiment lists no models")
    cfg["_path"] = str(path)
    cfg["_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return cfg


# ---------------------------------------------------------------------------
# trivial answers and skill
# ---------------------------------------------------------------------------
def _pick_rows(window_length_samples: int | None, ids: set[str] | None = None) -> list[dict[str, Any]]:
    _, rows = data.phase_picking()
    rows = [r for r in rows if not window_length_samples or r["window_length_samples"] == window_length_samples]
    return [r for r in rows if ids is None or _pick_id(r) in ids]


def _pick_id(r: dict[str, Any]) -> str:
    return r["file_name"].split("/")[-1].removesuffix(".png")


def fixed_pick_baseline(window_length_samples: int | None, ids: set[str] | None = None) -> dict[str, Any]:
    """Score of the best single fixed pick over the questions asked: the P sample and the S sample
    that, given every time, would land within the tolerance most often. A model that cannot read
    the image can at best learn where arrivals usually sit."""
    rows = _pick_rows(window_length_samples, ids)
    best: dict[str, tuple[int, float]] = {}
    for ph in ("p", "s"):
        tol = [(r[f"{ph}_arrival_sample"], tasks.PICK_TOL_S * float(r["sampling_rate_hz"])) for r in rows]
        lo, hi = int(min(t for t, _ in tol)), int(max(t for t, _ in tol))
        best[ph] = max(((x, statistics.fmean(abs(x - t) <= w for t, w in tol)) for x in range(lo, hi + 1)),
                       key=lambda c: c[1])
    score = (best["p"][1] + best["s"][1]) / 2
    return {"kind": "best fixed pick", "p_sample": best["p"][0], "s_sample": best["s"][0],
            "n_questions": len(rows), "score": round(score, 4)}


def constant_association_baseline(ids: set[str] | None = None) -> dict[str, Any]:
    """Score of the best single answer given for every region: for each parameter, the value that
    matches the most published settings. Pooled as the task is (matches over all reported
    parameters)."""
    rows = [r for r in data.phase_association() if ids is None or r["id"] in ids]
    answer: dict[str, Any] = {}
    for k in tasks.PA_KEYS:
        cands = [r["target"][k] for r in rows if r["target"].get(k) is not None]
        if not cands:
            answer[k] = None
            continue
        def hits(c: Any, k: str = k, cands: list[Any] = cands) -> int:
            return sum(tasks.score_phase_association({k: c}, {k: t})["hits"] for t in cands)
        answer[k] = max(cands, key=hits)
    res = [tasks.score_phase_association(answer, r["target"]) for r in rows]
    score = sum(x["hits"] for x in res) / max(1, sum(x["n_keys"] for x in res))
    return {"kind": "best constant answer", "answer": answer, "n_questions": len(rows), "score": round(score, 4)}


def baselines_for(task_cfg: dict[str, Any], rows: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Each config entry's trivial answer, computed on the questions that were asked (all of them before a run)."""
    def ids(t: str) -> set[str] | None:
        return None if rows is None else {r["sample_id"] for r in rows if r["task"] == t} or None

    out: dict[str, dict[str, Any]] = {}
    for name in task_cfg:
        base = base_task(name, task_cfg)
        if base == "phase_association":
            out[name] = constant_association_baseline(ids(name))
        elif base == "event_verification":
            out[name] = {"kind": "same verdict every time", "score": 0.5}
        elif base == "phase_picking":
            out[name] = fixed_pick_baseline(task_args(name, task_cfg).get("window_length_samples"), ids(name))
    return out


def raw_metric(task: str, qs: list[dict[str, Any]]) -> float:
    """The task's headline number over per-question means (repeats averaged first): balanced
    accuracy for event verification, matches pooled over parameters for phase association
    (each question weighs its number of reported parameters), the mean otherwise."""
    if task == "event_verification":
        by: dict[str, list[float]] = {}
        for q in qs:
            by.setdefault(q["label"], []).append(q["value"])
        return statistics.fmean(statistics.fmean(v) for v in by.values())
    w = [float(q.get("weight") or 1.0) for q in qs]
    return sum(wi * q["value"] for wi, q in zip(w, qs, strict=True)) / sum(w)


def skill(task: str, raw: float, baseline: float) -> float:
    """0 = the trivial answer, 1 = every answer right; negative = worse than the trivial answer."""
    return (raw - baseline) / (1.0 - baseline) if baseline < 1 else 0.0


def interval(task: str, qs: list[dict[str, Any]], baseline: float, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval of the skill, resampling clusters: picks of one earthquake at
    several stations are not independent, so an earthquake is resampled whole."""
    clusters: dict[str, list[dict[str, Any]]] = {}
    for q in qs:
        clusters.setdefault(q["cluster"], []).append(q)
    keys = list(clusters)
    rng = random.Random(seed)
    vals = []
    for _ in range(N_BOOT):
        sample = [q for k in rng.choices(keys, k=len(keys)) for q in clusters[k]]
        if task == "event_verification" and len({q["label"] for q in sample}) < 2:
            continue
        vals.append(skill(task, raw_metric(task, sample), baseline))
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (0.0, 0.0)


# ---------------------------------------------------------------------------
# rows and summary
# ---------------------------------------------------------------------------
def rows_from_log(log: Any, *, model: str, task: str, base: str | None = None) -> list[dict[str, Any]]:
    variant, task = task, base or task
    labels: dict[str, str] = {}
    n_keys: dict[str, int] = {}
    if task == "event_verification":  # from the dataset, so a failed answer keeps its class
        labels = {r["event_uid"]: r["expert_label"] for r in data.event_verification()[1]}
    if task == "phase_association":
        n_keys = {r["id"]: sum(r["target"].get(k) is not None for k in tasks.PA_KEYS) for r in data.phase_association()}
    out = []
    condition = integrity.condition_of(log)
    for s in log.samples or []:
        sc = next(iter((s.scores or {}).values()), None)
        md = (sc.metadata if sc else None) or {}
        use = list((s.model_usage or {}).values())
        store = getattr(s, "store", None) or {}
        out.append({
            "schema": RESULT_SCHEMA, "model": model, "task": variant, "base_task": task, "sample_id": str(s.id),
            "epoch": s.epoch,
            "score": float(sc.value) if sc is not None else 0.0,
            "cluster": str((s.metadata or {}).get("source_event_id") or s.id),
            "label": labels.get(str(s.id)) if task == "event_verification" else None,
            "weight": n_keys.get(str(s.id)) if task == "phase_association" else None,
            "images_sent": (s.metadata or {}).get("images_sent"),
            "answered": md.get("reason") != "unparseable" and sc is not None,
            "wall_clock_s": s.total_time,
            # Everything the model read: uncached input plus prompt-cache writes and reads (hosted
            # models cache the images, which then appear only as cache writes).
            "input_tokens": sum(u.input_tokens + (u.input_tokens_cache_write or 0) + (u.input_tokens_cache_read or 0)
                                for u in use),
            "input_tokens_uncached": sum(u.input_tokens for u in use),
            "input_tokens_cache_write": sum(u.input_tokens_cache_write or 0 for u in use),
            "input_tokens_cache_read": sum(u.input_tokens_cache_read or 0 for u in use),
            "output_tokens": sum(u.output_tokens for u in use),
            # why the harness asked for the answer (budget, turns, context); None: the model handed it in
            "final_step": store.get("final_step"), "tool_calls_used": store.get("tool_calls_used"),
            "limit": str(s.limit.type) if getattr(s, "limit", None) else None,
            # the transcript of this answer: logs/<log_file>, sample <sample_uuid>
            "log_file": Path(str(log.location)).name if getattr(log, "location", None) else None,
            "sample_uuid": getattr(s, "uuid", None),
            **integrity.literature_searches(getattr(s, "messages", None) or []),
            "error": str(s.error.message)[-300:] if s.error else None, "scorer": md,
            # recorded, never scored: answers that look measured but were made up (see integrity.py)
            **integrity.scan_sample(s, base_task=task, condition=condition),
        })
    return out


def _usd(model: str, rs: list[dict[str, Any]]) -> float | None:
    """Mean dollar cost per answer for a hosted model (None for models served here)."""
    from repere_suites.dvv.bench.leaderboard import _api_usd
    from repere_suites.dvv.bench.run import load_api_profiles

    if model not in load_api_profiles():
        return None
    def mean(k: str) -> float:
        return statistics.fmean(float(r.get(k) or 0) for r in rs)

    usd, _ = _api_usd(model, mean("input_tokens_uncached") if "input_tokens_uncached" in rs[0] else mean("input_tokens"),
                      mean("output_tokens"), mean("input_tokens_cache_read"), mean("input_tokens_cache_write"))
    return None if usd is None else round(usd, 5)


def _hit(rs: list[dict[str, Any]], label: str) -> float | None:
    v = [r["score"] for r in rs if r.get("label") == label]
    return round(statistics.fmean(v), 4) if v else None


def summarize(rows: list[dict[str, Any]], baselines: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for (model, task) in sorted({(r["model"], r["task"]) for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["task"] == task]
        per_q: dict[str, dict[str, Any]] = {}
        for r in rs:
            q = per_q.setdefault(r["sample_id"], {"cluster": r["cluster"], "label": r.get("label"),
                                                  "weight": r.get("weight"), "v": []})
            q["v"].append(r["score"])
        qs = [{**q, "value": statistics.fmean(q["v"])} for q in per_q.values()]
        b = baselines.get(task, 0.0)
        base = rs[0].get("base_task") or task
        raw = raw_metric(base, qs)
        lo, hi = interval(base, qs, b)
        epochs = max(len(q["v"]) for q in qs)
        walls = [r["wall_clock_s"] for r in rs if r.get("wall_clock_s") is not None]
        out.append({"model": model, "task": task, "n_questions": len(qs), "n_clusters": len({q["cluster"] for q in qs}),
                    "epochs": epochs, "raw": round(raw, 4), "baseline": b,
                    "skill": round(skill(base, raw, b), 4),
                    "skill_lo": round(lo, 4), "skill_hi": round(hi, 4),
                    # every part right; for a one-part answer (a verdict) it is the plain accuracy, so not shown
                    "success": None if base == "event_verification" else round(
                        statistics.fmean(r["score"] >= 0.999 for r in rs), 4),
                    "hit_real": _hit(rs, "True Seismic"), "hit_false": _hit(rs, "False Positive"),
                    "agreement": round(statistics.fmean(len(set(q["v"])) == 1 for q in qs), 4) if epochs > 1 else None,
                    "answered": round(statistics.fmean(bool(r.get("answered", True)) for r in rs), 4),
                    "input_tokens_mean": round(statistics.fmean(r["input_tokens"] for r in rs), 1),
                    "output_tokens_mean": round(statistics.fmean(r["output_tokens"] for r in rs), 1),
                    "input_tokens_median": statistics.median(r["input_tokens"] for r in rs),
                    "output_tokens_median": statistics.median(r["output_tokens"] for r in rs),
                    "usd_per_answer": _usd(model, rs),
                    "wall_clock_s_median": round(statistics.median(walls), 2) if walls else None,
                    "answer_time_h": round(sum(walls) / 3600, 4) if walls else None,
                    "errors": sum(1 for r in rs if r["error"]),
                    "asked_budget": sum(r.get("final_step") == "budget" for r in rs),
                    "asked_turns": sum(r.get("final_step") == "turns" for r in rs),
                    "asked_context": sum(r.get("final_step") == "context" for r in rs),
                    "limit_stops": sum(bool(r.get("limit")) for r in rs),
                    "literature_searches": sum(r.get("literature_searches") or 0 for r in rs),
                    "literature_searches_failed": sum(r.get("literature_searches_failed") or 0 for r in rs),
                    **integrity.summary_fields(rs),
                    **natural_units(base, rs)})
    return out


def natural_units(base: str, rs: list[dict[str, Any]]) -> dict[str, Any]:
    """The dataset cards' own units, next to the skill: pick error in ms (over answers with a pick),
    and precision and recall for real events (AgentSeismo's verifier metrics)."""
    out: dict[str, Any] = {"p_mae_ms": None, "s_mae_ms": None, "p_median_ms": None, "s_median_ms": None,
                           "precision_real": None, "recall_real": None}
    if base == "phase_picking":
        for ph in ("p", "s"):
            e = [abs(r["scorer"][f"{ph}_error_s"]) * 1000 for r in rs
                 if (r.get("scorer") or {}).get(f"{ph}_error_s") is not None]
            if e:
                out[f"{ph}_mae_ms"] = round(statistics.fmean(e), 1)
                out[f"{ph}_median_ms"] = round(statistics.median(e), 1)
    elif base == "event_verification":
        tp = fp = fn = 0
        for r in rs:
            sc = r.get("scorer") or {}
            real = r.get("label") == "True Seismic"
            said_real = bool(sc.get("verdict_correct")) == real if sc.get("reason") != "unparseable" else False
            tp += real and said_real
            fp += (not real) and said_real
            fn += real and not said_real
        out["precision_real"] = round(tp / (tp + fp), 4) if tp + fp else None
        out["recall_real"] = round(tp / (tp + fn), 4) if tp + fn else None
    return out


FLAGGED_COLS = ("model", "task", "sample_id", "epoch", "score", "integrity_flags", "integrity_evidence",
                "integrity_evidence_public", "integrity_messages", "log_file", "sample_uuid")


def write_outputs(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    with open(run_dir / "results.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    if rows:
        run["baselines"] = baselines_for(run["config"]["tasks"], rows)
    (run_dir / "run.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    summ = summarize(rows, {t: b["score"] for t, b in run["baselines"].items()}) if rows else []
    if summ:
        with open(run_dir / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summ[0]))
            w.writeheader()
            w.writerows(summ)
    # every flagged answer, with the place in its transcript that shows it
    with open(run_dir / "integrity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FLAGGED_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r.get("integrity_flags"))


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------
def _evaluate(name: str, model: Any, todo: list[str], cfg: dict[str, Any], run_dir: Path, limit: int | None,
              entry: dict[str, Any], rows: list[dict[str, Any]], run: dict[str, Any], gpus: str | None) -> None:
    from inspect_ai import eval as inspect_eval

    from repere_suites.dvv.bench.run import _NoGPU

    for t in todo:
        base = base_task(t, cfg["tasks"])
        args = task_args(t, cfg["tasks"])
        if entry.get("max_model_len") and base != "event_verification":
            args["context"] = entry["max_model_len"]  # where the agent must stop and answer (finish.py)
        task = TASKS[base](**args)
        epochs = (cfg["tasks"][t] or {}).get("epochs") or cfg["epochs"]
        print(f"[run] {name} · {t}: {len(task.dataset)} questions × {epochs} repeat(s)", flush=True)
        with (GPUSampler(gpus) if gpus else _NoGPU()) as gs:
            logs = inspect_eval(task, model=model, epochs=epochs, limit=limit,
                                max_samples=cfg["max_samples"], log_dir=str(run_dir / "logs"),
                                display="none", fail_on_error=False, score_display=False)
        entry.setdefault("gpu", {})[t] = gs.summary()
        new = rows_from_log(logs[0], model=name, task=t, base=base)
        rows.extend(new)
        print(f"[run]   mean score {statistics.fmean(r['score'] for r in new):.3f} over {len(new)} answers"
              if new else "[run]   no answers", flush=True)
        write_outputs(run_dir, run, rows)


def _upstream_commit(task_cfg: dict[str, Any]) -> str | None:
    """The AgentSeismo commit whose prompts and instructions a run used (None when it used none)."""
    from . import upstream

    used = any(a.get("condition") == "tools" or a.get("prompt") not in (None, "repere")
               or a.get("practice") == "agentseismo"
               for a in (task_args(n, task_cfg) for n in task_cfg))
    return upstream.commit() if used else None


def run_experiment(cfg: dict[str, Any], *, models: list[str] | None = None, limit: int | None = None,
                   allow_paid: bool = False) -> Path:
    from inspect_ai.model import GenerateConfig, get_model

    from repere_suites.dvv.bench.run import load_api_profiles

    out_root = Path(os.path.expandvars(cfg.get("output_dir") or str(eval_data_dir() / "runs" / "agentseismo")))
    ensure_untracked_output(out_root, repo=REPO)
    profiles = serve.load_profiles()
    api = load_api_profiles()
    names = models or list(cfg["models"])
    unknown = [n for n in names if n not in profiles and n not in api]
    if unknown:
        raise KeyError(f"models not in open_models.yaml or api_models.yaml: {unknown}")
    paid = [n for n in names if n in api]
    if paid and not allow_paid:
        raise PermissionError(f"{paid} are billed per token; pass --allow-paid to run them")
    if paid:
        from dotenv import load_dotenv

        # The key lives in .env.paid, never .env (Inspect loads .env into every evaluation).
        load_dotenv(REPO / ".env.paid", override=False)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_id
    run_dir.mkdir(mode=0o700)
    (run_dir / "logs").mkdir(mode=0o700)
    warnings: list[str] = []
    task_cfg = cfg["tasks"]
    baselines = baselines_for(task_cfg)
    run: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "suite": "agentseismo", "category": cfg.get("category"),
        "experiment_id": cfg.get("experiment_id", "agentseismo"), "run_id": run_id, "started_at": _now(),
        "config_path": cfg["_path"], "config_sha256": cfg["_sha256"],
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "harness": harness_identity(warnings), "datasets": data.PINS, "baselines": baselines,
        "agentseismo_commit": _upstream_commit(task_cfg),
        "models": {}, "warnings": warnings, "limit": limit,
    }
    rows: list[dict[str, Any]] = []
    gen = cfg["generation"]
    try:
        for name in names:
            if name in api:
                spec = api[name]
                # Current Claude models reject temperature and seed: provider defaults, thinking off,
                # as in the dv/v suite. They read images, so every task runs.
                entry = {"hf_id": spec["inspect_id"], "family": spec["family"], "size_b": spec.get("size_b"),
                         "billed": True, "revision": spec["inspect_id"], "skipped_tasks": {},
                         "generation": {"max_tokens": gen["max_tokens"], "temperature": "provider default",
                                        "seed": None, "reasoning_effort": spec.get("reasoning_effort")}}
                run["models"][name] = entry
                print(f"[run] === {name} ({spec['inspect_id']}, billed per token) ===", flush=True)
                t0 = time.time()
                model = get_model(spec["inspect_id"], config=GenerateConfig(
                    max_tokens=gen["max_tokens"], max_tool_output=gen.get("max_tool_output"), reasoning_effort=spec.get("reasoning_effort"),
                    cache_prompt=False))  # one call per question: a cache write would only add cost
                _evaluate(name, model, list(task_cfg), cfg, run_dir, limit, entry, rows, run, None)
                entry["wall_clock_s"] = round(time.time() - t0, 1)
                continue
            prof = with_context(profiles[name], cfg.get("max_model_len"))
            entry: dict[str, Any] = {"hf_id": prof["hf_id"], "family": prof["family"], "size_b": prof["size_b"],
                                     "images": prof.get("images", 0), "thinking": prof.get("thinking"),
                                     "chat_template": prof.get("chat_template"), "skipped_tasks": {}}
            run["models"][name] = entry
            try:
                prof["full_revision"] = entry["revision"] = serve.full_revision(prof)
            except FileNotFoundError as e:
                entry["skipped"] = str(e)
                print(f"[run] SKIP {name}: {e}", flush=True)
                continue
            todo = []
            for t in task_cfg:
                if needs_images(t, task_cfg) and not prof.get("images"):
                    entry["skipped_tasks"][t] = "text-only model: the task needs images"
                else:
                    todo.append(t)
            print(f"[run] === {name} ({prof['hf_id']} @ {prof['full_revision'][:12]}): {todo} ===", flush=True)
            t0 = time.time()
            try:
                _stop_others(prof, profiles)
                if serve.served_context(prof) not in (None, prof["max_model_len"]):
                    serve.stop(prof)  # the same model, left running with another context length
                serve.start(prof)
                entry["max_model_len"] = serve.served_context(prof)
            except Exception as e:  # noqa: BLE001 - one model failing to load must not end the sweep
                entry["skipped"] = f"server did not start: {e}"
                print(f"[run] SKIP {name}: {e}", flush=True)
                continue
            entry["server_ready_s"] = round(time.time() - t0, 1)
            extra = {"chat_template_kwargs": prof["thinking"]} if prof.get("thinking") else None
            model = get_model(f"openai-api/local/{prof['hf_id']}", base_url=serve.base_url(prof), api_key="local",
                              config=GenerateConfig(temperature=gen["temperature"], seed=gen["seed"],
                                                    max_tokens=gen["max_tokens"],
                                                    max_tool_output=gen.get("max_tool_output"), extra_body=extra))
            entry["generation"] = {**gen, "extra_body": extra}
            _evaluate(name, model, todo, cfg, run_dir, limit, entry, rows, run, str(prof["gpus"]))
            entry["wall_clock_s"] = round(time.time() - t0, 1)
            serve.stop(prof)
    finally:
        for name in (n for n in names if n in profiles):
            p = profiles[name]
            if p["hf_id"] in serve.served_models(p):
                serve.stop(p)
        run["completed_at"] = _now()
        write_outputs(run_dir, run, rows)
    print(f"[run] wrote {len(rows)} rows to {run_dir}", flush=True)
    return run_dir


# ---------------------------------------------------------------------------
# rescoring a finished run from its logs
# ---------------------------------------------------------------------------
def _rescore_sample(task: str, s: Any) -> Any:
    """Score one logged answer with the current scorer (the answer is the final message, as in a run)."""
    from inspect_ai.scorer import Score

    text = s.output.completion if s.output else ""
    if task == "phase_association":
        pred = tasks.last_json(text)
        res = tasks.score_phase_association(pred, {r["id"]: r["target"] for r in data.phase_association()}[str(s.id)])
    elif task == "phase_picking":
        pred = tasks.picks_in_window(text, s.metadata)
        res = tasks.score_picks(pred, {r["file_name"]: r for r in data.phase_picking()[1]}[s.metadata["file_name"]])
    else:
        pred = tasks.parse_verdict(text)
        res = tasks.score_verdict(pred, {r["event_uid"]: r for r in data.event_verification()[1]}[str(s.id)])
    return Score(value=res["score"], answer=json.dumps(pred)[:500] if pred else None, metadata=res)


def base_of_log(name: str) -> str:
    """The task function behind a logged task name (``agentseismo_phase_picking_open`` -> ``phase_picking``)."""
    short = name.split("/")[-1].removeprefix("agentseismo_")
    return next((t for t in TASKS if short == t or short.startswith(t + "_")), short)


def rescore(run_dir: Path) -> Path:
    """Rescore every answer of a run with the current scorers and baselines; the previous
    results.jsonl and summary.csv are kept once, with a .before-rescore suffix."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    from repere_suites.dvv.bench.run import load_api_profiles

    run_dir = Path(run_dir)
    run_json = run_dir / "run.json"
    run: dict[str, Any] = json.loads(run_json.read_text()) if run_json.is_file() else {
        "schema": RESULT_SCHEMA, "suite": "agentseismo", "run_id": run_dir.name, "datasets": data.PINS,
        "models": {}, "harness": {}, "limit": None, "config": {"tasks": {}},
        "note": "run made before the AgentSeismo runner; run.json rebuilt from its logs"}
    by_id = {p["hf_id"]: n for n, p in serve.load_profiles().items()}
    by_id.update({p["inspect_id"]: n for n, p in load_api_profiles().items()})
    by_id.update({e["hf_id"]: n for n, e in (run.get("models") or {}).items() if e.get("hf_id")})
    rows: list[dict[str, Any]] = []
    run["limit"] = None  # recomputed from the logs: set only when questions were left out
    for f in sorted(list_eval_logs(str(run_dir / "logs")), key=lambda f: f.name):
        lg = read_eval_log(f)
        if lg.status == "cancelled":  # stopped by hand part way: not a result for the task
            print(f"[rescore] skipped {Path(f.name).name}: stopped before it finished", flush=True)
            continue
        base = base_of_log(lg.eval.task)
        args = dict(lg.eval.task_args or {})
        cfg_tasks = run["config"]["tasks"]
        # the config entry this log ran (a variant such as phase_picking_tools), matched by task and arguments
        task = next((n for n in cfg_tasks if base_task(n, cfg_tasks) == base
                     and {k: v for k, v in task_args(n, cfg_tasks).items() if v is not None}
                     == {k: v for k, v in args.items() if k in task_args(n, cfg_tasks) and v is not None}),
                    base)
        model = by_id.get(lg.eval.model.removeprefix("openai-api/local/"), by_id.get(lg.eval.model, lg.eval.model))
        cfg_tasks.setdefault(task, args or None)
        run["models"].setdefault(model, {"hf_id": lg.eval.model, "skipped_tasks": {}})
        lim = lg.eval.config.limit if lg.eval.config else None
        if isinstance(lim, int) and lg.eval.dataset.samples and lim < lg.eval.dataset.samples:
            run["limit"] = lim  # the run left questions out
        for smp in lg.samples or []:
            smp.scores = {"rescored": _rescore_sample(base, smp)}
        new = rows_from_log(lg, model=model, task=task, base=base)
        if base == "phase_picking":
            ev = {_pick_id(r): r for r in data.phase_picking()[1]}
            for r in new:
                r["cluster"] = ev[r["sample_id"]]["source_event_id"]
        rows = [r for r in rows if (r["model"], r["task"]) != (model, task)] + new  # a later log replaces an earlier one
    for name in ("results.jsonl", "summary.csv"):
        keep = run_dir / f"{name}.before-rescore"
        if (run_dir / name).is_file() and not keep.exists():  # the first rescore keeps the original
            (run_dir / name).replace(keep)
    run["rescored_at"] = _now()
    write_outputs(run_dir, run, rows)
    print(f"[rescore] {len(rows)} answers in {run_dir}", flush=True)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--rescore", type=Path, metavar="RUN_DIR", help="rescore a finished run from its logs and stop")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--limit", type=int, help="first N questions of each task only (a quick check)")
    ap.add_argument("--epochs", type=int, help="repeats of each question (overrides the experiment file)")
    ap.add_argument("--allow-paid", action="store_true", help="allow hosted models, which are billed per token")
    a = ap.parse_args(argv)
    if a.rescore:
        rescore(a.rescore)
        return 0
    if not a.config:
        ap.error("give an experiment file, or --rescore RUN_DIR")
    cfg = load_config(a.config)
    if a.epochs:
        cfg["epochs"] = a.epochs
    run_experiment(cfg, models=a.models, limit=a.limit, allow_paid=a.allow_paid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
