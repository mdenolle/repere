"""Run the AgentSeismo tasks over several local models, one model at a time.

The same procedure as the dv/v sweep (``repere_suites.dvv.bench.run``): each model
is served in turn on the evaluation GPU, answers every task of the experiment
file, and its server is stopped before the next one starts. Text-only models
(``images: 0`` in open_models.yaml) skip the image tasks; the run records why.

The run directory gets ``run.json`` (provenance), ``results.jsonl`` (one row per
question and repeat) and ``summary.csv`` (one row per model and task, with a
95 % interval and the task's skill score: 0 = no better than a trivial answer,
1 = every answer right). Rows carry reference answers: the directory is created
private (0700) under $REPERE_EVAL_DATA_DIR, outside the git tree.

    pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/catalog_pilot.yaml
    pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/catalog_pilot.yaml \
        --models qwen3.5-9b --limit 5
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

from . import data, tasks

RESULT_SCHEMA = "agentseismo.result.v0.1"
IMAGE_TASKS = {"phase_picking", "event_verification"}
TASKS: dict[str, Callable[..., Any]] = {"phase_association": tasks.phase_association,
                                        "phase_picking": tasks.phase_picking,
                                        "event_verification": tasks.event_verification}
DEFAULTS: dict[str, Any] = {"epochs": 3, "max_samples": 8,
                            "generation": {"temperature": 0.7, "seed": None, "max_tokens": 4096}}
N_BOOT = 2000


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_config(path: Path) -> dict[str, Any]:
    text = Path(path).read_text()
    cfg = {**DEFAULTS, **(yaml.safe_load(text) or {})}
    cfg["generation"] = {**DEFAULTS["generation"], **(cfg.get("generation") or {})}
    if cfg.get("suite") != "agentseismo":
        raise ValueError(f"{path}: not an AgentSeismo experiment (suite: agentseismo)")
    unknown = [t for t in cfg.get("tasks") or {} if t not in TASKS]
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
def fixed_pick_baseline(window_length_samples: int | None) -> dict[str, Any]:
    """Score of the best single fixed pick: the median true P and S sample over the questions.
    A model that cannot read the image can at best learn where arrivals usually sit."""
    _, rows = data.phase_picking()
    rows = [r for r in rows if not window_length_samples or r["window_length_samples"] == window_length_samples]
    p = round(statistics.median(r["p_arrival_sample"] for r in rows))
    s = round(statistics.median(r["s_arrival_sample"] for r in rows))
    score = statistics.fmean(tasks.score_picks({"p_sample": p, "s_sample": s}, r)["score"] for r in rows)
    return {"kind": "same pick every time", "p_sample": p, "s_sample": s, "score": round(score, 4)}


def raw_metric(task: str, qs: list[dict[str, Any]]) -> float:
    """The task's headline number over per-question means (repeats averaged first)."""
    if task == "event_verification":  # balanced accuracy
        by: dict[str, list[float]] = {}
        for q in qs:
            by.setdefault(q["label"], []).append(q["value"])
        return statistics.fmean(statistics.fmean(v) for v in by.values())
    return statistics.fmean(q["value"] for q in qs)


def skill(task: str, raw: float, baseline: float) -> float:
    return max(0.0, (raw - baseline) / (1.0 - baseline)) if baseline < 1 else 0.0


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
def rows_from_log(log: Any, *, model: str, task: str) -> list[dict[str, Any]]:
    out = []
    for s in log.samples or []:
        sc = next(iter((s.scores or {}).values()), None)
        md = (sc.metadata if sc else None) or {}
        use = list((s.model_usage or {}).values())
        out.append({
            "schema": RESULT_SCHEMA, "model": model, "task": task, "sample_id": str(s.id), "epoch": s.epoch,
            "score": float(sc.value) if sc is not None else 0.0,
            "cluster": str((s.metadata or {}).get("source_event_id") or s.id),
            "label": str(md.get("expert_label")) if task == "event_verification" else None,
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
            "error": str(s.error.message)[:300] if s.error else None, "scorer": md,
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


def summarize(rows: list[dict[str, Any]], baselines: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for (model, task) in sorted({(r["model"], r["task"]) for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["task"] == task]
        per_q: dict[str, dict[str, Any]] = {}
        for r in rs:
            q = per_q.setdefault(r["sample_id"], {"cluster": r["cluster"], "label": r["label"], "v": []})
            q["v"].append(r["score"])
        qs = [{**q, "value": statistics.fmean(q["v"])} for q in per_q.values()]
        b = baselines.get(task, 0.0)
        raw = raw_metric(task, qs)
        lo, hi = interval(task, qs, b)
        epochs = max(len(q["v"]) for q in qs)
        walls = [r["wall_clock_s"] for r in rs if r.get("wall_clock_s") is not None]
        out.append({"model": model, "task": task, "n_questions": len(qs), "n_clusters": len({q["cluster"] for q in qs}),
                    "epochs": epochs, "raw": round(raw, 4), "baseline": b, "skill": round(skill(task, raw, b), 4),
                    "skill_lo": round(lo, 4), "skill_hi": round(hi, 4),
                    "success": round(statistics.fmean(r["score"] >= 0.999 for r in rs), 4),
                    "agreement": round(statistics.fmean(len(set(q["v"])) == 1 for q in qs), 4) if epochs > 1 else None,
                    "answered": round(statistics.fmean(bool(r.get("answered", True)) for r in rs), 4),
                    "input_tokens_mean": round(statistics.fmean(r["input_tokens"] for r in rs), 1),
                    "output_tokens_mean": round(statistics.fmean(r["output_tokens"] for r in rs), 1),
                    "input_tokens_median": statistics.median(r["input_tokens"] for r in rs),
                    "output_tokens_median": statistics.median(r["output_tokens"] for r in rs),
                    "usd_per_answer": _usd(model, rs),
                    "wall_clock_s_median": round(statistics.median(walls), 2) if walls else None,
                    "answer_time_h": round(sum(walls) / 3600, 4) if walls else None,
                    "errors": sum(1 for r in rs if r["error"])})
    return out


def write_outputs(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    (run_dir / "run.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    with open(run_dir / "results.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    summ = summarize(rows, {t: b["score"] for t, b in run["baselines"].items()}) if rows else []
    if summ:
        with open(run_dir / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summ[0]))
            w.writeheader()
            w.writerows(summ)


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------
def _evaluate(name: str, model: Any, todo: list[str], cfg: dict[str, Any], run_dir: Path, limit: int | None,
              entry: dict[str, Any], rows: list[dict[str, Any]], run: dict[str, Any], gpus: str | None) -> None:
    from inspect_ai import eval as inspect_eval

    from repere_suites.dvv.bench.run import _NoGPU

    for t in todo:
        task = TASKS[t](**(cfg["tasks"][t] or {}))
        print(f"[run] {name} · {t}: {len(task.dataset)} questions × {cfg['epochs']} repeat(s)", flush=True)
        with (GPUSampler(gpus) if gpus else _NoGPU()) as gs:
            logs = inspect_eval(task, model=model, epochs=cfg["epochs"], limit=limit,
                                max_samples=cfg["max_samples"], log_dir=str(run_dir / "logs"),
                                display="none", fail_on_error=False, score_display=False)
        entry.setdefault("gpu", {})[t] = gs.summary()
        new = rows_from_log(logs[0], model=name, task=t)
        rows.extend(new)
        print(f"[run]   mean score {statistics.fmean(r['score'] for r in new):.3f} over {len(new)} answers"
              if new else "[run]   no answers", flush=True)
        write_outputs(run_dir, run, rows)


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
    baselines: dict[str, dict[str, Any]] = {"phase_association": {"kind": "none", "score": 0.0},
                                            "event_verification": {"kind": "same verdict every time", "score": 0.5}}
    if "phase_picking" in task_cfg:
        baselines["phase_picking"] = fixed_pick_baseline((task_cfg["phase_picking"] or {}).get("window_length_samples"))
    run: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "suite": "agentseismo", "category": cfg.get("category"),
        "experiment_id": cfg.get("experiment_id", "agentseismo"), "run_id": run_id, "started_at": _now(),
        "config_path": cfg["_path"], "config_sha256": cfg["_sha256"],
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "harness": harness_identity(warnings), "datasets": data.PINS, "baselines": baselines,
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
                    max_tokens=gen["max_tokens"], reasoning_effort=spec.get("reasoning_effort"),
                    cache_prompt=False))  # one call per question: a cache write would only add cost
                _evaluate(name, model, list(task_cfg), cfg, run_dir, limit, entry, rows, run, None)
                entry["wall_clock_s"] = round(time.time() - t0, 1)
                continue
            prof = dict(profiles[name])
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
                if t in IMAGE_TASKS and not prof.get("images"):
                    entry["skipped_tasks"][t] = "text-only model: the task needs images"
                else:
                    todo.append(t)
            print(f"[run] === {name} ({prof['hf_id']} @ {prof['full_revision'][:12]}): {todo} ===", flush=True)
            t0 = time.time()
            try:
                _stop_others(prof, profiles)
                serve.start(prof)
            except Exception as e:  # noqa: BLE001 - one model failing to load must not end the sweep
                entry["skipped"] = f"server did not start: {e}"
                print(f"[run] SKIP {name}: {e}", flush=True)
                continue
            entry["server_ready_s"] = round(time.time() - t0, 1)
            extra = {"chat_template_kwargs": prof["thinking"]} if prof.get("thinking") else None
            model = get_model(f"openai-api/local/{prof['hf_id']}", base_url=serve.base_url(prof), api_key="local",
                              config=GenerateConfig(temperature=gen["temperature"], seed=gen["seed"],
                                                    max_tokens=gen["max_tokens"], extra_body=extra))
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--limit", type=int, help="first N questions of each task only (a quick check)")
    ap.add_argument("--epochs", type=int, help="repeats of each question (overrides the experiment file)")
    ap.add_argument("--allow-paid", action="store_true", help="allow hosted models, which are billed per token")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.epochs:
        cfg["epochs"] = a.epochs
    run_experiment(cfg, models=a.models, limit=a.limit, allow_paid=a.allow_paid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
