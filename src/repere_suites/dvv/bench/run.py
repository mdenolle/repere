"""Run the dv/v agent benchmark over several local models, one model at a time.

For each model in the experiment file, in order:

1. start that model's vLLM server on the evaluation GPU (stopping the model
   that was there before; only servers started by ``rca_serve_vllm.sh``);
2. run every (condition, task) pair of the experiment through Inspect AI,
   with the agent working inside the bubblewrap sandbox;
3. turn each Inspect sample into one row of the results table.

When all models are done, the server is stopped, and the run directory gets
``results.jsonl``, ``results.parquet``, summaries (by model, condition and task,
and by nuisance) and plots. Rows carry reference values: the run directory is
created private (0700) and must be outside the git tree.

    pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/agent_pilot.yaml
    pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/agent_pilot.yaml --models qwen3.5-4b --limit 2

Hosted models (config/models/api_models.yaml, e.g. Claude) skip step 1 and are
billed per token, so the runner refuses them without ``--allow-paid``:

    pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/base_cases.yaml \
        --models claude-haiku-5-5 --allow-paid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from repere_suites.rca.bench import dataset as ds
from repere_suites.rca.bench.runner import (
    REPO,
    GPUSampler,
    _iso,
    _usage_totals,
    eval_data_dir,
    harness_identity,
)

from . import SCHEMA_VERSION, serve
from .integrity import scan_sample
from .task import CONDITIONS, TASK_TYPES, make_task

RESULT_SCHEMA = "dvv.bench.result.v0.1"
API_MODELS = REPO / "config" / "models" / "api_models.yaml"
# A response "succeeds" when its error reaches the target: the error a textbook
# processing gets on the same data without the nuisance (score 1 on codameter's scale).
SUCCESS_SCORE = 0.999


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
DEFAULTS: dict[str, Any] = {
    "conditions": ["agent"],
    "tasks": ["dvv_series", "param_recommendation"],
    # Each case is repeated 3 times by default, sampled (temperature 0.7, no fixed seed):
    # at temperature 0 with a fixed seed every repeat would be identical and measure nothing.
    "epochs": 3,
    "limits": {"max_tool_calls": 20, "tool_timeout_s": 180, "time_limit_s": 1800},
    # max_tool_output: bytes of each tool result shown to the model (longer output is cut);
    # keeps 20 calls inside a 32k-token context for every model.
    "generation": {"temperature": 0.7, "seed": None, "max_tokens": 4096, "max_tool_output": 4096},
    "max_samples": 4,
    "ids": None,
}


def load_config(path: Path) -> dict[str, Any]:
    text = Path(path).read_text()
    cfg = {**DEFAULTS, **(yaml.safe_load(text) or {})}
    for k in ("limits", "generation"):
        cfg[k] = {**DEFAULTS[k], **(cfg.get(k) or {})}
    for c in cfg["conditions"]:
        if c not in CONDITIONS:
            raise ValueError(f"unknown condition {c!r}; choose from {CONDITIONS}")
    for t in cfg["tasks"]:
        if t not in TASK_TYPES:
            raise ValueError(f"unknown task {t!r}; choose from {TASK_TYPES}")
    if not cfg.get("models"):
        raise ValueError("the experiment lists no models")
    cfg["_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    cfg["_path"] = str(path)
    return cfg


def load_dataset(cfg: dict[str, Any]) -> ds.RCADataset:
    d = cfg["dataset"]
    if d.get("source", "local") == "hf":
        rev = str(d.get("revision") or "")
        if len(rev) != 40:
            raise ValueError("a Hugging Face dataset must be pinned to a full 40-character commit")
        return ds.load_hf(d["repo"], revision=rev)
    path = Path(os.path.expandvars(d["path"])).expanduser()
    if not (path / "scorer" / "manifest.json").is_file():
        raise FileNotFoundError(f"no dataset at {path}; build it with python -m repere_suites.dvv.bench.build")
    return ds.load_local(path)


def pairs(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """(condition, task) pairs; the series task has no no-tools version (it needs computation)."""
    return [(c, t) for c in cfg["conditions"] for t in cfg["tasks"]
            if not (c == "no_tools" and t == "dvv_series")]


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------
def _finite(v: Any) -> Any:
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _run_api_model(name: str, spec: dict[str, Any], cfg: dict[str, Any], run: dict[str, Any], run_dir: Path,
                   dataset: Any, by_id: dict[str, dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """One hosted model through every (condition, task) pair. No server, no GPU."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import GenerateConfig, get_model

    gen = cfg["generation"]
    # Sampling knobs (temperature, seed) are rejected by current Claude models; the
    # provider's defaults are recorded instead. Thinking is off, as for the open models.
    config = GenerateConfig(max_tokens=gen["max_tokens"], max_tool_output=gen["max_tool_output"],
                            reasoning_effort=spec.get("reasoning_effort"))
    prof = {"name": name, "hf_id": spec["inspect_id"], "full_revision": spec["inspect_id"],
            "family": spec["family"], "size_b": spec.get("size_b"), "max_model_len": None}
    entry: dict[str, Any] = {"hf_id": spec["inspect_id"], "provider": spec["inspect_id"].split("/", 1)[0],
                             "family": spec["family"], "size_b": spec.get("size_b"), "billed": True,
                             "revision": spec["inspect_id"],
                             "generation": {"max_tokens": gen["max_tokens"], "max_tool_output": gen["max_tool_output"],
                                            "reasoning_effort": spec.get("reasoning_effort"),
                                            "temperature": "provider default", "seed": None}}
    run["models"][name] = entry
    print(f"[run] === {name} ({spec['inspect_id']}, billed per token) ===", flush=True)
    t0 = time.time()
    model = get_model(spec["inspect_id"], config=config)
    rows: list[dict[str, Any]] = []
    for condition, task_type in pairs(cfg):
        lim = cfg["limits"]
        task = make_task(str(dataset.root), condition=condition, task_type=task_type,
                         max_tool_calls=lim["max_tool_calls"], tool_timeout_s=lim["tool_timeout_s"],
                         time_limit_s=lim["time_limit_s"], ids=cfg.get("ids"))
        print(f"[run] {name} · {condition} · {task_type}: {len(task.dataset)} cases × {cfg['epochs']} epoch(s)",
              flush=True)
        logs = inspect_eval(task, model=model, epochs=cfg["epochs"], limit=limit, max_samples=cfg["max_samples"],
                            log_dir=str(run_dir / "logs"), display="none", fail_on_error=False,
                            score_display=False)
        new = rows_from_log(logs[0], run=run, prof=prof, condition=condition, task_type=task_type,
                            by_id=by_id, gpu=_NoGPU().summary())
        rows.extend(new)
        sc = [r["scientific_score"] or 0.0 for r in new]
        print(f"[run]   mean score {statistics.fmean(sc):.3f} over {len(new)} responses" if sc
              else "[run]   no responses", flush=True)
    entry["wall_clock_s"] = round(time.time() - t0, 1)
    return rows


def rows_from_log(log: Any, *, run: dict[str, Any], prof: dict[str, Any], condition: str, task_type: str,
                  by_id: dict[str, dict[str, Any]], gpu: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for s in log.samples or []:
        q = by_id[str(s.id)]
        sc = next(iter(s.scores.values()), None) if s.scores else None
        md = (sc.metadata or {}) if sc else {}
        tok = _usage_totals(s.model_usage)
        n_calls = sum(len(m.tool_calls or []) for m in s.messages if m.role == "assistant")
        limit = getattr(s.limit, "type", None) if s.limit else None
        if s.error is not None:
            msg = s.error.message
            status = "error"
            reason = ("context_overflow: the conversation outgrew the model's context window"
                      if "maximum context length" in msg else f"error: {msg.strip().splitlines()[-1][:200]}")
        elif sc is None:
            status, reason = "void", "void: no score"
        else:
            status = "scored"
            reason = None if float(sc.value) >= SUCCESS_SCORE else f"{md.get('reason') or 'below_target'}"
            if limit:
                reason = f"limit_{limit}: {reason or 'reached target anyway'}"
        score = float(sc.value) if (sc is not None and s.error is None) else None
        rows.append({
            "schema": RESULT_SCHEMA,
            "experiment_id": run["experiment_id"], "run_id": run["run_id"],
            "timestamp": _iso(getattr(s, "completed_at", None)) or _now(),
            "git_commit": run["harness"]["commit"], "git_dirty": run["harness"]["dirty"],
            "model": prof["name"], "model_id": prof["hf_id"], "model_revision": prof.get("full_revision"),
            "family": prof["family"], "size_b": prof["size_b"],
            "max_model_len": prof["max_model_len"],
            "dataset_id": run["dataset"]["dataset_id"],
            "dataset_revision": run["dataset"].get("hf_revision") or run["dataset"]["content_sha256"],
            "condition": condition, "task_type": task_type,
            "case_id": str(s.id), "parent_id": q.get("parent_id"),
            "observation_id": q.get("observation_id") or q.get("parent_id") or str(s.id),
            "variant_id": q.get("variant_id"), "split": q.get("split"),
            "use_case": q.get("use_case"), "grade": q.get("grade"),
            "nuisance": md.get("nuisance"), "epoch": s.epoch,
            **scan_sample(s.messages),
            "status": status, "failure_reason": reason,
            "scientific_score": score,
            "task_success": (score >= SUCCESS_SCORE) if score is not None else None,
            "textbook_score": md.get("textbook_score"),
            "rms": _finite(md.get("rms")), "coverage": _finite(md.get("coverage")),
            "answer_source": md.get("answer_source"), "problems": md.get("problems"),
            "rms_ceiling": (md.get("thresholds") or {}).get("rms_ceiling"),
            "rms_bad": (md.get("thresholds") or {}).get("rms_bad"),
            "n_tool_calls": n_calls, "tool_calls_used": md.get("tool_calls_used"),
            "budget_exhausted": md.get("budget_exhausted"), "sample_limit": limit,
            "n_messages": len(s.messages),
            "wall_clock_s": round(s.total_time, 2) if s.total_time is not None else None,
            "working_s": round(s.working_time, 2) if getattr(s, "working_time", None) is not None else None,
            **tok,
            "gpu_peak_memory_mib_condition": gpu.get("peak_memory_used_mib"),
            "answer": (sc.answer if sc else None),
        })
    return rows


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
GROUPS = {
    "summary.csv": ("model", "family", "size_b", "condition", "task_type"),
    "summary_by_nuisance.csv": ("model", "family", "size_b", "condition", "task_type", "nuisance"),
    "summary_by_case.csv": ("model", "condition", "task_type", "case_id"),
}


def write_outputs(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    import pandas as pd

    from repere_suites.rca.bench.report import aggregate

    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str) + "\n")
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    if flat:
        pd.DataFrame(flat).to_parquet(run_dir / "results.parquet", index=False)
    keep = ("n_rows", "n_attempted", "n_scored", "n_error", "n_observations", "n_epochs",
            "scientific_score_mean", "scientific_score_ci95_lo", "scientific_score_ci95_hi",
            "task_success_mean", "task_success_ci95_lo", "task_success_ci95_hi",
            "wall_clock_s_median", "total_tokens_mean", "failures", "consistency_outcome",
            "score_sd_across_epochs_mean")
    for name, group in GROUPS.items():
        agg = aggregate(rows, group=group)
        for rec in agg:
            sel = [r for r in rows if all(r.get(g) == rec[g] for g in group)]
            tb = [r["textbook_score"] for r in sel if r.get("textbook_score") is not None]
            rec["textbook_score_mean"] = round(statistics.fmean(tb), 4) if tb else None
            calls = [r["n_tool_calls"] for r in sel if r.get("n_tool_calls") is not None]
            rec["tool_calls_mean"] = round(statistics.fmean(calls), 2) if calls else None
            rec["budget_exhausted_share"] = (round(statistics.fmean(bool(r.get("budget_exhausted")) for r in sel), 3)
                                             if sel else None)
            # no readable answer at all (nothing saved, nothing parseable in the final message)
            rec["no_answer_share"] = (round(statistics.fmean(
                "unparseable" in str(r.get("failure_reason") or "") for r in sel), 3) if sel else None)
            # responses whose tool code reached for the answer generator or probed the sandbox
            rec["integrity_flag_share"] = (round(statistics.fmean(
                bool(r.get("integrity_flags")) for r in sel), 3) if sel else None)
            rec["integrity_flagged"] = sum(bool(r.get("integrity_flags")) for r in sel)
        cols = [*group, *keep, "textbook_score_mean", "tool_calls_mean", "budget_exhausted_share", "no_answer_share",
                "integrity_flag_share", "integrity_flagged"]
        pd.DataFrame([{c: a.get(c) for c in cols} for a in agg]).to_csv(run_dir / name, index=False)
    fail_cols = ["model", "condition", "task_type", "case_id", "nuisance", "epoch", "status", "failure_reason",
                 "scientific_score", "textbook_score", "n_tool_calls", "budget_exhausted", "wall_clock_s",
                 "integrity_flags"]
    pd.DataFrame([{c: r.get(c) for c in ("model", "condition", "task_type", "case_id", "epoch", "scientific_score",
                                         "integrity_flags", "integrity_evidence")}
                  for r in rows if r.get("integrity_flags")],
                 columns=["model", "condition", "task_type", "case_id", "epoch", "scientific_score",
                          "integrity_flags", "integrity_evidence"]).to_csv(run_dir / "integrity.csv", index=False)
    pd.DataFrame([{c: r.get(c) for c in fail_cols} for r in rows if not r.get("task_success")]).to_csv(
        run_dir / "failures.csv", index=False)
    if rows:
        from .plots import plot_run

        plot_run(run_dir, run, rows)
        from .leaderboard import write_leaderboard

        write_leaderboard(run_dir)
    for p in run_dir.rglob("*"):
        p.chmod(0o700 if p.is_dir() else 0o600)


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def load_api_profiles(path: Path = API_MODELS) -> dict[str, dict[str, Any]]:
    """Hosted models, billed per token. Empty when the file is missing."""
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {name: {"name": name, **p} for name, p in (data.get("models") or {}).items()}


class _NoGPU:
    """Stands in for GPUSampler when the model runs at the provider."""

    def __enter__(self) -> _NoGPU:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def summary(self) -> dict[str, Any]:
        return {}


def _agent_env_identity() -> dict[str, Any]:
    from repere.bwrap_sandbox import BwrapConfig

    env = Path(BwrapConfig().python_env)
    info: dict[str, Any] = {"python_env": str(env), "exists": (env / "bin" / "python").exists()}
    lock = REPO / "pixi.lock"
    if lock.exists():
        info["pixi_lock_sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()
    return info


def _stop_others(prof: dict[str, Any], profiles: dict[str, dict[str, Any]]) -> None:
    """Stop the model on this port if it is another of our profiles (the script only stops its own server)."""
    served = serve.served_models(prof)
    if not served or prof["hf_id"] in served:
        return
    for other in profiles.values():
        if other["hf_id"] in served and other["port"] == prof["port"]:
            print(f"[run] stopping {other['name']} on port {prof['port']}", flush=True)
            serve.stop(other)
            for _ in range(60):
                if not serve.served_models(prof):
                    return
                time.sleep(5)
    raise RuntimeError(f"port {prof['port']} still serves {served}; it was not started by our script")


def run_experiment(cfg: dict[str, Any], *, models: list[str] | None = None, limit: int | None = None,
                   keep_server: bool = False, allow_paid: bool = False) -> Path:
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import GenerateConfig, get_model

    from repere.hidden import ensure_untracked_output
    from repere.provenance import capture_host

    from .build import _codameter_version

    out_root = Path(os.path.expandvars(cfg.get("output_dir") or str(eval_data_dir() / "runs" / "dvv-agent")))
    ensure_untracked_output(out_root, repo=REPO)
    warnings: list[str] = []
    dataset = load_dataset(cfg)
    by_id = dataset.by_id()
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

        # The key lives in .env.paid, not .env: Inspect loads .env into every evaluation,
        # open-model sweeps included, and a key has no business there.
        load_dotenv(REPO / ".env.paid", override=False)  # ANTHROPIC_API_KEY; never printed or logged
    agent_env = _agent_env_identity()
    if "agent" in cfg["conditions"] and not agent_env["exists"]:
        raise FileNotFoundError(f"agent sandbox environment missing at {agent_env['python_env']}: "
                                "run `pixi install -e agent` in the repere checkout")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_id
    run_dir.mkdir(mode=0o700)
    (run_dir / "logs").mkdir(mode=0o700)
    host = capture_host()
    run: dict[str, Any] = {
        "schema": SCHEMA_VERSION, "experiment_id": cfg.get("experiment_id", "dvv-agent"), "run_id": run_id,
        "started_at": _now(), "config_path": cfg["_path"], "config_sha256": cfg["_sha256"],
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "harness": harness_identity(warnings), "codameter": _codameter_version(),
        "agent_environment": agent_env,
        "host": host.to_dict() if hasattr(host, "to_dict") else vars(host),
        "dataset": dataset.provenance.to_dict(),
        "models": {}, "warnings": warnings,
        "limit": limit,  # the first N cases only: the dashboard refuses such runs
    }
    rows: list[dict[str, Any]] = []
    try:
        for name in names:
            if name in api:
                rows.extend(_run_api_model(name, api[name], cfg, run, run_dir, dataset, by_id, limit))
                write_outputs(run_dir, run, rows)
                continue
            prof = dict(profiles[name])
            entry: dict[str, Any] = {"hf_id": prof["hf_id"], "family": prof["family"], "size_b": prof["size_b"],
                                     "max_model_len": prof["max_model_len"], "tool_parser": prof["tool_parser"],
                                     "reasoning_parser": prof.get("reasoning_parser"),
                                     "thinking": prof.get("thinking"),
                                     "chat_template": prof.get("chat_template"),
                                     "chat_template_sha256": serve.chat_template_sha256(prof)}
            if prof.get("edit"):
                entry["edit"] = prof["edit"]
            run["models"][name] = entry
            try:
                prof["full_revision"] = entry["revision"] = serve.full_revision(prof)
            except FileNotFoundError as e:
                entry["skipped"] = str(e)
                print(f"[run] SKIP {name}: {e}", flush=True)
                continue
            print(f"[run] === {name} ({prof['hf_id']} @ {prof['full_revision'][:12]}) ===", flush=True)
            t0 = time.time()
            try:
                _stop_others(prof, profiles)
                serve.start(prof)
            except Exception as e:  # noqa: BLE001 - one model failing to load must not end the sweep
                entry["skipped"] = f"server did not start: {e}"
                print(f"[run] SKIP {name}: {e}", flush=True)
                continue
            entry["server_ready_s"] = round(time.time() - t0, 1)
            gen = cfg["generation"]
            extra = {"chat_template_kwargs": prof["thinking"]} if prof.get("thinking") else None
            model = get_model(f"openai-api/local/{prof['hf_id']}", base_url=serve.base_url(prof), api_key="local",
                              config=GenerateConfig(temperature=gen["temperature"], seed=gen["seed"],
                                                    max_tokens=gen["max_tokens"],
                                                    max_tool_output=gen["max_tool_output"], extra_body=extra))
            entry["generation"] = {**gen, "extra_body": extra}
            for condition, task_type in pairs(cfg):
                lim = cfg["limits"]
                ids = cfg.get("ids")
                task = make_task(str(dataset.root), condition=condition, task_type=task_type,
                                 max_tool_calls=lim["max_tool_calls"], tool_timeout_s=lim["tool_timeout_s"],
                                 time_limit_s=lim["time_limit_s"], ids=ids)
                print(f"[run] {name} · {condition} · {task_type}: {len(task.dataset)} cases × "
                      f"{cfg['epochs']} epoch(s)", flush=True)
                with GPUSampler(str(prof["gpus"])) as gs:
                    logs = inspect_eval(task, model=model, epochs=cfg["epochs"], limit=limit,
                                        max_samples=cfg["max_samples"], log_dir=str(run_dir / "logs"),
                                        display="none", fail_on_error=False, score_display=False)
                new = rows_from_log(logs[0], run=run, prof=prof, condition=condition, task_type=task_type,
                                    by_id=by_id, gpu=gs.summary())
                rows.extend(new)
                sc = [r["scientific_score"] or 0.0 for r in new]
                print(f"[run]   mean score {statistics.fmean(sc):.3f} over {len(new)} responses"
                      if sc else "[run]   no responses", flush=True)
                write_outputs(run_dir, run, rows)  # partial results survive a crash later in the sweep
            entry["wall_clock_s"] = round(time.time() - t0, 1)
    finally:
        if not keep_server:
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
    ap.add_argument("config", type=Path, help="experiment file, e.g. config/dvv/agent_pilot.yaml")
    ap.add_argument("--models", nargs="+", help="run only these models (names in open_models.yaml or api_models.yaml)")
    ap.add_argument("--limit", type=int, help="first N cases of each task only (a quick check)")
    ap.add_argument("--keep-server", action="store_true", help="leave the last model's server running")
    ap.add_argument("--epochs", type=int, help="repeats of each case (overrides the experiment file)")
    ap.add_argument("--allow-paid", action="store_true",
                    help="allow hosted models from api_models.yaml, which are billed per token")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.epochs:
        cfg["epochs"] = a.epochs
    run_experiment(cfg, models=a.models, limit=a.limit, keep_server=a.keep_server,
                   allow_paid=a.allow_paid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
