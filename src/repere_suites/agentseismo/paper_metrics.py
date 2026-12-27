"""The AgentSeismo paper's metrics for a finished run, next to Repère's own scores.

    pixi run -e rca python -m repere_suites.agentseismo.paper_metrics $REPERE_EVAL_DATA_DIR/runs/agentseismo/<run>

writes ``paper_metrics.csv`` in the run directory: one row per model, task and metric. The ``scorer``
column says whose code computed it:

* ``agentseismo``: event verification, with AgentSeismo's own answer parser and metrics
  (training/event_verifier/verifier), read at run time from the private checkout (upstream.py). Only runs
  that used AgentSeismo's prompts: their parser reads their answer format;
* ``repere-from-card``: phase picking (P and S mean absolute error, ms) and phase association (exact match
  per parameter and overall). At AgentSeismo commit a713a4f the ``evaluate.py`` of both tasks is a stub, so
  Repère follows the dataset card. Replace these with their code once it exists.

Metrics are computed per repeat, then averaged. Picking errors cover answers with a pick; ``missing``
counts the others.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import data, tasks, upstream

FIELDS = ("model", "task", "metric", "value", "n_questions", "epochs", "scorer")


def verification(answers: list[tuple[str, int, str]], labels: dict[str, str]) -> dict[str, float]:
    """``answers``: (event id, repeat, model text); ``labels``: event id -> AgentSeismo's canonical label."""
    m = upstream.verifier_metrics()
    by_epoch: dict[int, Any] = {}
    for uid, epoch, text in answers:
        m.update_confusion(by_epoch.setdefault(epoch, m.empty_confusion()), labels[uid], upstream.verifier_label(text))
    per = [m.summarize(c) for c in by_epoch.values()]
    keys = ("accuracy", "binary_accuracy", "precision", "recall", "f1", "invalid_pred")
    return {k: statistics.fmean(p[k] for p in per) for k in keys}


def picking(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for ph in ("p", "s"):
        by: dict[int, list[float]] = defaultdict(list)
        missing = 0
        for r in rows:
            e = (r.get("scorer") or {}).get(f"{ph}_error_s")
            if e is None:
                missing += 1
            else:
                by[r["epoch"]].append(abs(e) * 1000)
        if by:
            out[f"{ph}_mae_ms"] = statistics.fmean(statistics.fmean(v) for v in by.values())
        out[f"{ph}_missing"] = missing / len(rows)
    return out


def association(rows: list[dict[str, Any]], n_keys: dict[str, list[str]]) -> dict[str, float]:
    """Exact match over the reported settings, pooled over regions; a failed answer misses all of them."""
    hits: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        per = (r.get("scorer") or {}).get("per_key") or {}
        for k in n_keys[r["sample_id"]]:
            hits[k].append(bool(per.get(k)))
    every = [h for v in hits.values() for h in v]
    return {"exact_match": statistics.fmean(every), **{f"exact_match_{k}": statistics.fmean(v) for k, v in hits.items()}}


def compute(run_dir: Path) -> list[dict[str, Any]]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    from .run import base_of_log

    rows = [json.loads(line) for line in open(run_dir / "results.jsonl")]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["model"], r["task"]].append(r)
    out: list[dict[str, Any]] = []

    def add(model: str, task: str, rs: list[Any], vals: dict[str, float], epochs: int, n: int, scorer: str) -> None:
        out.extend({"model": model, "task": task, "metric": k, "value": round(v, 4), "n_questions": n,
                    "epochs": epochs, "scorer": scorer} for k, v in vals.items())

    keys = None
    for (model, task), rs in sorted(groups.items()):
        base = rs[0].get("base_task") or task
        n, ep = len({r["sample_id"] for r in rs}), len({r["epoch"] for r in rs})
        if base == "phase_picking":
            add(model, task, rs, picking(rs), ep, n, "repere-from-card")
        elif base == "phase_association":
            keys = keys or {r["id"]: [k for k in tasks.PA_KEYS if r["target"].get(k) is not None]
                            for r in data.phase_association()}
            add(model, task, rs, association(rs, keys), ep, n, "repere-from-card")

    names = {e["hf_id"]: m for m, e in json.loads((run_dir / "run.json").read_text())["models"].items()}
    labels = None
    for f in list_eval_logs(str(run_dir / "logs")):
        head = read_eval_log(f, header_only=True)
        if (base_of_log(head.eval.task) != "event_verification" or head.status != "success"
                or (head.eval.task_args or {}).get("prompt", "repere") == "repere"):
            continue
        labels = labels or {r["event_uid"]: upstream.expert_label(r) for r in data.event_verification()[1]}
        lg = read_eval_log(f)
        ans = [(str(s.id), s.epoch, s.output.completion if s.output else "") for s in lg.samples or []]
        model = names.get(lg.eval.model.removeprefix("openai-api/local/"), lg.eval.model)
        add(model, "event_verification", ans, verification(ans, labels), len({a[1] for a in ans}),
            len({a[0] for a in ans}), "agentseismo")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)
    rows = compute(a.run_dir)
    path = a.run_dir / "paper_metrics.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} metrics in {path} (AgentSeismo {upstream.commit()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
