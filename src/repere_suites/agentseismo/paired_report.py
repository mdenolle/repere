"""Summarize two complete private Inspect logs without publishing per-trace answers."""

import argparse
import json

import numpy as np
from inspect_ai.log import read_eval_log

from repere.hidden.runtime import prepare_comparison
from repere_suites.agentseismo.hidden_picking import make_task
from repere_suites.agentseismo.tasks import PICK_TOL_S
from repere_suites.agentseismo.windows import PickingWindows


def ordered_scores(log, task):
    """Align by replayed image hashes. Inspect can finish samples in any order."""
    if log.status != "success" or not log.samples:
        raise ValueError("A successful evaluation with samples is required")
    for k in ("split", "source", "rules_version", "window_samples", "images_sha256"):
        if (log.eval.metadata or {}).get(k) != task.metadata[k]:
            raise ValueError(f"Replay mismatch for {k}")
    ids = [sample.id for sample in task.dataset]
    by_id = {s.id: s for s in log.samples}
    if len(log.samples) != len(ids) or set(by_id) != set(ids):
        raise ValueError("Expected exactly one result per trace in this draw")
    scores = []
    for key in ids:
        sample = by_id[key]
        if sample.error or not sample.scores or len(sample.scores) != 1:
            raise ValueError("Incomplete or ambiguous sample score")
        scores.append(next(iter(sample.scores.values())))
    return scores


def summarize(scores):
    result = {"n": len(scores), "hit_rate": float(np.mean([s.value for s in scores]))}
    for phase in ("p", "s"):
        errors = [s.metadata[f"{phase}_error_s"] for s in scores]
        valid = [abs(v) for v in errors if v is not None]
        result[phase] = {
            "hits": sum(e <= PICK_TOL_S for e in valid),
            "missing": len(scores) - len(valid),
            "mae_ms": float(np.mean(valid) * 1000) if valid else None,
        }
    return result


def compare(control, hidden, draw):
    if (
        control.eval.model != hidden.eval.model
        or control.eval.model_generate_config != hidden.eval.model_generate_config
    ):
        raise ValueError("Expected the same model and generation configuration")
    n = control.eval.metadata["window_samples"]
    batch = prepare_comparison(PickingWindows(n), draw=draw)
    public = ordered_scores(control, make_task(batch, control=True))
    private = ordered_scores(hidden, make_task(batch))
    delta = np.array([b.value - a.value for a, b in zip(public, private, strict=True)])
    boot = np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return {
        "model": control.eval.model,
        "window_samples": n,
        "public_control": summarize(public),
        "hidden": summarize(private),
        "hidden_minus_control": float(delta.mean()),
        "paired_trace_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("hidden")
    parser.add_argument("--draw", default="1")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(read_eval_log(args.control), read_eval_log(args.hidden), args.draw), indent=2
        )
    )
