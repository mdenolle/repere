"""Build the leaderboard page for a dv/v agent run from its summary files.

Reads ``summary.csv`` and ``summary_by_nuisance.csv`` (written by ``run.py``) and
``run.json``. It writes ``leaderboard.html`` in the run directory: one
self-contained page, with no network access needed except for fonts.

    pixi run -e rca python -m repere_suites.dvv.bench.leaderboard $REPERE_EVAL_DATA_DIR/runs/dvv-agent/<run_id>

What each column means (all means are over observations, i.e. recipes; variants
of one recipe count once):

* skill       mean score with tools; "both" averages the series and parameter tasks
* tool lift   parameter task: score with tools minus score without
* robustness  mean score with tools per nuisance; a hatched square = not tested in this run
* calls       mean tool calls requested per case (requests after the budget are refused,
              so the number can exceed the budget), and the share of cases that ran out
* expanded    success rate (score = 1), worst nuisance, repeat agreement (needs epochs > 1),
              share of cases that handed in an answer, textbook baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).with_name("templates") / "leaderboard.html"
METRICS = TEMPLATE.with_name("metrics.html")
NUISANCES = ("none", "white_noise", "colored_noise", "time_shift", "channel_gaps", "amplitude_variation")


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _no_answer_from_results(run_dir: Path) -> dict[tuple[str, str, str], float]:
    """Fallback for summaries written before the no_answer_share column existed."""
    p = run_dir / "results.jsonl"
    acc: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            acc[(r["model"], r["condition"], r["task_type"])].append(
                "unparseable" in str(r.get("failure_reason") or ""))
    return {k: sum(v) / len(v) for k, v in acc.items() if v}


def _usage_from_results(run_dir: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """Mean input/output tokens per response and total wall-clock per (model, condition, task)."""
    p = run_dir / "results.jsonl"
    acc: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            a = acc[(r["model"], r["condition"], r["task_type"])]
            for k in ("input_tokens", "output_tokens", "wall_clock_s"):
                v = _num(r.get(k))
                if v is not None:
                    a[k].append(v)
    out: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, a in acc.items():
        out[key] = {
            "tin": sum(a["input_tokens"]) / len(a["input_tokens"]) if a["input_tokens"] else None,
            "tout": sum(a["output_tokens"]) / len(a["output_tokens"]) if a["output_tokens"] else None,
            "gpu_h": sum(a["wall_clock_s"]) / 3600 if a["wall_clock_s"] else None,
        }
    return out


def _api_usd(model_id: str, tin: float | None, tout: float | None) -> tuple[float | None, str]:
    """Marginal API dollars per response from the frozen price map. Local vLLM models cost 0 by convention."""
    try:
        from repere_suites.rca.cost import load_price_map

        pm = load_price_map()
    except Exception:  # noqa: BLE001 - cost is reported, never required
        return None, "no price map"
    card = pm.find(model_id)
    if card is None:
        return 0.0, f"local GPU (price map {pm.version})"
    if tin is None or tout is None or card.input is None or card.output is None:
        return None, f"{card.card_id}: rate missing"
    usd = (tin * card.input + tout * card.output) / 1e6
    return usd, f"{card.card_id}{'' if card.verified else ' (rate unverified)'}, price map {pm.version}"


def _display_names() -> dict[str, str]:
    try:
        from . import serve

        return {n: p["hf_id"].split("/")[-1] for n, p in serve.load_profiles().items()}
    except Exception:  # noqa: BLE001 - names are cosmetic
        return {}


def collect(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    summ = _read(run_dir / "summary.csv")
    by_nu = _read(run_dir / "summary_by_nuisance.csv")
    fallback = _no_answer_from_results(run_dir)
    usage = _usage_from_results(run_dir)
    names = _display_names()

    models: dict[str, dict[str, Any]] = {}
    for r in summ:
        m = models.setdefault(r["model"], {
            "id": r["model"], "m": names.get(r["model"], r["model"]), "f": r["family"].capitalize(),
            "b": _num(r["size_b"]), "tasks": {}, "nu": {}})
        key = f"{r['condition']}|{r['task_type']}"
        na = _num(r.get("no_answer_share"))
        if na is None:
            na = fallback.get((r["model"], r["condition"], r["task_type"]))
        m["tasks"][key] = {
            "mean": _num(r["scientific_score_mean"]), "lo": _num(r["scientific_score_ci95_lo"]),
            "hi": _num(r["scientific_score_ci95_hi"]), "succ": _num(r["task_success_mean"]),
            "tb": _num(r.get("textbook_score_mean")), "calls": _num(r.get("tool_calls_mean")),
            "out": _num(r.get("budget_exhausted_share")), "noans": na,
            "rel": _num(r.get("consistency_outcome")), "nobs": int(_num(r["n_observations"]) or 0),
            "nep": int(_num(r["n_epochs"]) or 0), "nerr": int(_num(r["n_error"]) or 0),
            "tok": _num(r.get("total_tokens_mean")), "wall": _num(r.get("wall_clock_s_median")),
            "flag": int(_num(r.get("integrity_flagged")) or 0)}
        u = usage.get((r["model"], r["condition"], r["task_type"]), {})
        usd, basis = _api_usd(r["model"], u.get("tin"), u.get("tout"))
        m["tasks"][key].update({"tin": u.get("tin"), "tout": u.get("tout"), "gpu_h": u.get("gpu_h"),
                                "usd": usd})
        m["cost_basis"] = basis
    for r in _read(run_dir / "integrity.csv"):
        if r["model"] in models:
            models[r["model"]].setdefault("flags", []).append(
                {"case": r["case_id"], "cond": r["condition"], "kind": r["integrity_flags"],
                 "score": _num(r.get("scientific_score")), "ev": r["integrity_evidence"][:240]})
    nu_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in by_nu:
        if r["condition"] == "agent" and r["model"] in models and _num(r["scientific_score_mean"]) is not None:
            nu_acc[r["model"]][r["nuisance"]].append(_num(r["scientific_score_mean"]))
    for mid, d in nu_acc.items():
        models[mid]["nu"] = {k: sum(v) / len(v) for k, v in d.items()}

    cfg = run.get("config", {})
    planned = cfg.get("models") or []
    ds = run.get("dataset", {})
    nobs = max((t["nobs"] for m in models.values() for t in m["tasks"].values()), default=0)
    return {
        "run_id": run.get("run_id"), "experiment_id": run.get("experiment_id"),
        "started_at": run.get("started_at"), "completed_at": run.get("completed_at"),
        "dataset": {"id": ds.get("dataset_id"), "repo": ds.get("hf_repo"), "revision": ds.get("hf_revision"),
                    "sha256": ds.get("content_sha256")},
        "harness": (run.get("harness") or {}).get("commit"), "codameter": run.get("codameter"),
        "budget": (cfg.get("limits") or {}).get("max_tool_calls"),
        "planned": planned, "done": [m for m in planned if m in models] or list(models),
        "skipped": {k: v.get("skipped") for k, v in (run.get("models") or {}).items() if v.get("skipped")},
        "ids": cfg.get("ids"), "n_obs": nobs, "nuisances": list(NUISANCES),
        "models": list(models.values()),
    }


def write_leaderboard(run_dir: Path, out: Path | None = None) -> Path:
    data = collect(run_dir)
    payload = json.dumps(data, default=str).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__LEADERBOARD_DATA__", payload)
    out = Path(out) if out else Path(run_dir) / "leaderboard.html"
    out.write_text(html, encoding="utf-8")
    out.chmod(0o600)
    metrics = out.with_name("metrics.html")
    metrics.write_text(METRICS.read_text(encoding="utf-8").replace('href="index.html"', f'href="{out.name}"'),
                       encoding="utf-8")
    metrics.chmod(0o600)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <run_dir>/leaderboard.html")
    a = ap.parse_args(argv)
    print(write_leaderboard(a.run_dir, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
