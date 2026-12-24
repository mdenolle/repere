"""Aggregate, export and plot the rows of an RCA benchmark run.

Aggregation unit. Several rows can share an observation: the epochs of one
case, and the transformed variants of one parent case. They are not
independent scientific observations, so every interval here is a bootstrap
over ``observation_id`` means (``repere.reliability.bootstrap_ci``), never
over rows. With five observations an interval is wide; that is the honest
answer for a pilot.

Row status and the denominators. ``status`` is one of

* ``scored``: the model answered and the scorer ran;
* ``error``: a model-side or sample error (context overflow, timeout, ...).
  It counts as a failed attempt: ``scientific_score`` 0, ``task_success`` and
  ``well_formed`` False in the primary means, so a condition cannot look
  better by failing on its hardest cases;
* ``void``: an infrastructure failure on the harness side (``retrieval_error``,
  ``kb_leak``). The model was not called; the row is excluded from every mean
  and counted in ``n_void``;
* ``unsupported_modality``: the model cannot take the input; excluded from
  every mean and counted in ``n_unsupported``.

The primary means (``<metric>_mean``) are over every attempted row (scored
and error); ``n_observations`` counts the observations with an attempted row.
``scientific_score_mean_completed`` and ``task_success_mean_completed`` (with
their own intervals) are over ``scored`` rows only, for comparison.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from repere.reliability import bootstrap_ci, outcome_consistency, record_consistency

METRICS = (
    "scientific_score", "answer_accuracy", "numerical_accuracy", "abstention_correct", "citation_validity",
    "citation_support", "retrieval_recall", "retrieval_mrr", "tool_selection", "tool_execution",
    "well_formed", "task_success",
)
NESTED = ("inference_config", "modalities", "retrieval", "retrieved_ids", "tool_calls",
          "reference_comparison", "cited_ids", "cost_notes", "trace", "leak_flags", "sample_limit")

# Reference palette (dataviz skill, references/palette.md), light mode.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")


def _f(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return float(v)


ATTEMPTED = ("scored", "error")
# On an error row these metrics are a failure (0 / False), not missing.
ERROR_IS_ZERO = ("scientific_score", "task_success", "well_formed")


def _value(r: dict[str, Any], key: str) -> float | None:
    """The primary value of a metric on a row: an error row fails the outcome metrics."""
    if r.get("status") == "error" and key in ERROR_IS_ZERO:
        return 0.0
    return _f(r.get(key))


def _obs_mean(rows: list[dict[str, Any]], key: str) -> list[float]:
    """Observation means of ``key``, ordered by observation_id (so the bootstrap ignores row order)."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _value(r, key)
        if v is not None:
            by[str(r["observation_id"])].append(v)
    return [statistics.fmean(by[k]) for k in sorted(by)]


def _mean_ci(vals: list[float]) -> tuple[float | None, float | None, float | None]:
    mean = round(statistics.fmean(vals), 4) if vals else None
    ci = bootstrap_ci(vals, seed=0) if len(vals) > 1 else None
    return (mean, *((round(ci[0], 4), round(ci[1], 4)) if ci else (None, None)))


def aggregate(rows: list[dict[str, Any]], *, group: tuple[str, ...] = ("condition",)) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(g) for g in group)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        scored = [r for r in rs if r.get("status") == "scored"]
        attempted = [r for r in rs if r.get("status") in ATTEMPTED]
        rec: dict[str, Any] = dict(zip(group, key, strict=True))
        rec.update({
            "n_rows": len(rs),
            "n_attempted": len(attempted),
            "n_scored": len(scored),
            "n_error": sum(r.get("status") == "error" for r in rs),
            "n_void": sum(r.get("status") == "void" for r in rs),
            "n_unsupported": sum(r.get("status") == "unsupported_modality" for r in rs),
            "n_observations": len({r["observation_id"] for r in attempted}),
            "n_observations_completed": len({r["observation_id"] for r in scored}),
            "n_epochs": len({r.get("epoch") for r in attempted}),
        })
        for m in METRICS:
            rec[f"{m}_mean"], rec[f"{m}_ci95_lo"], rec[f"{m}_ci95_hi"] = _mean_ci(_obs_mean(attempted, m))
        for m in ("scientific_score", "task_success"):
            (rec[f"{m}_mean_completed"], rec[f"{m}_completed_ci95_lo"],
             rec[f"{m}_completed_ci95_hi"]) = _mean_ci(_obs_mean(scored, m))
        by_case: dict[str, list[float]] = defaultdict(list)
        for r in attempted:
            by_case[r["case_id"]].append(_value(r, "scientific_score") or 0.0)
        rec["consistency_outcome"] = outcome_consistency(list(by_case.values()))
        rec["score_sd_across_epochs_mean"] = (
            round(statistics.fmean(statistics.pstdev(v) for v in by_case.values() if len(v) > 1), 4)
            if any(len(v) > 1 for v in by_case.values()) else None)
        # Latency, tokens and cost: every attempt consumed them, errors included.
        lat = [r["wall_clock_s"] for r in attempted if r.get("wall_clock_s") is not None]
        rec["wall_clock_s_mean"] = round(statistics.fmean(lat), 3) if lat else None
        rec["wall_clock_s_median"] = round(statistics.median(lat), 3) if lat else None
        for t in ("input_tokens", "output_tokens", "total_tokens"):
            v = [r[t] for r in attempted if r.get(t) is not None]
            rec[f"{t}_mean"] = round(statistics.fmean(v), 1) if v else None
        rec["retrieval_latency_s_mean"] = (
            round(statistics.fmean(v), 5) if (v := [r["retrieval_latency_s"] for r in attempted
                                                     if r.get("retrieval_latency_s") is not None]) else None)
        gpu = [r.get("gpu_peak_memory_mib_condition") for r in attempted if r.get("gpu_peak_memory_mib_condition")]
        rec["gpu_peak_memory_mib"] = max(gpu) if gpu else None
        costs = [r["cost_usd"] for r in attempted if r.get("cost_usd") is not None]
        rec["cost_usd_total"] = round(sum(costs), 6) if costs else None
        reasons: dict[str, int] = defaultdict(int)
        for r in rs:
            if r.get("failure_reason"):
                reasons[r["failure_reason"].split(":")[0]] += 1
        rec["failures"] = json.dumps(dict(sorted(reasons.items())))
        out.append(rec)
    return out


def write_outputs(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    import pandas as pd

    run_dir = Path(run_dir)
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str) + "\n")
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    flat = []
    for r in rows:
        d = dict(r)
        for k in NESTED:
            if k in d:
                d[k] = json.dumps(d[k], default=str)
        flat.append(d)
    pd.DataFrame(flat).to_parquet(run_dir / "results.parquet", index=False)
    summary = aggregate(rows)
    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(aggregate(rows, group=("condition", "case_id"))).to_csv(run_dir / "summary_by_case.csv", index=False)
    fail_cols = ["condition", "case_id", "task_type", "epoch", "status", "failure_reason", "scientific_score",
                 "abstained", "should_abstain", "n_tool_calls", "n_tool_errors", "wall_clock_s"]
    pd.DataFrame([{c: r.get(c) for c in fail_cols} for r in rows
                  if r.get("status") != "scored" or not r.get("task_success")]).to_csv(
        run_dir / "failures.csv", index=False)
    plot_run(run_dir, run, rows, summary)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_run(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]],
             summary: list[dict[str, Any]]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(run_dir) / "plots"
    out.mkdir(exist_ok=True)
    conds = [s["condition"] for s in summary]
    synthetic = run.get("dataset", {}).get("synthetic") or run.get("knowledge_base", {}).get("synthetic")
    tag = "SYNTHETIC pilot — harness check, not a research result" if synthetic else ""
    model = run.get("model", {}).get("model_id")
    paths = []

    def finish(fig, name, title):
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
        fig.text(0.01, 0.005, f"{model} · {run.get('experiment_id')} · run {run.get('run_id')}  {tag}",
                 fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        p = out / name
        fig.savefig(p, dpi=150, facecolor=SURFACE, metadata={"Software": None})
        plt.close(fig)
        paths.append(p)

    # 1. Accuracy-type metrics by condition: small multiples, mean of observation means with 95 % CI.
    panels = [("scientific_score", "Scientific score"), ("answer_accuracy", "Answer accuracy"),
              ("numerical_accuracy", "Numerical accuracy"), ("abstention_correct", "Abstention correct"),
              ("citation_validity", "Citation validity"), ("retrieval_recall", "Retrieval recall@k"),
              ("task_success", "End-to-end success"), ("well_formed", "Well-formed answer")]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    for ax, (m, label) in zip(axes.flat, panels, strict=True):
        _style(ax)
        for i, s in enumerate(summary):
            mu, lo, hi = s.get(f"{m}_mean"), s.get(f"{m}_ci95_lo"), s.get(f"{m}_ci95_hi")
            if mu is None:
                ax.text(i, 0.04, "n/a", ha="center", fontsize=8, color=INK2)
                continue
            if lo is not None:
                ax.plot([i, i], [lo, hi], color=SERIES[0], lw=2, solid_capstyle="round")
            ax.plot(i, mu, "o", ms=8, color=SERIES[0], mec=SURFACE, mew=2)
            ax.text(i + 0.12, mu, f"{mu:.2f}", va="center", fontsize=8, color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(len(conds)), conds)
        ax.set_xlim(-0.5, len(conds) - 0.3)
        ax.set_ylim(-0.02, 1.08)
    finish(fig, "accuracy_by_condition.png",
           "Accuracy by condition (dot: mean over observations, errors count as failures; "
           "bar: bootstrap 95 % CI over observations)")

    # 2. Latency per response by condition (host-bound).
    fig, ax = plt.subplots(figsize=(7, 4))
    _style(ax)
    for i, c in enumerate(conds):
        v = sorted(r["wall_clock_s"] for r in rows if r["condition"] == c and r.get("wall_clock_s") is not None)
        if not v:
            continue
        jitter = [(j % 5 - 2) * 0.05 for j in range(len(v))]
        ax.plot([i + j for j in jitter], v, "o", ms=6, color=SERIES[0], alpha=0.7, mec=SURFACE, mew=1)
        med = statistics.median(v)
        ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=2)
        ax.text(i + 0.32, med, f"median {med:.1f} s", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_xlim(-0.5, len(conds) + 0.2)
    ax.set_ylabel("Wall-clock per response (s)", color=INK2, fontsize=9)
    finish(fig, "latency_by_condition.png", "Latency per response (this host; not comparable across hosts)")

    # 3. Reliability: per-case consistency of the outcome across epochs.
    fig, ax = plt.subplots(figsize=(7, 4))
    _style(ax)
    cases = sorted({r["case_id"] for r in rows if r.get("status") in ATTEMPTED})
    width = 0.8 / max(1, len(conds))
    for j, c in enumerate(conds):
        vals = []
        for case in cases:
            sc = [_value(r, "scientific_score") or 0.0 for r in rows
                  if r["condition"] == c and r["case_id"] == case and r.get("status") in ATTEMPTED]
            vals.append(record_consistency(sc) if len(sc) > 1 else None)
        xs = [i + (j - (len(conds) - 1) / 2) * width for i in range(len(cases))]
        ax.bar([x for x, v in zip(xs, vals, strict=True) if v is not None], [v for v in vals if v is not None],
               width=width - 0.02, color=SERIES[j % len(SERIES)], label=c, edgecolor=SURFACE, linewidth=2)
    ax.set_xticks(range(len(cases)), [c.replace("rca-syn-", "") for c in cases], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Outcome consistency (2p−1)²", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=len(conds), loc="upper left", bbox_to_anchor=(0, 1.12))
    finish(fig, "reliability_by_case.png", "Reliability: agreement of the outcome across repeated runs")

    # 4. Computational cost: tokens per response (input and output as separate panels; same scale per panel).
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in ((axes[0], "input_tokens_mean", "Input tokens per response"),
                           (axes[1], "output_tokens_mean", "Output tokens per response")):
        _style(ax)
        vals = [s.get(key) or 0 for s in summary]
        ax.bar(range(len(conds)), vals, color=SERIES[0], width=0.6, edgecolor=SURFACE, linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(conds)), conds)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
    gpu = {s["condition"]: s.get("gpu_peak_memory_mib") for s in summary}
    note = "GPU peak memory (MiB): " + ", ".join(f"{c} {v}" for c, v in gpu.items() if v)
    finish(fig, "cost_by_condition.png", "Computational cost by condition. " + (note if any(gpu.values()) else ""))

    # 5. Score by case and condition (sequential single hue).
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#257de0", "#0d3b73"])
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(cases) + 1.6))
    grid = []
    for case in cases:
        row = []
        for c in conds:
            sc = [_value(r, "scientific_score") or 0.0 for r in rows
                  if r["condition"] == c and r["case_id"] == case and r.get("status") in ATTEMPTED]
            row.append(statistics.fmean(sc) if sc else float("nan"))
        grid.append(row)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if v > 0.55 else INK)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_yticks(range(len(cases)), [c.replace("rca-syn-", "") for c in cases], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    finish(fig, "score_by_case.png", "Mean scientific score over epochs (errors as 0), by case and condition")
    return paths


__all__ = ["ATTEMPTED", "aggregate", "plot_run", "write_outputs"]
