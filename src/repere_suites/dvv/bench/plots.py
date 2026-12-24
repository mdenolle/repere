"""Figures for a dv/v agent run.

score_vs_size.png    mean score against model size, one line per family, one
                     panel per (condition, task); the dashed line is what the
                     textbook processing scores on the same data.
score_by_nuisance.png  mean score per model (rows) and nuisance (columns), one
                     panel per (condition, task); the top row is the textbook
                     processing.

Means are over observations (variants of one recipe count once); the bars are
bootstrap 95 % intervals over observations, from repere_suites.rca.bench.report.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from repere_suites.rca.bench.report import INK, INK2, SERIES, SURFACE, _style, aggregate

FAMILY_ORDER = ("qwen", "gemma", "olmo")  # fixed colour order: a family keeps its colour in every figure
NUISANCE_ORDER = ("none", "white_noise", "colored_noise", "time_shift", "channel_gaps", "amplitude_variation")


def _colour(family: str, seen: list[str]) -> str:
    order = [f for f in FAMILY_ORDER] + sorted(f for f in seen if f not in FAMILY_ORDER)
    return SERIES[order.index(family) % len(SERIES)]


def _panels(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return sorted({(r["condition"], r["task_type"]) for r in rows})


def plot_run(run_dir: Path, run: dict[str, Any], rows: list[dict[str, Any]]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(run_dir) / "plots"
    out.mkdir(exist_ok=True)
    footer = (f"{run.get('experiment_id')} · run {run.get('run_id')} · dataset "
              f"{run.get('dataset', {}).get('dataset_id')} ({run.get('dataset', {}).get('content_sha256', '')[:10]}) · "
              "synthetic dv/v cases from codameter's generator")
    paths: list[Path] = []
    panels = _panels(rows)
    families = sorted({r["family"] for r in rows})

    def finish(fig, name, title):
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
        fig.text(0.01, 0.005, footer, fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 0.94))
        p = out / name
        fig.savefig(p, dpi=150, facecolor=SURFACE, metadata={"Software": None})
        plt.close(fig)
        paths.append(p)

    # 1. score against model size
    summ = aggregate(rows, group=("condition", "task_type", "family", "model", "size_b"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (cond, task) in zip(axes[0], panels, strict=True):
        _style(ax)
        sel = [s for s in summ if s["condition"] == cond and s["task_type"] == task]
        for fam in families:
            # hosted models publish no size, so they have no place on this axis
            pts = sorted((s for s in sel if s["family"] == fam and s.get("size_b") is not None),
                         key=lambda s: (s["size_b"], s["model"]))
            pts = [s for s in pts if s.get("scientific_score_mean") is not None]
            if not pts:
                continue
            c = _colour(fam, families)
            xs = [s["size_b"] for s in pts]
            ys = [s["scientific_score_mean"] for s in pts]
            ax.plot(xs, ys, color=c, lw=2, zorder=2)
            for s in pts:
                if s.get("scientific_score_ci95_lo") is not None:
                    ax.plot([s["size_b"]] * 2, [s["scientific_score_ci95_lo"], s["scientific_score_ci95_hi"]],
                            color=c, lw=2, alpha=0.45, solid_capstyle="round", zorder=1)
            ax.plot(xs, ys, "o", ms=8, color=c, mec=SURFACE, mew=2, zorder=3)
            ax.annotate(fam, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
        tb = [r["textbook_score"] for r in rows if r["condition"] == cond and r["task_type"] == task
              and r.get("textbook_score") is not None]
        if tb:
            m = statistics.fmean(tb)
            ax.axhline(m, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
            ax.text(0.01, m, " textbook processing", transform=ax.get_yaxis_transform(),
                    va="bottom", fontsize=8, color=INK2)
        ax.set_xscale("log")
        sizes = sorted({r["size_b"] for r in rows if r.get("size_b") is not None})
        ax.set_xticks(sizes, [f"{s:g}B" for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("model size (billions of parameters, log scale)", fontsize=9, color=INK2)
        ax.set_title(f"{task.replace('_', ' ')} · {cond.replace('_', ' ')}", fontsize=10, color=INK, loc="left")
        ax.set_ylim(-0.02, 1.05)
    axes[0][0].set_ylabel("mean score (1 = textbook quality on clean data)", fontsize=9, color=INK2)
    finish(fig, "score_vs_size.png", "Score against model size, by family (dot: mean over observations; "
                                     "bar: bootstrap 95 % CI)")

    # 2. model × nuisance grid
    models = sorted({(r["family"], r["size_b"], r["model"]) for r in rows},
                    key=lambda t: (FAMILY_ORDER.index(t[0]) if t[0] in FAMILY_ORDER else 99,
                                   t[1] is None, t[1] or 0, t[2]))
    nuis = [n for n in NUISANCE_ORDER if any(r.get("nuisance") == n for r in rows)]
    nuis += sorted({r["nuisance"] for r in rows if r.get("nuisance") and r["nuisance"] not in nuis})
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", SERIES[0], "#0b3d7a"])
    fig, axes = plt.subplots(1, len(panels), figsize=(1.0 + 1.05 * len(nuis) * len(panels) + 1.6,
                                                      0.9 + 0.42 * (len(models) + 1)), squeeze=False)
    for ax, (cond, task) in zip(axes[0], panels, strict=True):
        cell: dict[tuple[str, str], list[float]] = defaultdict(list)
        tb: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if r["condition"] == cond and r["task_type"] == task and r.get("status") in ("scored", "error"):
                cell[(r["model"], r.get("nuisance"))].append(r.get("scientific_score") or 0.0)
                if r.get("textbook_score") is not None:
                    tb[r.get("nuisance")].append(r["textbook_score"])
        labels = ["textbook"] + [m[2] for m in models]
        for i, lab in enumerate(labels):
            for j, n in enumerate(nuis):
                v = tb.get(n) if i == 0 else cell.get((lab, n))
                if not v:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=INK2)
                    continue
                mu = statistics.fmean(v)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(mu), edgecolor=SURFACE, lw=2))
                ax.text(j, i, f"{mu:.2f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if mu > 0.55 else INK)
        ax.set_xlim(-0.5, len(nuis) - 0.5)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xticks(range(len(nuis)), [n.replace("_", "\n") for n in nuis], fontsize=8, color=INK2)
        ax.set_yticks(range(len(labels)), labels, fontsize=8, color=INK)
        ax.axhline(0.5, color=INK2, lw=1)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{task.replace('_', ' ')} · {cond.replace('_', ' ')}", fontsize=10, color=INK, loc="left")
    finish(fig, "score_by_nuisance.png", "Mean score by model and nuisance (0 = no better than a useless answer, "
                                         "1 = textbook quality on clean data)")
    return paths
