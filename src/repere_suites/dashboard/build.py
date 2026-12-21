"""Build the Repère leaderboard: one table, every task, grouped by category.

Scores are skills on a 0 to 100 scale: 0 = no better than the task's trivial answer,
100 = every answer right (dv/v: as good as careful processing of clean data). A
category's score is the mean of its counted tasks; the average is the mean over the
categories that have results, so each category weighs the same. A model with a task
it cannot attempt (a text-only model on an image task) gets no category score there.

    pixi run -e rca python -m repere_suites.dashboard.build \\
        --dvv $REPERE_EVAL_DATA_DIR/runs/dvv-agent/<run> \\
        --agentseismo $REPERE_EVAL_DATA_DIR/runs/agentseismo/<run> \\
        --earlier $REPERE_EVAL_DATA_DIR/runs/dvv-agent/<old run> ... --out site/
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
from pathlib import Path
from typing import Any

import yaml

from repere_suites.dvv.bench import serve
from repere_suites.dvv.bench.leaderboard import collect_many
from repere_suites.rca.bench.runner import REPO

REGISTRY = REPO / "config" / "dashboard" / "categories.yaml"


def load_registry(path: Path = REGISTRY) -> list[dict[str, Any]]:
    cats = yaml.safe_load(path.read_text())["categories"]
    for c in cats:
        for t in c["tasks"]:
            t.setdefault("in_score", True)
    return cats


def display_name(name: str) -> str:
    """qwen3.5-9b -> Qwen 3.5 9B, gemma4-e4b -> Gemma 4 E4B, claude-sonnet-5-5 -> Claude Sonnet 5.5."""
    import re

    m = re.fullmatch(r"(qwen|gemma|olmo)([\d.]+)-(.+)", name)
    if m:
        fam = {"qwen": "Qwen", "gemma": "Gemma", "olmo": "OLMo"}[m.group(1)]
        return f"{fam} {m.group(2)} {m.group(3).upper()}"
    m = re.fullmatch(r"claude-(\w+)-(\d+)-(\d+)", name)
    if m:
        return f"Claude {m.group(1).capitalize()} {m.group(2)}.{m.group(3)}"
    return name


def _models_meta() -> dict[str, dict[str, Any]]:
    return {n: {"family": p["family"].capitalize(), "size_b": p["size_b"], "hf_id": p["hf_id"]}
            for n, p in serve.load_profiles().items()}


def dvv_cells(run_dirs: list[Path], tasks: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    board = collect_many(run_dirs)
    cells: dict[str, dict[str, Any]] = {}
    for m in board["models"]:
        for t in tasks:
            src = t["source"]
            r = m["tasks"].get(f"{src['condition']}|{src['task_type']}")
            if r and r["mean"] is not None:
                cells.setdefault(m["id"], {})[t["id"]] = {
                    "status": "ok", "skill": r["mean"], "lo": r["lo"], "hi": r["hi"],
                    "n": r["nobs"], "epochs": r["nep"]}
    prov = {"run": board["run_id"], "dataset": f"{board['dataset'].get('repo')} @ {str(board['dataset'].get('revision'))[:8]}",
            "harness": str(board.get("harness") or "")[:8], "codameter": board.get("codameter"),
            "names": {m["id"]: m["m"] for m in board["models"]}}
    return cells, prov


def _summary_from_logs(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """For a run made before the AgentSeismo runner existed (logs only): score it the same way."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    from repere_suites.agentseismo import data
    from repere_suites.agentseismo.run import fixed_pick_baseline, rows_from_log, summarize

    by_hf = {p["hf_id"]: n for n, p in serve.load_profiles().items()}
    rows: list[dict[str, Any]] = []
    window = None
    for f in list_eval_logs(str(run_dir / "logs")):
        lg = read_eval_log(f)
        task = lg.eval.task.split("/")[-1].removeprefix("agentseismo_").removesuffix("_no_tools")
        model = by_hf.get(lg.eval.model.removeprefix("openai-api/local/"), lg.eval.model)
        new = rows_from_log(lg, model=model, task=task)
        if task == "phase_picking":
            _, prow = data.phase_picking()
            ev = {r["file_name"].split("/")[-1].removesuffix(".png"): r for r in prow}
            for r in new:
                r["cluster"] = ev[r["sample_id"]]["source_event_id"]
                window = ev[r["sample_id"]]["window_length_samples"]
        rows.extend(new)
    baselines = {"phase_association": {"score": 0.0}, "event_verification": {"score": 0.5},
                 "phase_picking": fixed_pick_baseline(window)}
    summ = summarize(rows, {t: b["score"] for t, b in baselines.items()})
    run = {"run_id": run_dir.name, "datasets": data.PINS, "models": {}, "harness": {}, "baselines": baselines}
    return summ, run


def agentseismo_cells(run_dir: Path, tasks: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if (run_dir / "summary.csv").is_file():
        run = json.loads((run_dir / "run.json").read_text())
        with open(run_dir / "summary.csv") as fh:
            summ = list(csv.DictReader(fh))
    else:
        summ, run = _summary_from_logs(run_dir)
    by_task = {t["source"]["task"]: t["id"] for t in tasks}
    cells: dict[str, dict[str, Any]] = {}
    for r in summ:
        if r["task"] in by_task:
            cells.setdefault(r["model"], {})[by_task[r["task"]]] = {
                "status": "ok", "skill": float(r["skill"]), "lo": float(r["skill_lo"]), "hi": float(r["skill_hi"]),
                "raw": float(r["raw"]), "baseline": float(r["baseline"]),
                "n": int(r["n_questions"]), "epochs": int(r["epochs"])}
    for m, e in (run.get("models") or {}).items():
        for t, why in (e.get("skipped_tasks") or {}).items():
            if t in by_task:
                cells.setdefault(m, {})[by_task[t]] = {"status": "na", "reason": why}
    prov = {"run": run["run_id"], "harness": str((run.get("harness") or {}).get("commit") or "")[:8],
            "dataset": ", ".join(f"{k} @ {v['revision'][:8]}" for k, v in (run.get("datasets") or {}).items()),
            "baselines": run.get("baselines")}
    return cells, prov


def assemble(cats: list[dict[str, Any]], cells: dict[str, dict[str, Any]], meta: dict[str, dict[str, Any]],
             names: dict[str, str]) -> list[dict[str, Any]]:
    live = [c for c in cats if c.get("status") != "planned"]
    rows = []
    for mid, cs in cells.items():
        row: dict[str, Any] = {"id": mid, "name": names.get(mid, mid), **meta.get(mid, {}), "cells": cs, "cat": {}}
        for c in live:
            counted = [t for t in c["tasks"] if t["in_score"]]
            vals = [cs.get(t["id"], {}) for t in counted]
            if all(v.get("status") == "ok" for v in vals):
                row["cat"][c["id"]] = statistics.fmean(v["skill"] for v in vals)
            else:
                row["cat"][c["id"]] = None
        cv = [row["cat"][c["id"]] for c in live]
        row["avg"] = statistics.fmean(cv) if cv and all(v is not None for v in cv) else None
        rows.append(row)
    rows.sort(key=lambda r: (r["avg"] is None, -(r["avg"] or 0), -sum(v or 0 for v in r["cat"].values())))
    return rows


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
CSS = """
:root{color-scheme:light;--ink:#1d1a26;--muted:#6b6577;--line:#e4e1ea;--head:#f6f5f9;--best:#1d1a26}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 Inter,system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:#fff}
main{max-width:1100px;margin:0 auto;padding:32px 20px 60px}
h1{font-size:1.6rem;margin:0 0 6px;font-weight:700}
h2{font-size:1.05rem;margin:36px 0 8px;font-weight:700}
p{margin:0 0 10px}
.muted{color:var(--muted)}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:20px 0 12px}
.tabs button{font:inherit;font-size:.9rem;padding:6px 12px;border:1px solid var(--line);background:#fff;border-radius:6px;cursor:pointer;color:var(--ink)}
.tabs button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:var(--head);font-weight:600;font-size:.82rem;vertical-align:bottom}
th:first-child,td:first-child{text-align:left;position:sticky;left:0}
th:first-child{background:var(--head)}
td:first-child{background:#fff}
tr:last-child td{border-bottom:0}
td.num{font-variant-numeric:tabular-nums}
td.best{font-weight:700}
td.na{color:var(--muted)}
th .bar{display:block;height:3px;border-radius:2px;margin-bottom:6px}
.small{font-size:.85rem}
ol.notes{padding-left:20px;margin:6px 0}
ol.notes li{margin-bottom:6px}
footer{margin-top:40px;font-size:.82rem;color:var(--muted)}
a{color:inherit}
"""

JS = """
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll('.tabs button').forEach(x=>x.setAttribute('aria-pressed',x===b));
 document.querySelectorAll('[data-view]').forEach(t=>t.hidden=t.dataset.view!==b.dataset.v);
}));
"""


def _e(s: Any) -> str:
    return html.escape(str(s))


def _fmt(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def _table(rows: list[dict[str, Any]], cols: list[dict[str, Any]], view: str, hidden: bool) -> str:
    best = {}
    for c in cols:
        vals = [c["get"](r) for r in rows]
        vals = [v for v in vals if isinstance(v, float)]
        best[c["key"]] = max(vals) if vals else None
    head = "".join(f'<th title="{_e(c.get("title", ""))}"><span class="bar" style="background:{c.get("color", "transparent")}"></span>{_e(c["label"])}</th>'
                   for c in cols)
    body = []
    for r in rows:
        tds = [f'<td>{_e(r["name"])}</td>', f'<td class="num">{r.get("size_b", "")}B</td>']
        for c in cols:
            v = c["get"](r)
            if isinstance(v, float):
                cls = "num best" if best[c["key"]] is not None and abs(v - best[c["key"]]) < 1e-9 else "num"
                tip = c.get("tip", lambda r: "")(r)
                tds.append(f'<td class="{cls}" title="{_e(tip)}">{_fmt(v)}</td>')
            else:
                tds.append(f'<td class="na">{_e(v or "–")}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="wrap" data-view="{view}"{" hidden" if hidden else ""}><table><thead><tr><th>Model</th><th>Size</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _cell_get(tid: str):
    def get(r: dict[str, Any]) -> float | str | None:
        c = r["cells"].get(tid)
        if not c:
            return "–"
        return c["skill"] if c["status"] == "ok" else "n/a"
    return get


def _cell_tip(tid: str):
    def tip(r: dict[str, Any]) -> str:
        c = r["cells"].get(tid) or {}
        if c.get("status") != "ok":
            return ""
        s = f"95% interval {_fmt(c['lo'])}–{_fmt(c['hi'])}; {c['n']} questions × {c['epochs']} repeats"
        if "raw" in c:
            s += f"; raw {100 * c['raw']:.1f}, trivial answer {100 * c['baseline']:.1f}"
        return s
    return tip


def render(cats: list[dict[str, Any]], rows: list[dict[str, Any]], prov: dict[str, Any],
           earlier: dict[str, Any] | None) -> str:
    live = [c for c in cats if c.get("status") != "planned"]
    views = [("all", "All")] + [(c["id"], c["label"]) for c in cats]
    tabs = "".join(f'<button data-v="{v}" aria-pressed="{str(i == 0).lower()}">{_e(lbl)}</button>'
                   for i, (v, lbl) in enumerate(views))
    cols_all = [{"key": "avg", "label": "Average", "get": lambda r: r["avg"]}]
    for c in cats:
        if c.get("status") == "planned":
            cols_all.append({"key": c["id"], "label": c["label"], "color": c["color"], "get": lambda r: "not run"})
        else:
            cols_all.append({"key": c["id"], "label": c["label"], "color": c["color"],
                             "get": (lambda cid: lambda r: r["cat"].get(cid))(c["id"])})
    tables = [_table(rows, cols_all, "all", False)]
    notes, n = [], 0
    task_note: dict[str, int] = {}
    for c in cats:
        for t in c["tasks"]:
            n += 1
            task_note[t["id"]] = n
            notes.append(f"<li><b>{_e(t['label'])}</b>. {_e(t['does'])} {_e(t['mode'])}. {_e(t['score'])}</li>")
    for c in cats:
        cols = [] if c.get("status") == "planned" else [
            {"key": "cat", "label": "Category", "get": (lambda cid: lambda r: r["cat"].get(cid))(c["id"])}]
        for t in c["tasks"]:
            lbl = f"{t['label']} [{task_note[t['id']]}]"
            if c.get("status") == "planned":
                cols.append({"key": t["id"], "label": lbl, "get": lambda r: "not run"})
            else:
                cols.append({"key": t["id"], "label": lbl, "color": c["color"], "get": _cell_get(t["id"]),
                             "tip": _cell_tip(t["id"])})
        tables.append(_table(rows, cols, c["id"], True))
    planned = [c for c in cats if c.get("status") == "planned"]
    prov_rows = "".join(f"<tr><td>{_e(k)}</td><td style='text-align:left;white-space:normal'>{_e(v)}</td></tr>"
                        for k, v in prov["rows"])
    earlier_html = ""
    if earlier:
        er = earlier["rows"]
        trs = "".join(f"<tr><td>{_e(r['name'])}</td>" + "".join(
            f'<td class="num">{_fmt(r.get(k))}</td>' for k in ("dvv_series", "dvv_params", "dvv_params_notools")) + "</tr>"
            for r in er)
        earlier_html = (
            f"<h2>Earlier dataset</h2><p class='muted small'>dv/v tasks only, on {_e(earlier['dataset'])}, whose true dv/v "
            "had the opposite sign to its labels. Not comparable with the table above. The OLMo models made no tool calls "
            "in this run (a server error since fixed).</p>"
            "<div class='wrap'><table><thead><tr><th>Model</th><th>dv/v time series</th><th>Processing choice</th>"
            f"<th>Processing choice, no tools</th></tr></thead><tbody>{trs}</tbody></table></div>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Repère leaderboard</title>
<meta name="claude:search" content="Leaderboard of open language models on geophysics tasks: dv/v monitoring, earthquake catalog building and observing-network questions, scored 0 to 100.">
<style>{CSS}</style></head><body><main>
<h1>Repère leaderboard</h1>
<p class="muted">Open models on geophysics tasks. Scores 0–100: 0 = no better than a trivial answer, 100 = all correct.
Each category weighs the same in the average. Best in each column in bold; hover a score for its interval.</p>
<div class="tabs">{tabs}</div>
{''.join(tables)}
<h2>Tasks</h2>
<ol class="notes small">{''.join(notes)}</ol>
<p class="small muted">{' '.join(f"{_e(c['label'])}: {_e(c.get('status_note', 'not run yet'))}" for c in planned)}
 n/a: a text-only model cannot attempt an image task, so it has no score for that category.
 Category score: mean of its counted tasks. Average: mean over {len(live)} categories with results.
 All questions come from public practice sets, so models may have seen them in training.</p>
{earlier_html}
<h2>Runs</h2>
<div class="wrap"><table class="small"><tbody>{prov_rows}</tbody></table></div>
<footer>Repère · GAIA HazLab, University of Washington · built {_e(prov['built'])}</footer>
</main><script>{JS}</script></body></html>
"""


def build(dvv: list[Path], agentseismo: Path | None, earlier: list[Path] | None, out: Path) -> Path:
    from datetime import datetime, timezone

    cats = load_registry()
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for c in cats:
        for t in c["tasks"]:
            by_suite.setdefault(t["suite"], []).append(t)
    cells, prov_d = dvv_cells(dvv, by_suite["dvv"])
    names = dict(prov_d["names"])
    d_reps = sorted({c["epochs"] for cs in cells.values() for c in cs.values()})
    prov_rows = [("dv/v run", f"{prov_d['run']} ({len(cells)} models, {'/'.join(map(str, d_reps))} repeats)"), ("dv/v dataset", prov_d["dataset"]),
                 ("dv/v harness, codameter", f"{prov_d['harness']}, {prov_d['codameter']}")]
    if agentseismo:
        a_cells, prov_a = agentseismo_cells(agentseismo, by_suite["agentseismo"])
        for m, cs in a_cells.items():
            cells.setdefault(m, {}).update(cs)
        reps = sorted({c["epochs"] for cs in a_cells.values() for c in cs.values() if c.get("status") == "ok"})
        prov_rows += [("AgentSeismo run", f"{prov_a['run']} ({len(a_cells)} models, "
                                          f"{'/'.join(map(str, reps))} repeat{'s' if reps != [1] else ''})"), ("AgentSeismo datasets", prov_a["dataset"]),
                      ("AgentSeismo harness", prov_a["harness"])]
    meta = _models_meta()
    names = {m: display_name(m) for m in cells}
    rows = assemble(cats, cells, meta, names)
    earlier_d = None
    if earlier:
        e_cells, e_prov = dvv_cells(earlier, by_suite["dvv"])
        e_rows = [{"name": display_name(m), **{k: v["skill"] for k, v in cs.items()}} for m, cs in e_cells.items()]
        e_rows.sort(key=lambda r: -statistics.fmean(r.get(k) or 0 for k in ("dvv_series", "dvv_params")))
        earlier_d = {"rows": e_rows, "dataset": e_prov["dataset"]}
        prov_rows.append(("Earlier dv/v runs", e_prov["run"]))
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out.mkdir(parents=True, exist_ok=True)
    page = out / "index.html"
    page.write_text(render(cats, rows, {"rows": prov_rows, "built": built}, earlier_d))
    (out / "results.json").write_text(json.dumps({"built": built, "categories": cats, "models": rows}, indent=1, default=str))
    return page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dvv", nargs="+", type=Path, required=True, help="dv/v run(s) on the current dataset")
    ap.add_argument("--agentseismo", type=Path, help="AgentSeismo run")
    ap.add_argument("--earlier", nargs="+", type=Path, help="dv/v runs on the earlier dataset (shown apart)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(build(a.dvv, a.agentseismo, a.earlier, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
