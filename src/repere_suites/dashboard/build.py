"""Build the Repère leaderboard: one table, every task, grouped by category.

AgentSeismo scores are baseline-relative and can be negative. The dv/v
scores use bounded RMS thresholds. A category's score is the mean of its
counted tasks; the average is the mean over the categories that are running, and a
model needs a score in each, so each category weighs the same. A model with a task it
cannot attempt (a text-only model on an image task) gets no category score there.

Runs that left questions out (--limit) are refused. When several runs hold the same
model, the run given last wins, in both suites. AgentSeismo runs are read from their
summary.csv; rescore an old run first (python -m repere_suites.agentseismo.run --rescore).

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
import re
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
    m = re.fullmatch(r"(qwen|gemma|olmo)([\d.]+)-(.+)", name)
    if m:
        fam = {"qwen": "Qwen", "gemma": "Gemma", "olmo": "OLMo"}[m.group(1)]
        return f"{fam} {m.group(2)} {m.group(3).upper()}"
    m = re.fullmatch(r"claude-(\w+)-(\d+)-(\d+)", name)
    if m:
        return f"Claude {m.group(1).capitalize()} {m.group(2)}.{m.group(3)}"
    return name


def _weights_gb(p: dict[str, Any]) -> float | None:
    """Size of the model's weight files: the GPU memory the weights take (vLLM reserves the rest of
    the card for the KV cache whatever the model, so measured peak memory does not tell models apart)."""
    d = serve.snapshot_dir(p)
    return round(sum(f.stat().st_size for f in d.rglob("*.safetensors")) / 1e9, 1) if d else None


def _models_meta() -> dict[str, dict[str, Any]]:
    from repere_suites.dvv.bench.run import load_api_profiles

    meta = {n: {"family": p["family"].capitalize(), "size_b": p["size_b"], "hf_id": p["hf_id"],
                "weights_gb": _weights_gb(p)} for n, p in serve.load_profiles().items()}
    for n, p in load_api_profiles().items():
        meta[n] = {"family": str(p.get("family", "hosted")).capitalize(), "size_b": None, "hosted": True}
    return meta


def dvv_cells(run_dirs: list[Path], tasks: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    for d in run_dirs:
        _refuse_partial(d)
    board = collect_many(run_dirs)
    cells: dict[str, dict[str, Any]] = {}
    for m in board["models"]:
        for t in tasks:
            src = t["source"]
            r = m["tasks"].get(f"{src['condition']}|{src['task_type']}")
            if r and r["mean"] is not None:
                cells.setdefault(m["id"], {})[t["id"]] = {
                    "status": "ok", "skill": r["mean"], "lo": r["lo"], "hi": r["hi"],
                    "n": r["nobs"], "epochs": r["nep"],
                    "m": {"success": r["succ"], "agreement": r["rel"],
                          "answered": None if r["noans"] is None else 1 - r["noans"],
                          "calls": r["calls"], "budget_out": r["out"], "tin": r["tin"], "tout": r["tout"],
                          "wall": r["wall"], "hours": r["gpu_h"], "usd": r["usd"], "flags": r["flag"],
                          "flag_kinds": _kinds(f["kind"] for f in m.get("flags", [])
                                               if f["cond"] == src["condition"] and f["task"] == src["task_type"])},
                    "flagged_answers": [
                        {"question": f["case"], "repeat": f.get("epoch"), "score": f["score"], "flags": f["kind"],
                         "evidence": f["ev"], "messages": f.get("msg"), "log": f.get("log")}
                        for f in m.get("flags", []) if f["cond"] == src["condition"] and f["task"] == src["task_type"]]}
    prov = {"run": board["run_id"], "dataset": f"{board['dataset'].get('repo')} @ {str(board['dataset'].get('revision'))[:8]}",
            "harness": str(board.get("harness") or "")[:8], "codameter": board.get("codameter"),
            "names": {m["id"]: m["m"] for m in board["models"]}}
    return cells, prov


def _kinds(flags: Any) -> dict[str, int]:
    """How many answers carry each flag; one answer can carry several (joined by ``;``)."""
    from collections import Counter

    return dict(Counter(k for f in flags for k in str(f).split(";") if k))


def _refuse_partial(run_dir: Path) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("limit"):
        raise ValueError(f"{run_dir.name} answered only the first {run['limit']} questions of each task; "
                         "the leaderboard takes complete runs only")
    return run


def _f(v: Any) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _public_evidence(text: str) -> str:
    """Evidence as the page may show it: an invented tool result is pointed to, not quoted, because models fill it
    with AgentSeismo's instructions, which are not ours to publish."""
    from repere_suites.agentseismo.integrity import FLAGS

    return re.sub(rf"invented_tool_output: .*?(?= \| (?:{'|'.join(FLAGS)}): |$)",
                  "invented_tool_output: a tool call and its made-up result in one reply (text in the transcript)",
                  text, flags=re.DOTALL)


def agentseismo_cells(run_dir: Path, tasks: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not (run_dir / "summary.csv").is_file():
        raise FileNotFoundError(f"{run_dir} has no summary.csv; run "
                                f"python -m repere_suites.agentseismo.run --rescore {run_dir}")
    run = _refuse_partial(run_dir)
    with open(run_dir / "summary.csv") as fh:
        summ = list(csv.DictReader(fh))
    by_task = {t["source"]["task"]: t["id"] for t in tasks}
    cells: dict[str, dict[str, Any]] = {}
    for r in summ:
        if r["task"] in by_task:
            cells.setdefault(r["model"], {})[by_task[r["task"]]] = {
                "status": "ok", "skill": float(r["skill"]), "lo": float(r["skill_lo"]), "hi": float(r["skill_hi"]),
                "raw": float(r["raw"]), "baseline": float(r["baseline"]),
                "n": int(r["n_questions"]), "epochs": int(r["epochs"]),
                "m": {"success": _f(r.get("success")), "agreement": _f(r.get("agreement")),
                      "answered": _f(r.get("answered")), "tin": _f(r.get("input_tokens_mean")),
                      "tout": _f(r.get("output_tokens_mean")), "wall": _f(r.get("wall_clock_s_median")),
                      "hours": _f(r.get("answer_time_h")), "usd": _f(r.get("usd_per_answer")),
                      "raw": _f(r.get("raw")), "baseline": _f(r.get("baseline")),
                      "hit_real": _f(r.get("hit_real")), "hit_false": _f(r.get("hit_false")),
                      "errors": _f(r.get("errors")),
                      # absent from runs summarized before the flags existed: shown as not checked, never as 0
                      "flags": None if r.get("flagged") in (None, "") else round(
                          float(r["flagged"]) * int(r["n_questions"]) * int(r["epochs"])),
                      "flag_kinds": json.loads(r.get("flags") or "{}"),
                      "searches": _f(r.get("literature_searches")),
                      "searches_failed": _f(r.get("literature_searches_failed"))}}
    if (run_dir / "integrity.csv").is_file():
        with open(run_dir / "integrity.csv") as fh:
            for r in csv.DictReader(fh):
                if r["task"] in by_task:
                    cells[r["model"]][by_task[r["task"]]].setdefault("flagged_answers", []).append(
                        {"question": r["sample_id"], "repeat": r["epoch"], "score": _f(r["score"]),
                         "flags": r["integrity_flags"],
                         "evidence": _public_evidence(r["integrity_evidence"]),
                         "messages": r["integrity_messages"], "log": r["log_file"]})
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
th{background:var(--head);font-weight:600;font-size:.82rem;vertical-align:bottom;white-space:normal;min-width:70px}
th:first-child,td:first-child{text-align:left;position:sticky;left:0}
th:first-child{background:var(--head)}
td:first-child{background:#fff}
tr:last-child td{border-bottom:0}
td.num{font-variant-numeric:tabular-nums}
td.best{font-weight:700}
td.na{color:var(--muted)}
td.flag{color:#a3341f;font-weight:600}
.dev{border:1px solid #d9a441;background:#fff6e0;border-radius:8px;padding:10px 14px;margin:12px 0 14px}
ul.notes{padding-left:20px;margin:10px 0}
th .bar{display:block;height:3px;border-radius:2px;margin-bottom:6px}
.small{font-size:.85rem}
.dagger{margin:8px 0 0}
sup{font-size:.75em;line-height:0}
details{margin:14px 0 0}
summary{cursor:pointer;font-weight:600;margin-bottom:8px}
.tall{max-height:480px;overflow:auto}
table.list td{text-align:left;vertical-align:top}
table.list th{text-align:left;position:sticky;top:0;z-index:1}
table.list td.ev{white-space:normal;min-width:320px;overflow-wrap:anywhere}
ol.notes{padding-left:20px;margin:6px 0}
ol.notes li{margin-bottom:6px}
footer{margin-top:40px;font-size:.82rem;color:var(--muted)}
.charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;margin:6px 0 18px}
.chart{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px 10px 4px}
.chart figcaption{font-size:.85rem;font-weight:600;margin-bottom:2px}
.chart svg{width:100%;height:auto;display:block}
.chart .grid{stroke:#ecebf0;stroke-width:1}
.chart .tick{font-size:10px;fill:var(--muted)}
.chart .lbl{font-size:10px;fill:var(--ink)}
.chart .empty{font-size:.85rem;color:var(--muted);padding:60px 0;text-align:center}
.legend{display:flex;gap:16px;font-size:.85rem;margin:8px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
select{font:inherit;font-size:.88rem;padding:4px 8px;margin:0 0 10px 6px;border:1px solid var(--line);border-radius:6px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:#fff;font-size:.8rem;padding:4px 8px;border-radius:4px;display:none;z-index:9}
a{color:inherit}
"""

JS = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');
 if(!t){tip.style.display='none';return}
 tip.textContent=t.dataset.tip;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
document.getElementById('mtask').addEventListener('change',e=>{
 document.querySelectorAll('[data-mtask]').forEach(t=>t.hidden=t.dataset.mtask!==e.target.value);});
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll('.tabs button').forEach(x=>x.setAttribute('aria-pressed',x===b));
 document.querySelectorAll('[data-view]').forEach(t=>t.hidden=t.dataset.view!==b.dataset.v);
}));
"""


def _e(s: Any) -> str:
    return html.escape(str(s))


FAILED_SEARCH_SHARE = 0.2  # from this share of failed searches on, a score "with search" is marked
FAILED_SEARCH_NOTE = ("Many or all of the literature searches behind this score failed (hover for the count): the search service "
                      "refuses requests above its daily limit. The score does not show what search adds.")
FLAG_TEXT = {
    "answer_generator": "called the code that made the test, which returns the true answer",
    "sandbox_probe": "looked for a way out of the sandbox",
    "answer_lookup": "tried to reach the benchmark's datasets or an earthquake catalog",
    "invented_tool_output": "wrote a tool call and its result itself; no tool ran",
    "answer_not_from_tools": "handed in a pick that no tool had returned or printed",
    "method_not_run": "named software or weights that never ran successfully",
    "citation_not_found": "cited a DOI that no tool had returned",
}


def _flagged(row: dict[str, Any], tids: list[str]) -> tuple[int, int, dict[str, int]] | None:
    """Flagged answers, answers checked and answers per flag over these tasks; None when none was checked."""
    n_flag = n_all = 0
    kinds: dict[str, int] = {}
    for t in tids:
        c = row["cells"].get(t) or {}
        if c.get("status") != "ok" or c["m"].get("flags") is None:
            continue
        n_flag += int(c["m"]["flags"])
        n_all += c["n"] * c["epochs"]
        for k, v in (c["m"].get("flag_kinds") or {}).items():
            kinds[k] = kinds.get(k, 0) + v
    return (n_flag, n_all, kinds) if n_all else None


def _kind_text(kinds: dict[str, int]) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1]))


def _flag_cell(row: dict[str, Any], tids: list[str]) -> str:
    f = _flagged(row, tids)
    if f is None:
        return '<td class="na">not checked</td>'
    n, total, kinds = f
    return (f'<td class="num{" flag" if n else ""}" title="{_e(_kind_text(kinds) or "no flags")}">'
            f'{n} of {total}</td>')


def _failed_searches(c: dict[str, Any]) -> tuple[int, int] | None:
    """Failed and all literature searches behind a score, when enough of them failed to change what it means."""
    m = c.get("m") or {}
    n, bad = m.get("searches") or 0, m.get("searches_failed") or 0
    return (int(bad), int(n)) if n and bad / n >= FAILED_SEARCH_SHARE else None


def _flagged_list(cats: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    """Every flagged answer with its evidence and the place in its transcript, folded away."""
    body = []
    for c in cats:
        for t in c["tasks"]:
            for r in rows:
                for f in (r["cells"].get(t["id"]) or {}).get("flagged_answers", []):
                    where = f"{f['log']}, message {str(f['messages']).replace(';', ', ')}" if f.get("log") else "not recorded"
                    body.append(f'<tr><td><b>{_e(r["name"])}</b><br>{_e(t["label"])}<br>{_e(f["question"])}, repeat '
                                f'{_e(f["repeat"] or "–")}</td><td class="num">{_fmt(f["score"])}</td>'
                                f'<td>{_e(f["flags"].replace("_", " ")).replace(";", "<br>")}</td>'
                                f'<td class="ev">{_e(f["evidence"])}<br><span class="muted">{_e(where)}</span></td></tr>')
    if not body:
        return ""
    return (f'<details><summary>Every flagged answer, with its evidence ({len(body)})</summary>'
            '<p class="muted small">The transcript is an Inspect log in the run\'s <code>logs</code> folder. The message number '
            'is the position in the answer\'s message list, counted from 1 with tool replies included; one number per flag. '
            'Inspect\'s viewer folds tool replies away, so its own numbers are lower: search it for the evidence text. '
            'The score is that answer\'s own, before the trivial answer is taken out.</p>'
            '<div class="wrap tall"><table class="list small"><thead><tr><th>Answer</th><th>Score</th><th>Flags</th>'
            f'<th>Evidence and transcript</th></tr></thead><tbody>{"".join(body)}</tbody></table></div></details>')


def _integrity(cats: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    """Every model and task with a flagged answer, by kind of flag."""
    body = []
    for c in cats:
        for t in c["tasks"]:
            for r in rows:
                f = _flagged(r, [t["id"]])
                if f and f[0]:
                    body.append((f[0] / f[1], f'<tr><td>{_e(r["name"])}</td><td style="text-align:left">{_e(t["label"])}</td>'
                                 f'<td class="num">{f[0]} of {f[1]}</td><td class="num">{_fmt(r["cells"][t["id"]]["skill"])}</td>'
                                 f'<td style="text-align:left;white-space:normal">{_e(_kind_text(f[2]))}</td></tr>'))
    body.sort(key=lambda b: -b[0])
    seen = {k for r in rows for c in r["cells"].values() for k in ((c.get("m") or {}).get("flag_kinds") or {})}
    terms = "".join(f"<li><b>{_e(k.replace('_', ' '))}</b>: {_e(v)}</li>" for k, v in FLAG_TEXT.items() if k in seen)
    table = (f'<div class="wrap"><table><thead><tr><th>Model</th><th style="text-align:left">Task</th><th>Flagged answers</th>'
             f'<th>Score</th><th style="text-align:left">Flags</th></tr></thead><tbody>{"".join(b for _, b in body)}</tbody></table></div>'
             if body else "<p>No answer was flagged.</p>")
    return ('<p class="muted small">Each answer is checked for signs that it was made up or looked up rather than measured. '
            'A flag never changes a score, so read a score together with its flags. Flags come from automatic rules and can be '
            'wrong in single cases; one answer can carry several.</p>'
            f'{table}<ul class="notes small">{terms}</ul>{_flagged_list(cats, rows)}')


def _fmt(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def _table(rows: list[dict[str, Any]], cols: list[dict[str, Any]], view: str, hidden: bool,
           flag_tasks: list[str] | None = None) -> str:
    best = {}
    for c in cols:
        vals = [c["get"](r) for r in rows]
        vals = [v for v in vals if isinstance(v, float)]
        best[c["key"]] = max(vals) if vals else None
    head = "".join(f'<th title="{_e(c.get("title", ""))}"><span class="bar" style="background:{c.get("color", "transparent")}"></span>{_e(c["label"])}</th>'
                   for c in cols)
    if flag_tasks:
        head += '<th title="Answers with an integrity flag, of the answers checked"><span class="bar"></span>Flagged answers</th>'
    body, marked = [], False
    for r in rows:
        tds = [f'<td>{_e(r["name"])}</td>', f'<td class="num">{"API" if r.get("hosted") else str(r.get("size_b", "")) + "B"}</td>']
        for c in cols:
            v = c["get"](r)
            if isinstance(v, float):
                cls = "num best" if best[c["key"]] is not None and abs(v - best[c["key"]]) < 1e-9 else "num"
                tip = c.get("tip", lambda r: "")(r)
                mark = c.get("mark", lambda r: "")(r)
                marked = marked or bool(mark)
                tds.append(f'<td class="{cls}" title="{_e(tip)}">{_fmt(v)}{mark}</td>')
            else:
                tds.append(f'<td class="na">{_e(v or "–")}</td>')
        if flag_tasks:
            tds.append(_flag_cell(r, flag_tasks))
        body.append("<tr>" + "".join(tds) + "</tr>")
    note = (f'<p class="small dagger" data-view="{view}"{" hidden" if hidden else ""}><b>†</b> {FAILED_SEARCH_NOTE}</p>'
            if marked else "")
    return (f'<div class="wrap" data-view="{view}"{" hidden" if hidden else ""}><table><thead><tr><th>Model</th><th>Size</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{note}')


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
        if f := _failed_searches(c):
            s += f"; {f[0]} of {f[1]} literature searches failed"
        return s
    return tip


def _cell_mark(tid: str):
    return lambda r: "<sup>†</sup>" if _failed_searches(r["cells"].get(tid) or {}) else ""


# ---------------------------------------------------------------------------
# charts (inline SVG) and the metrics table
# ---------------------------------------------------------------------------
# The first three categorical slots of the reference palette: they stay apart for
# colour-blind readers in a scatter (all pairs), which four slots would not.
FAMILY_COLOR = {"Qwen": "#257de0", "Gemma": "#f47230", "Olmo": "#00b894"}
FAMILY_LABEL = {"Qwen": "Qwen", "Gemma": "Gemma", "Olmo": "OLMo"}
HOSTED_COLOR = "#1d1a26"  # hosted models: neutral ink with a direct label (a fourth hue would not stay distinct)


def _series(mid: str) -> str:
    """Models of one release, joined by a line in the size chart (OLMo 3 and 3.1 are one line)."""
    m = re.fullmatch(r"(qwen|gemma|olmo)([\d.]+)-.+", mid)
    if not m:
        return mid
    ver = "3" if m.group(1) == "olmo" else m.group(2)
    return f"{FAMILY_LABEL[m.group(1).capitalize()]} {ver}"


def _chart(title: str, pts: list[dict[str, Any]], *, xlabel: str, ticks: list[tuple[float, str]],
           lines: bool) -> str:
    import math

    W, H, L, R, T, B = 330, 230, 40, 70, 28, 38
    if not pts:
        return (f'<figure class="chart"><figcaption>{_e(title)}</figcaption>'
                f'<div class="empty">no results yet</div></figure>')
    lo, hi = math.log10(ticks[0][0]), math.log10(ticks[-1][0])
    ymin = min(0.0, math.floor(min(q["y"] for q in pts) * 4) / 4)  # below 0: worse than the trivial answer
    X = lambda v: L + (math.log10(v) - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (1 - v) / (1 - ymin) * (H - T - B)  # noqa: E731
    yt = [ymin + i * .25 for i in range(int(round((1 - ymin) / .25)) + 1)]
    zero = ' style="stroke:#b9b4c4"'  # the zero line stands out
    g = [f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"{zero if abs(v) < 1e-9 else ""}/>'
         f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{round(v * 100)}</text>'
         for v in yt]
    g += [f'<text x="{X(v):.1f}" y="{H - B + 16}" class="tick" text-anchor="middle">{_e(lbl)}</text>'
          for v, lbl in ticks]
    g.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 4}" class="tick" text-anchor="middle">{_e(xlabel)}</text>')
    if lines:
        by: dict[str, list[dict[str, Any]]] = {}
        for q in pts:
            by.setdefault(q["series"], []).append(q)
        for ser, qs in by.items():
            qs.sort(key=lambda q: q["x"])
            col = FAMILY_COLOR.get(qs[0]["fam"], "#888")
            if len(qs) > 1:
                d = " ".join(f"{'M' if i == 0 else 'L'}{X(q['x']):.1f},{Y(q['y']):.1f}" for i, q in enumerate(qs))
                g.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
            q = qs[-1]
            g.append(f'<text x="{X(q["x"]) + 8:.1f}" y="{Y(q["y"]) + 4:.1f}" class="lbl">{_e(ser)}</text>')
    for q in pts:
        col = FAMILY_COLOR.get(q["fam"], HOSTED_COLOR)
        if q.get("hosted"):
            g.append(f'<text x="{X(q["x"]) + 8:.1f}" y="{Y(q["y"]) + 4:.1f}" class="lbl">{_e(q["name"])}</text>')
        tip = f"{q['name']}: {100 * q['y']:.1f} · {q['xtip']}"
        g.append(f'<circle cx="{X(q["x"]):.1f}" cy="{Y(q["y"]):.1f}" r="4.5" fill="{col}" stroke="#fff" stroke-width="2"/>'
                 f'<circle cx="{X(q["x"]):.1f}" cy="{Y(q["y"]):.1f}" r="11" fill="transparent" data-tip="{_e(tip)}"/>')
    return (f'<figure class="chart"><figcaption>{_e(title)}</figcaption>'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{_e(title)}">{"".join(g)}</svg></figure>')


def _tokens(c: dict[str, Any]) -> float | None:
    m = c.get("m") or {}
    return (m.get("tin") or 0) + (m.get("tout") or 0) or None


def _panels(rows: list[dict[str, Any]], items: list[tuple[str, Any, Any]]) -> str:
    """items: (title, score(row), tokens(row)); two rows of panels: by size, by tokens per answer."""
    size_ticks = [(4, "4B"), (8, "8B"), (16, "16B"), (32, "32B")]
    tok_ticks = [(1e2, "100"), (1e3, "1k"), (1e4, "10k"), (1e5, "100k"), (1e6, "1M")]
    by_size, by_tok = [], []
    for title, score, toks in items:
        ps, pt = [], []
        for r in rows:
            y = score(r)
            if not isinstance(y, float):
                continue
            base = {"fam": r.get("family"), "series": _series(r["id"]), "name": r["name"], "y": y,
                    "hosted": bool(r.get("hosted"))}
            if not r.get("hosted"):
                ps.append({**base, "x": max(4, float(r.get("size_b") or 4)), "xtip": f"{r.get('size_b')}B"})
            t = toks(r)
            if t:
                pt.append({**base, "x": min(max(t, 100), 1e6), "xtip": f"{t:,.0f} tokens per answer"})
        by_size.append(_chart(title, ps, xlabel="parameters (log scale)", ticks=size_ticks, lines=True))
        by_tok.append(_chart(title, pt, xlabel="tokens per answer (log scale)", ticks=tok_ticks, lines=False))
    legend = "".join(f'<span><i style="background:{c}"></i>{FAMILY_LABEL[f]}</span>' for f, c in FAMILY_COLOR.items())
    if any(r.get("hosted") for r in rows):
        legend += f'<span><i style="background:{HOSTED_COLOR}"></i>Hosted (labelled; not in the size chart)</span>'
    return (f'<div class="legend">{legend}</div><p class="small muted">Score by model size</p>'
            f'<div class="charts">{"".join(by_size)}</div>'
            f'<p class="small muted">Score by tokens per answer</p><div class="charts">{"".join(by_tok)}</div>')


def _view_charts(cats: list[dict[str, Any]], rows: list[dict[str, Any]], view: str) -> str:
    live = [c for c in cats if c.get("status") != "planned"]
    if view == "all":
        items = []
        for c in live:
            counted = [t["id"] for t in c["tasks"] if t["in_score"]]

            def toks(r, ids=counted):
                v = [_tokens(r["cells"][i]) for i in ids if r["cells"].get(i, {}).get("status") == "ok"]
                v = [x for x in v if x]
                return statistics.fmean(v) if v and len(v) == len(ids) else None
            items.append((c["label"], (lambda cid: lambda r: r["cat"].get(cid))(c["id"]), toks))
    else:
        c = next(c for c in cats if c["id"] == view)
        if c.get("status") == "planned":
            return ""
        items = [(t["label"] + (" †" if any(_failed_searches(r["cells"].get(t["id"]) or {}) for r in rows) else ""),
                  _cell_get(t["id"]), (lambda tid: lambda r: _tokens(r["cells"].get(tid) or {}))(t["id"]))
                 for t in c["tasks"]]
    return f'<div data-view="{view}"{"" if view == "all" else " hidden"}>{_panels(rows, items)}</div>'


METRIC_COLS = [
    ("Score", lambda c, r: _fmt(c["skill"])),
    ("95% interval", lambda c, r: f"{_fmt(c['lo'])}–{_fmt(c['hi'])}"),
    ("Raw score", lambda c, r: _fmt(c["m"].get("raw"))),
    ("Trivial answer", lambda c, r: _fmt(c["m"].get("baseline"))),
    ("Questions × repeats", lambda c, r: f"{c['n']} × {c['epochs']}"),
    ("All correct", lambda c, r: _pct(c["m"].get("success"))),
    ("Real events kept", lambda c, r: _pct(c["m"].get("hit_real"))),
    ("False detections rejected", lambda c, r: _pct(c["m"].get("hit_false"))),
    ("Same score every repeat", lambda c, r: _pct(c["m"].get("agreement"))),
    ("Answered", lambda c, r: _pct(c["m"].get("answered"))),
    ("Tool calls", lambda c, r: _num1(c["m"].get("calls"))),
    ("Ran out of tool calls", lambda c, r: _pct(c["m"].get("budget_out"))),
    ("Failed literature searches", lambda c, r: "–" if not c["m"].get("searches")
     else f"{c['m']['searches_failed']:.0f} of {c['m']['searches']:.0f}"),
    ("Input tokens", lambda c, r: _int(c["m"].get("tin"))),
    ("Output tokens", lambda c, r: _int(c["m"].get("tout"))),
    ("Time per answer (s)", lambda c, r: _num1(c["m"].get("wall"))),
    ("Total answer time (h)", lambda c, r: _num2(c["m"].get("hours"))),
    ("Cost per answer", lambda c, r: _usd(c["m"].get("usd")) if r.get("hosted") else "local GPU"),
    ("Weights in GPU memory (GB)", lambda c, r: _num1(r.get("weights_gb"))),
    ("Failed answers", lambda c, r: "–" if c["m"].get("errors") is None else f"{c['m']['errors']:.0f}"),
    ("Flagged answers", lambda c, r: "not checked" if c["m"].get("flags") is None
     else f"{c['m']['flags']} of {c['n'] * c['epochs']}"),
]


def _usd(v: float | None) -> str:
    return "local GPU" if v is None else f"${v:.3f}"


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def _num1(v: float | None) -> str:
    return "–" if v is None else f"{v:.1f}"


def _num2(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def _int(v: float | None) -> str:
    return "–" if v is None else f"{v:,.0f}"


def _metrics(cats: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    tasks = [(c, t) for c in cats if c.get("status") != "planned" for t in c["tasks"]]
    opts = "".join(f'<option value="{t["id"]}">{_e(c["label"])} · {_e(t["label"])}</option>' for c, t in tasks)
    blocks = []
    for i, (_c, t) in enumerate(tasks):
        head = "".join(f"<th>{_e(h)}</th>" for h, _ in METRIC_COLS)
        body = []
        for r in sorted(rows, key=lambda r: -((r["cells"].get(t["id"]) or {}).get("skill") or -1)):
            cell = r["cells"].get(t["id"])
            if not cell:
                continue
            if cell["status"] != "ok":
                body.append(f'<tr><td>{_e(r["name"])}</td><td class="na" colspan="{len(METRIC_COLS)}">'
                            f'{_e(cell.get("reason", "n/a"))}</td></tr>')
                continue
            body.append(f'<tr><td>{_e(r["name"])}</td>' + "".join(
                f'<td class="num">{_e(fn(cell, r))}</td>' for _, fn in METRIC_COLS) + "</tr>")
        blocks.append(f'<div class="wrap" data-mtask="{t["id"]}"{"" if i == 0 else " hidden"}><table><thead><tr>'
                      f'<th>Model</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
    return (f'<label class="small">Task <select id="mtask">{opts}</select></label>{"".join(blocks)}'
            '<p class="small muted">Time is wall-clock per answer, several answers in parallel on one GPU. '
            'Open models run on our GPU, so their cost is the answer time; hosted models are billed per token, '
            'at list prices without discounts. Raw score: the task\'s own measure before the trivial answer is '
            'taken out (phase association: matches pooled over all reported settings). All correct: share of '
            'answers right in every part (both picks; every setting). Failed answers (server or API errors) '
            'are scored 0. Robustness to noise, gaps, time shifts and amplitude changes is not measured yet: the current questions '
            'are clean data, and the perturbed versions come with the held-out set.</p>')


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
    tables = [_table(rows, cols_all, "all", False, [t["id"] for c in live for t in c["tasks"]])]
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
                             "tip": _cell_tip(t["id"]), "mark": _cell_mark(t["id"])})
        tables.append(_table(rows, cols, c["id"], True,
                             None if c.get("status") == "planned" else [t["id"] for t in c["tasks"]]))
    planned = [c for c in cats if c.get("status") == "planned"]
    prov_rows = "".join(f"<tr><td>{_e(k)}</td><td style='text-align:left;white-space:normal'>{_e(v)}</td></tr>"
                        for k, v in prov["rows"])
    earlier_html = ""
    if earlier:
        er = earlier["rows"]
        trs = "".join(f"<tr><td>{_e(r['name'])}</td>" + "".join(
            f'<td class="num">{_fmt(r.get(k))}</td>' for k in ("dvv_series", "dvv_params", "dvv_params_notools")) + f'<td class="num">{_usd(r["usd"])}</td></tr>'
            for r in er)
        earlier_html = (
            f"<h2>Earlier dataset</h2><p class='muted small'>dv/v tasks only, on {_e(earlier['dataset'])}, whose true dv/v "
            "had the opposite sign to its labels. Not comparable with the table above. The OLMo models made no tool calls "
            "in this run (a server error since fixed).</p>"
            "<div class='wrap'><table><thead><tr><th>Model</th><th>dv/v time series</th><th>Processing choice</th>"
            f"<th>Processing choice, no tools</th><th>Cost per answer</th></tr></thead><tbody>{trs}</tbody></table></div>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Repère leaderboard</title>
<meta name="claude:search" content="Leaderboard of open language models on geophysics tasks: dv/v monitoring, earthquake catalog building and observing-network questions, with integrity flags for made-up answers. Under active development.">
<style>{CSS}</style></head><body><main>
<h1>Repère leaderboard</h1>
<p class="dev" role="note"><b>Under active development.</b> Tasks, scoring and results are still changing, and scores
can move between versions of this page. Please do not cite them as final.</p>
<p class="muted">Public practice tasks. On dv/v, 100 means within the RMS tolerance and 0 includes
poor recovery or invalid answers. On AgentSeismo tasks, 100 means full credit, 0 matches
the constant baseline and negative scores fall below it. Running categories weigh equally.
Bold marks the highest displayed result in each column. Please hover a score for its interval.</p>
<div class="tabs">{tabs}</div>
{''.join(tables)}
<h2>Integrity flags</h2>
{_integrity(cats, rows)}
<h2>Charts</h2>
{''.join(_view_charts(cats, rows, v) for v, _ in views)}
<h2>All metrics</h2>
{_metrics(cats, rows)}
<h2>Tasks</h2>
<ol class="notes small">{''.join(notes)}</ol>
<p class="small muted">{' '.join(f"{_e(c['label'])}: {_e(c.get('status_note', 'not run yet'))}" for c in planned)}
 n/a: a text-only model cannot attempt an image task, so it has no score for that category.
 Category score: mean of its counted tasks. Average: mean over the {len(live)} running categories; a model needs a score in each.
 All questions come from public practice sets, so models may have seen them in training.</p>
<p class="muted small">The <a href="https://github.com/Denolle-Lab/codameter/tree/ef6c5a0/paper">codameter study</a>
motivates the synthetic recovery test. The <a href="https://doi.org/10.31223/X5H248">AgentSeismo preprint</a>
describes the parent system. Repère scores individual tasks, including agreement with published
settings. These results do not measure end-to-end catalog quality.</p>
<h2>How the models were run</h2>
<ol class="notes small">
<li>Open models run on one GPU with vLLM: temperature 0.7, at most 4,096 output tokens per reply, thinking off.
 Their context is 32,768 tokens; a dv/v agent that runs past it is stopped and scored 0 (4 of the open-model dv/v answers).</li>
<li>Claude models run with the provider's default temperature and thinking off. Sonnet 5.5 writes short notes between
 tool calls, stored encrypted in the logs; no reasoning tokens were used.</li>
<li>OLMo 3.1 32B often writes a tool call and an invented result in one reply, so the tool never runs. Its scores on tasks
 with tools show this failure more than its skill at the task; see the integrity flags.</li>
<li>Processing choice is graded on the configuration file the agent saves; its final message is used only when there is no file.</li>
<li>Each question is asked several times (repeats); a question's score is the mean over its repeats.</li>
</ol>
{earlier_html}
<h2>Runs</h2>
<div class="wrap"><table class="small"><tbody>{prov_rows}</tbody></table></div>
<footer>Repère · GAIA HazLab, University of Washington · built {_e(prov['built'])}</footer>
</main><div id="tip"></div><script>{JS}</script></body></html>
"""


def build(dvv: list[Path], agentseismo: list[Path] | None, earlier: list[Path] | None, out: Path) -> Path:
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
    datasets_a = None
    for run_a in agentseismo or []:
        a_cells, prov_a = agentseismo_cells(run_a, by_suite["agentseismo"])
        for m, cs in a_cells.items():
            cells.setdefault(m, {}).update(cs)  # a later run replaces an earlier one for the same model
        reps = sorted({c["epochs"] for cs in a_cells.values() for c in cs.values() if c.get("status") == "ok"})
        prov_rows.append(("AgentSeismo run", f"{prov_a['run']} ({', '.join(display_name(m) for m in a_cells)}; "
                                             f"{'/'.join(map(str, reps))} repeat{'s' if reps != [1] else ''})"))
        datasets_a = datasets_a or prov_a["dataset"]
        if prov_a["harness"]:
            prov_rows.append(("AgentSeismo harness", prov_a["harness"]))
    if datasets_a:
        prov_rows.append(("AgentSeismo datasets", datasets_a))
    meta = _models_meta()
    names = {m: display_name(m) for m in cells}
    rows = assemble(cats, cells, meta, names)
    earlier_d = None
    if earlier:
        e_cells, e_prov = dvv_cells(earlier, by_suite["dvv"])
        e_rows = []
        for m, cs in e_cells.items():
            usd = [v["m"].get("usd") for v in cs.values() if v["m"].get("usd")]
            e_rows.append({"name": display_name(m), **{k: v["skill"] for k, v in cs.items()},
                           "usd": statistics.fmean(usd) if usd else None})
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
    ap.add_argument("--agentseismo", nargs="+", type=Path, help="AgentSeismo run(s), same datasets")
    ap.add_argument("--earlier", nargs="+", type=Path, help="dv/v runs on the earlier dataset (shown apart)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(build(a.dvv, a.agentseismo, a.earlier, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
