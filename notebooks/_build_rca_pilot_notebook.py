"""Generator for the RCA pilot results notebook.

Run once to (re)generate ``04_rca_pilot_results.ipynb``::

    pixi run -e rca python notebooks/_build_rca_pilot_notebook.py

The notebook reads one run directory written by
``python -m repere_suites.rca.bench.runner`` (see
``src/repere_suites/rca/bench/runner.py`` and ``report.py``). It is saved
without outputs: run directories hold prompts and private reference values,
so executed notebooks must stay under ``$REPERE_EVAL_DATA_DIR`` and never be
committed (``docs/holdout_policy.md``).

To check that the notebook runs end to end against a run directory, without
touching the committed file::

    RCA_RUN_DIR=<run dir> pixi run -e rca python notebooks/_build_rca_pilot_notebook.py \\
        --execute [--executed-out <path outside git>]

This script is checked in so the notebook is reproducible.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_NAME = "04_rca_pilot_results.ipynb"


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


CELLS = [
    md(
        """\
# RCA pilot — results of one benchmark run

This notebook reads **one run directory** of the RCA benchmark
(`src/repere_suites/rca/bench/`) and shows what is in it:

1. Locate the run directory and print the SYNTHETIC warnings.
2. Provenance: harness commit, model id and revision, dataset content hash,
   knowledge-base (KG) version.
3. Per-condition summary (`summary.csv`, written by `report.write_outputs`).
4. Failures (`failures.csv`) and failure reasons by condition.
5. Per-case score pivot.
6. The PNG plots in `plots/` (written by `report.plot_run`).
7. One example: prompt, response, retrieved evidence, comparison to the reference.
8. Tool calls made under condition E5, if any.

The notebook only reads files; it does not call a model or the retriever.

**Read before interpreting any number.** The pilot dataset is the synthetic
development fixture (`bench/fixture.py`, 5 invented cases) and the knowledge
base is the mock Atlas (`bench/mock_corpus.py`). Numbers from such a run are
checks of the harness, not research findings. A run made with
`--model mockllm` (offline) contains placeholder responses only, so every
scored answer is `unparseable_answer`.

| Status | Item |
| --- | --- |
| Verified | Offline run (`mockllm`) on the synthetic fixture, all six conditions E0–E5; this notebook executes against it. |
| Reported, not re-checked here | Live smoke test against the local vLLM endpoint (`config/rca/endpoints.yaml`, endpoint `local`) on the synthetic fixture, with `max_tokens` 8192 in `config/rca/pilot.yaml`. A run directory without `run.json` (still running) is skipped. |
| Planned | Real held-out cases (Hugging Face private dataset), real Atlas retrieval, more models. |

**Where the data live.** Run directories are written to
`$REPERE_EVAL_DATA_DIR/runs/<experiment_id>/<run_id>/` (default
`data/private/`, gitignored). They contain prompts and private reference
values. Do not commit an executed copy of this notebook
(`docs/holdout_policy.md`); clear outputs before saving.
"""
    ),
    md(
        """\
## 1. Locate the run directory

Order of precedence:

1. `RCA_RUN_DIR` (environment variable), a full path to one run directory.
2. Otherwise the newest run under
   `$REPERE_EVAL_DATA_DIR/runs/rca-pilot-synthetic-v0.1/` (default
   `<repo>/data/private/runs/...`, as in `runner.eval_data_dir`). Run ids
   start with a UTC timestamp (`20261220T053258Z-774815`), so the
   lexicographically last directory is the newest.

Offline runs made with `output_dir: data/private/runs-offline` sit under that
directory instead; point `RCA_RUN_DIR` at them.
"""
    ),
    code(
        """\
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 160)

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
EXPERIMENT_ID = "rca-pilot-synthetic-v0.1"


def find_run_dir() -> Path:
    env = os.environ.get("RCA_RUN_DIR")
    if env:
        p = Path(env).expanduser()
        if not (p / "run.json").is_file():
            raise FileNotFoundError(f"RCA_RUN_DIR has no run.json: {p}")
        return p
    data_dir = Path(os.environ.get("REPERE_EVAL_DATA_DIR") or REPO / "data" / "private")
    root = data_dir / "runs" / EXPERIMENT_ID
    runs = sorted(d for d in root.glob("*") if (d / "run.json").is_file()) if root.is_dir() else []
    if not runs:
        raise FileNotFoundError(
            f"No run under {root}. Run the benchmark first, e.g.\\n"
            "  pixi run -e rca python -m repere_suites.rca.bench.runner "
            "--config config/rca/pilot.yaml --model mockllm\\n"
            "or set RCA_RUN_DIR to a run directory."
        )
    return runs[-1]


RUN_DIR = find_run_dir()
print("run directory:", RUN_DIR)
print("files:", sorted(p.name for p in RUN_DIR.iterdir()))
"""
    ),
    md(
        """\
## 2. Load the run and print warnings

`run.json` holds the experiment, the config and its sha256, the git commit
and dirty flag, the model pin, dataset provenance and the knowledge-base
identity. Its `warnings` list is written by the runner; the banner below is
added here whenever the dataset, the knowledge base or the model is marked
synthetic.
"""
    ),
    code(
        """\
run = json.loads((RUN_DIR / "run.json").read_text())
results = pd.read_parquet(RUN_DIR / "results.parquet")
summary = pd.read_csv(RUN_DIR / "summary.csv")
failures = (pd.read_csv(RUN_DIR / "failures.csv")
            if (RUN_DIR / "failures.csv").is_file() else pd.DataFrame())

synthetic = {
    "dataset": bool(run.get("dataset", {}).get("synthetic")),
    "knowledge base": bool(run.get("knowledge_base", {}).get("synthetic")),
    "model (mock)": bool(run.get("model", {}).get("synthetic")),
}
if any(synthetic.values()):
    flagged = ", ".join(k for k, v in synthetic.items() if v)
    print("=" * 78)
    print(f"SYNTHETIC: {flagged}.")
    print("These results check the harness. They are not research findings and")
    print("say nothing about Atlas or about real ocean-observatory records.")
    print("=" * 78)
for w in run.get("warnings", []):
    print("warning:", w)
print()
print(f"{len(results)} result rows; conditions {sorted(results['condition'].unique())}; "
      f"cases {results['case_id'].nunique()}; epochs {sorted(results['epoch'].unique())}")
"""
    ),
    md(
        """\
## 3. Provenance

Everything needed to say what ran. `dataset content sha256` is the hash over
the dataset files (`bench/dataset.py`); `KG version` is the graph snapshot id
of the knowledge base used for retrieval. A `dirty` harness tree means the
commit does not fully describe the code.
"""
    ),
    code(
        """\
ds = run.get("dataset", {})
kb = run.get("knowledge_base", {})
model = run.get("model", {})
harness = run.get("harness", {})
gen = run.get("generation", {})
atlas = ds.get("atlas_snapshot") or {}

prov = [
    ("experiment_id", run.get("experiment_id")),
    ("run_id", run.get("run_id")),
    ("created / finished (UTC)", f"{run.get('created')} / {run.get('finished')}"),
    ("config", f"{run.get('config_path')} (sha256 {str(run.get('config_sha256'))[:16]}...)"),
    ("harness commit", f"{harness.get('commit')} (branch {harness.get('branch')}, dirty={harness.get('dirty')})"),
    ("model id", model.get("model_id")),
    ("model revision", model.get("revision")),
    ("model endpoint", model.get("endpoint")),
    ("dataset", f"{ds.get('dataset_id')} {ds.get('version')} ({ds.get('n_questions')} questions, source {ds.get('source')})"),
    ("dataset content sha256", ds.get("content_sha256")),
    ("dataset manifest sha256", ds.get("manifest_sha256")),
    ("HF repo / revision", f"{ds.get('hf_repo')} / {ds.get('hf_revision')}"),
    ("KB backend / corpus", f"{kb.get('backend')} / {kb.get('corpus_id')} {kb.get('corpus_version')}"),
    ("KG version (graph snapshot)", kb.get("graph_snapshot_id")),
    ("embedding model", kb.get("embedding_model")),
    ("Atlas snapshot build_id", atlas.get("build_id")),
    ("temperature / top_p / seed", f"{gen.get('temperature')} / {gen.get('top_p')} / {gen.get('seed')}"),
    ("max_tokens / thinking", f"{gen.get('max_tokens')} / {gen.get('enable_thinking')}"),
    ("epochs / retrieval k", f"{gen.get('epochs')} / {gen.get('retrieval_k')}"),
    ("tool budget", json.dumps(gen.get("tool_budget"))),
    ("GPUs on host", run.get("host", {}).get("gpu_summary")),
]
display(pd.DataFrame(prov, columns=["field", "value"]).set_index("field"))

cond = pd.DataFrame(run.get("conditions", [])).set_index("id")
per = pd.DataFrame(run.get("per_condition", {})).T[["inspect_status", "n_samples", "wall_clock_s"]]
display(cond.join(per))
"""
    ),
    md(
        """\
## 4. Per-condition summary

From `summary.csv` (`report.aggregate`). Means are over attempted rows
(`scored` and `error`; an error row counts as a failed attempt, score 0);
`scientific_score (completed)` is over `scored` rows only. The 95 %
intervals are a bootstrap over `observation_id`, so with 4–5 cases they are
wide and only indicate the spread. Rows with status `void` (retrieval error
or leaked evidence; the model was not called) or `unsupported_modality` (for
example an image question to a text-only model) are counted in `n_void` and
`n_unsupported` and excluded from the means. Empty cells mean the metric does
not apply (no retrieval under E0, no tools outside E5).
"""
    ),
    code(
        """\
def fmt_ci(df: pd.DataFrame, metric: str) -> pd.Series:
    m, lo, hi = (df.get(f"{metric}_{s}") for s in ("mean", "ci95_lo", "ci95_hi"))
    if m is None:
        return pd.Series([""] * len(df), index=df.index)
    return pd.Series(
        ["" if pd.isna(a) else (f"{a:.2f}" if pd.isna(b) else f"{a:.2f} [{b:.2f}, {c:.2f}]")
         for a, b, c in zip(m, lo, hi)],
        index=df.index,
    )


s = summary.set_index("condition")
METRICS = ["scientific_score", "answer_accuracy", "numerical_accuracy", "abstention_correct",
           "citation_validity", "retrieval_recall", "retrieval_mrr", "tool_selection",
           "well_formed", "task_success"]
counts = ["n_rows", "n_attempted", "n_scored", "n_error", "n_void", "n_unsupported"]
table = s[[c for c in counts if c in s.columns]].copy()
for m in METRICS:
    table[m] = fmt_ci(s, m)
    if m == "scientific_score" and "scientific_score_mean_completed" in s.columns:
        done = pd.DataFrame({f"{m}_{k}": s[f"{m}_{c}"] for k, c in
                             (("mean", "mean_completed"), ("ci95_lo", "completed_ci95_lo"),
                              ("ci95_hi", "completed_ci95_hi"))}, index=s.index)
        table["scientific_score (completed)"] = fmt_ci(done, m)
display(table)

cost_cols = [c for c in ["wall_clock_s_median", "input_tokens_mean", "output_tokens_mean",
                         "retrieval_latency_s_mean", "gpu_peak_memory_mib", "cost_usd_total"]
             if c in s.columns]
display(s[cost_cols])
"""
    ),
    md(
        """\
## 5. Failures

`failures.csv` lists every row that was not scored or did not reach
`task_success`. The reason before the first `:` is the category used in
`summary.csv` (`scoring.failure_reason`); `truncated_max_tokens` is kept
separate from `unparseable_answer`.
"""
    ),
    code(
        """\
if failures.empty:
    print("No failures recorded.")
else:
    failures["reason"] = failures["failure_reason"].fillna("").str.split(":").str[0]
    display(pd.crosstab(failures["reason"], failures["condition"], margins=True))
    display(failures.drop(columns=["reason"]))
"""
    ),
    md(
        """\
## 6. Per-case scores

Mean `scientific_score` per case and condition, averaged over epochs, from
`results.parquet`. `n/a` marks rows that were never scored (unsupported
modality, void, or error); the status pivot shows which.
"""
    ),
    code(
        """\
score = results.pivot_table(index="case_id", columns="condition",
                            values="scientific_score", aggfunc="mean", dropna=False)
score = score.round(2).astype(object).where(score.notna(), "n/a")
score.insert(0, "task_type", results.groupby("case_id")["task_type"].first())
display(score)

status = results.pivot_table(index="case_id", columns="condition", values="status",
                             aggfunc=lambda v: ",".join(sorted(set(v))))
display(status)
"""
    ),
    md(
        """\
## 7. Plots

PNG files written by `report.plot_run` into `plots/`. Latency is specific to
this host and not comparable across hosts.
"""
    ),
    code(
        """\
plots = sorted((RUN_DIR / "plots").glob("*.png"))
if not plots:
    print("No plots in", RUN_DIR / "plots")
for p in plots:
    display(Markdown(f"**{p.name}**"))
    display(Image(filename=str(p)))
"""
    ),
    md(
        """\
## 8. One example: prompt, response, retrieval

Set `CASE_ID` and `CONDITION` to inspect another row. By default the cell
picks the first scored row with retrieved evidence on a case that is not an
abstention case. The prompt is the
text sent to the model after the harness-side retrieval (`runner.py`
solver); images are replaced by a hash note in the stored prompt.

The comparison block shows the scorer's field-by-field comparison with the
reference. For held-out data these are private values: keep the output local.
"""
    ),
    code(
        """\
CASE_ID = None      # e.g. "rca-syn-clockdrift-001"
CONDITION = None    # e.g. "E3"
EPOCH = None


def parse(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


scored = results[results["status"] == "scored"]
if CASE_ID is None or CONDITION is None:
    # prefer a row with retrieved evidence on a case that has an answer (not an abstention case)
    has_ev = scored[scored["retrieved_ids"].map(lambda v: bool(parse(v)))]
    answerable = has_ev[has_ev["should_abstain"] != True]  # noqa: E712 (column may hold None)
    pick = next(df for df in (answerable, has_ev, scored) if not df.empty).iloc[0]
else:
    sel = results[(results["case_id"] == CASE_ID) & (results["condition"] == CONDITION)]
    if EPOCH is not None:
        sel = sel[sel["epoch"] == EPOCH]
    pick = sel.iloc[0]

print(f"case {pick['case_id']} ({pick['task_type']}), condition {pick['condition']}, "
      f"epoch {pick['epoch']}, status {pick['status']}")
print(f"score {pick.get('scientific_score')}, failure {pick.get('failure_reason')}, "
      f"tokens in/out {pick.get('input_tokens')}/{pick.get('output_tokens')}")
print("\\n--- prompt ---\\n" + str(pick.get("prompt") or ""))
print("\\n--- response ---\\n" + str(pick.get("response") or ""))
"""
    ),
    code(
        """\
ret = parse(pick.get("retrieval")) or {}
print(f"retrieval mode {ret.get('mode')}, backend {ret.get('backend')}, k {ret.get('k')}, "
      f"synthetic {ret.get('synthetic')}, error {ret.get('error')}")
print("search query:", ret.get("search_query"))
items = ret.get("items") or []
if items:
    display(pd.DataFrame([{"rank": i.get("rank"), "id": i.get("id"), "kind": i.get("kind"),
                           "score": i.get("score"), "title": i.get("title")} for i in items]))
else:
    print("no evidence items retrieved for this row")
if ret.get("graph_nodes"):
    print(f"graph: {len(ret['graph_nodes'])} nodes, {len(ret.get('graph_edges') or [])} edges")
print("cited ids:", parse(pick.get("cited_ids")))
print("retrieval recall / MRR:", pick.get("retrieval_recall"), "/", pick.get("retrieval_mrr"))

comparison = parse(pick.get("reference_comparison")) or {}
if comparison:
    display(pd.DataFrame(comparison).T if isinstance(comparison, dict) else comparison)
else:
    print("no field comparison stored (answer not parsed, or abstention case)")
"""
    ),
    md(
        """\
## 9. Tool calls under E5

E5 is graph retrieval plus scientific tools confined to the case's own
assets (`bench/tools.py`). Each call is stored with its function name,
arguments, the first 2000 characters of the tool output, and the error if
any (`runner._tool_calls`). With `mockllm` the model makes no tool calls.
"""
    ),
    code(
        """\
e5 = results[results["condition"] == "E5"]
rows = []
for _, r in e5.iterrows():
    for c in parse(r.get("tool_calls")) or []:
        rows.append({"case_id": r["case_id"], "epoch": r["epoch"], "function": c.get("function"),
                     "arguments": json.dumps(c.get("arguments"))[:200],
                     "error": c.get("error"),
                     "output": (c.get("output") or "")[:200]})
if e5.empty:
    print("Condition E5 was not part of this run.")
elif not rows:
    print(f"E5 ran on {len(e5)} rows but no tool calls were recorded.")
else:
    display(pd.DataFrame(rows))
    display(e5[["case_id", "epoch", "n_tool_calls", "n_tool_errors", "tool_selection",
                "tool_execution", "scientific_score", "failure_reason"]])
"""
    ),
    md(
        """\
## 10. Full traces

Every row carries `trace.log` (an Inspect log in `inspect/`) and the sample
uuid. To browse them:

```bash
pixi run -e rca inspect view --log-dir <run dir>/inspect
```
"""
    ),
    code(
        """\
display(results[["condition", "case_id", "epoch", "trace"]].head(6))
"""
    ),
]


def build() -> nbformat.NotebookNode:
    nb = new_notebook(cells=CELLS)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    # Deterministic cell ids, so rebuilding does not change the committed file.
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"rca-pilot-{i:02d}"
    nbformat.validate(nb)
    return nb


def execute(nb: nbformat.NotebookNode, out: Path | None) -> None:
    """Run the notebook in a fresh kernel (needs RCA_RUN_DIR or a run under the data dir)."""
    import copy

    from nbclient import NotebookClient

    run_nb = copy.deepcopy(nb)
    NotebookClient(run_nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(Path(__file__).parent)}}).execute()
    n = sum(1 for c in run_nb.cells if c.cell_type == "code")
    print(f"Executed {n} code cells without error (RCA_RUN_DIR={os.environ.get('RCA_RUN_DIR')})")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(run_nb, out)
        os.chmod(out, 0o600)  # holds prompts, responses and reference values
        print(f"Wrote executed copy to {out} (contains run data; do not commit)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / NB_NAME)
    ap.add_argument("--execute", action="store_true",
                    help="also execute a copy with nbclient; the committed file stays output-free")
    ap.add_argument("--executed-out", type=Path, default=None,
                    help="where to save the executed copy (keep it outside git)")
    a = ap.parse_args()
    nb = build()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, a.out)
    print(f"Wrote {a.out}")
    if a.execute:
        execute(nb, a.executed_out)


if __name__ == "__main__":
    main()
