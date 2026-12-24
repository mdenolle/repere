"""RCA benchmark runner and report, end to end and offline.

``run_experiment`` runs the SYNTHETIC development fixture through Inspect AI's
``mockllm`` (no network, no GPU) for conditions E0, E1, E4 and E5 with two
epochs, and the tests check the run directory: files, modes, row counts, the
provenance carried by every scored row, the prompt path (no reference values,
no gold ids), and the retrieval recorded per condition.

``report.aggregate`` is checked on hand-built rows: the unit of every mean and
interval is the observation (``observation_id``), not the row.

A correct answer scores 1.0 through ``scoring.score_response`` directly (mockllm
cannot be scripted through ``run_experiment``).
"""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path
from typing import Any

import pytest

CONDITIONS = ["E0", "E1", "E4", "E5"]
EPOCHS = 2
N_CASES = 5  # the base fixture: deployment, clock drift, gap, calibration figure, abstention
IMAGE_CASE = "rca-syn-calfigure-001"

PROVENANCE_FIELDS = (
    "experiment_id", "run_id", "timestamp", "git_commit", "model_id", "inference_config",
    "dataset_revision", "kg_revision", "prompt", "retrieval", "response", "tool_calls",
    "reference_comparison", "scientific_score", "input_tokens", "output_tokens", "wall_clock_s",
    "failure_reason", "sample_started_at", "sample_completed_at", "exported_at",
)
# Fields that may legitimately be None on a scored row (failure_reason is None on success).
NULLABLE = {"failure_reason", "git_commit"}

RUN_FILES = ("run.json", "results.jsonl", "results.parquet", "summary.csv", "summary_by_case.csv",
             "failures.csv")
PLOTS = ("accuracy_by_condition.png", "latency_by_condition.png", "reliability_by_case.png",
         "cost_by_condition.png", "score_by_case.png")


def _write_config(root: Path) -> Path:
    cfg = root / "experiment.yaml"
    cfg.write_text(
        "schema: rca.experiment.v0.1\n"
        "experiment_id: rca-bench-test-offline\n"
        "description: offline mockllm test on the SYNTHETIC fixture\n"
        "dataset:\n"
        "  source: local\n"
        f"  path: {root / 'ds'}\n"
        "  build_if_missing: fixture\n"
        "  partition: dev\n"
        "model:\n"
        "  endpoint: local\n"
        "generation:\n"
        "  temperature: 0.0\n"
        "  max_tokens: 256\n"
        "  seed: 1234\n"
        "retrieval:\n"
        "  backend: mock\n"
        "  k: 4\n"
        "  graph_hops: 2\n"
        "tool_budget:\n"
        "  max_tool_calls: 4\n"
        f"conditions: [{', '.join(CONDITIONS)}]\n"
        f"epochs: {EPOCHS}\n"
        f"output_dir: {root / 'runs'}\n"
    )
    return cfg


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict[str, Any]:
    """One offline run shared by the module's tests (about ten seconds)."""
    pytest.importorskip("inspect_ai")
    pytest.importorskip("obspy")
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")

    from repere_suites.rca.bench.experiment import load_config
    from repere_suites.rca.bench.runner import run_experiment

    root = tmp_path_factory.mktemp("rca_bench")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("REPERE_EVAL_DATA_DIR", str(root / "eval_data"))
        mp.setenv("INSPECT_LOG_DIR", str(root / "inspect_default"))
        for var in ("LOCAL_MODEL_BASE_URL", "ATLAS_API_URL", "ATLAS_API_KEY"):
            mp.delenv(var, raising=False)
        cfg = load_config(_write_config(root))
        run_dir = run_experiment(cfg, model_override="mockllm")
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines() if line]
    answers = {a["id"]: a for a in map(json.loads, (root / "ds" / "scorer" / "answers.jsonl")
                                       .read_text().splitlines())}
    return {"root": root, "run_dir": Path(run_dir), "rows": rows, "answers": answers, "cfg": cfg}


# ---------------------------------------------------------------------------
# run_experiment end to end
# ---------------------------------------------------------------------------


def test_run_dir_layout(run):
    rd = run["run_dir"]
    assert rd.parent.name == "rca-bench-test-offline"
    assert rd.parent.parent == run["root"] / "runs"
    for f in RUN_FILES:
        assert (rd / f).is_file(), f
    for p in PLOTS:
        assert (rd / "plots" / p).is_file(), p
        assert (rd / "plots" / p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert list((rd / "inspect").glob("*.json")), "Inspect logs missing"
    meta = json.loads((rd / "run.json").read_text())
    assert meta["experiment_id"] == "rca-bench-test-offline"
    assert meta["model"]["model_id"] == "mockllm/model"
    assert meta["knowledge_base"]["synthetic"] is True
    assert [c["id"] for c in meta["conditions"]] == CONDITIONS
    assert set(meta["per_condition"]) == set(CONDITIONS)
    assert any("SYNTHETIC dataset" in w for w in meta["warnings"])
    assert meta["knowledge_base"]["version_check"].startswith("not applicable")
    assert meta["config"]["model"]["endpoint"] == "mockllm"  # the --model override is in the config
    cfg = run["cfg"]
    if hasattr(cfg, "hash_basis"):  # and in its sha256
        assert meta["config_sha256"] != cfg.config_sha256
    assert meta["generation"]["message_limit_backstop"] == 8 + 2 * 4


def test_file_and_dir_modes(run):
    rd = run["run_dir"]
    for p in [rd, rd.parent, rd.parent.parent, *rd.rglob("*")]:
        mode = stat.S_IMODE(p.stat().st_mode)
        if p.is_dir():
            assert mode == 0o700, (p, oct(mode))
        else:
            assert mode == 0o600, (p, oct(mode))


def test_row_count_and_unsupported_image_rows(run):
    rows = run["rows"]
    assert len(rows) == len(CONDITIONS) * N_CASES * EPOCHS
    keys = {(r["condition"], r["case_id"], r["epoch"]) for r in rows}
    assert len(keys) == len(rows), "duplicate (condition, case, epoch)"
    assert {r["condition"] for r in rows} == set(CONDITIONS)
    assert {r["epoch"] for r in rows} == set(range(1, EPOCHS + 1))
    image = [r for r in rows if r["case_id"] == IMAGE_CASE]
    assert len(image) == len(CONDITIONS) * EPOCHS
    for r in image:
        assert r["status"] == "unsupported_modality"
        assert r["failure_reason"].startswith("unsupported_modality")
        assert r["scientific_score"] is None
    others = [r for r in rows if r["case_id"] != IMAGE_CASE]
    assert others and all(r["status"] == "scored" for r in others)


def test_scored_rows_carry_provenance(run):
    scored = [r for r in run["rows"] if r["status"] == "scored"]
    assert len(scored) == len(CONDITIONS) * (N_CASES - 1) * EPOCHS
    run_id = run["run_dir"].name
    for r in scored:
        missing = [f for f in PROVENANCE_FIELDS if f not in r]
        assert not missing, (r["condition"], r["case_id"], missing)
        nulls = [f for f in PROVENANCE_FIELDS if r[f] is None and f not in NULLABLE]
        assert not nulls, (r["condition"], r["case_id"], nulls)
        assert r["experiment_id"] == "rca-bench-test-offline"
        assert r["run_id"] == run_id
        assert r["model_id"] == "mockllm/model"
        assert r["inference_config"]["temperature"] == 0.0
        assert r["inference_config"]["max_tokens"] == 256
        assert r["inference_config"]["epochs"] == EPOCHS
        assert re.fullmatch(r"[0-9a-f]{64}", r["dataset_revision"])
        assert isinstance(r["kg_revision"], str) and r["kg_revision"]
        assert isinstance(r["tool_calls"], list)
        assert isinstance(r["reference_comparison"], dict)
        assert 0.0 <= r["scientific_score"] <= 1.0
        assert r["input_tokens"] > 0 and r["output_tokens"] >= 0
        assert r["wall_clock_s"] >= 0
        assert r["observation_id"]
        # the row time is the sample's completion (from the Inspect log), not the export time
        assert r["timestamp"] == r["sample_completed_at"]
        assert r["sample_started_at"] <= r["sample_completed_at"]
        assert r["budget_exhausted"] is False and r["leak_flags"] == []
        # mockllm's default output carries no JSON answer
        assert r["failure_reason"] == "unparseable_answer"
        assert r["scientific_score"] == 0.0


def test_prompts_hide_reference_and_gold(run):
    """No gold-evidence marker, no answer record, no computed reference value on the prompt path.

    String references (e.g. a sensor model) are read off the attached data by
    design, so only values the model must compute are checked as tokens.
    """
    answers = run["answers"]
    for r in (r for r in run["rows"] if r["status"] == "scored"):
        prompt = r["prompt"]
        assert prompt and prompt.startswith("[system]")
        assert "gold_evidence" not in prompt
        assert "expert_evidence" not in prompt
        assert "should_abstain" not in prompt
        a = answers[r["case_id"]]
        assert json.dumps(a["reference"]) not in prompt
        for name, ref in (a["reference"] or {}).items():
            if isinstance(ref, (int, float)) and not isinstance(ref, bool):
                if float(ref).is_integer() and abs(ref) < 100:
                    continue  # small counts (an epoch number) occur everywhere in text
                for tok in {repr(ref), f"{ref:g}"}:
                    assert not re.search(rf"(?<![\d.]){re.escape(tok)}(?![\d])", prompt), (
                        r["condition"], r["case_id"], name, tok)
            elif name.endswith("_utc"):
                assert str(ref).rstrip("Z").removesuffix(".000") not in prompt, (r["case_id"], name)


def test_retrieval_per_condition(run):
    rows = [r for r in run["rows"] if r["status"] == "scored"]
    answers = run["answers"]
    for r in rows:
        assert r["retrieval"]["mode"] == {"E0": "none", "E1": "keyword", "E4": "expert",
                                          "E5": "graph"}[r["condition"]]
        assert r["retrieved_ids"] == r["retrieval"]["retrieved_ids"]
    for r in (r for r in rows if r["condition"] == "E0"):
        assert r["retrieved_ids"] == []
        assert r["retrieval_recall"] is None
        assert "Evidence (cite by id" not in r["prompt"]
    e4 = [r for r in rows if r["condition"] == "E4"]
    assert e4
    for r in e4:
        expected = answers[r["case_id"]]["expert_evidence_ids"]
        assert r["retrieved_ids"] == expected
        for i in expected:
            assert f"[{i}]" in r["prompt"]
    e1 = [r for r in rows if r["condition"] == "E1"]
    assert all(len(r["retrieved_ids"]) <= 4 for r in e1)
    assert any(r["retrieved_ids"] for r in e1)


def test_parquet_and_csv_readable(run):
    import pandas as pd

    rd = run["run_dir"]
    df = pd.read_parquet(rd / "results.parquet")
    assert len(df) == len(run["rows"])
    assert {"condition", "case_id", "epoch", "status", "observation_id", "scientific_score"} <= set(df.columns)
    scored = df[df["status"] == "scored"]
    # nested fields are JSON strings
    assert all(json.loads(x)["mode"] for x in scored["retrieval"])
    summary = pd.read_csv(rd / "summary.csv")
    assert sorted(summary["condition"]) == sorted(CONDITIONS)
    assert (summary["n_rows"] == N_CASES * EPOCHS).all()
    assert (summary["n_unsupported"] == EPOCHS).all()
    assert (summary["n_observations"] == N_CASES - 1).all()
    assert (summary["n_error"] == 0).all() and (summary["n_void"] == 0).all()
    assert {"scientific_score_mean_completed", "n_attempted"} <= set(summary.columns)
    by_case = pd.read_csv(rd / "summary_by_case.csv")
    assert len(by_case) == len(CONDITIONS) * N_CASES
    fails = pd.read_csv(rd / "failures.csv")
    assert len(fails) == len(run["rows"])  # mockllm never succeeds


# ---------------------------------------------------------------------------
# report.aggregate: the observation is the unit
# ---------------------------------------------------------------------------


def _row(case, obs, epoch, score, *, cond="E0", status="scored", **kw):
    reason = {"scored": None if score == 1.0 else "wrong_value: a", "error": "error: context overflow",
              "void": "kb_leak", "unsupported_modality": "unsupported_modality: x"}[status]
    return {"condition": cond, "case_id": case, "observation_id": obs, "epoch": epoch, "status": status,
            "scientific_score": {"scored": score, "error": 0.0}.get(status),
            "task_success": {"scored": score == 1.0, "error": False}.get(status),
            "failure_reason": reason,
            "wall_clock_s": 1.0, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15, **kw}


def test_aggregate_clusters_by_observation():
    from repere.reliability import bootstrap_ci
    from repere_suites.rca.bench.report import aggregate

    rows = [
        # observation A: a parent and a transformed variant, two epochs each, all wrong for the variant
        _row("A", "A", 1, 1.0), _row("A", "A", 2, 1.0),
        _row("A-var", "A", 1, 0.0), _row("A-var", "A", 2, 0.0),
        # observation B: one case, right
        _row("B", "B", 1, 1.0), _row("B", "B", 2, 1.0),
        # observation C: one case, wrong
        _row("C", "C", 1, 0.0), _row("C", "C", 2, 0.0),
        # unsupported rows are counted apart and never enter a mean
        _row("IMG", "IMG", 1, None, status="unsupported_modality"),
        _row("IMG", "IMG", 2, None, status="unsupported_modality"),
    ]
    (s,) = aggregate(rows)
    assert s["condition"] == "E0"
    assert s["n_rows"] == 10
    assert s["n_scored"] == 8
    assert s["n_unsupported"] == 2
    assert s["n_observations"] == 3
    assert s["n_epochs"] == 2
    obs_means = [0.5, 1.0, 0.0]  # A, B, C (sorted by observation_id)
    assert s["scientific_score_mean"] == pytest.approx(0.5)  # row mean would be 0.5 too: see below
    lo, hi = bootstrap_ci(obs_means, seed=0)
    assert (s["scientific_score_ci95_lo"], s["scientific_score_ci95_hi"]) == (round(lo, 4), round(hi, 4))
    assert json.loads(s["failures"]) == {"unsupported_modality": 2, "wrong_value": 4}

    # Where row and observation means differ: drop C. Rows: 4/6 = 0.667; observations: (0.5 + 1)/2 = 0.75.
    (s2,) = aggregate(rows[:6])
    assert s2["n_observations"] == 2
    assert s2["scientific_score_mean"] == pytest.approx(0.75)
    lo2, hi2 = bootstrap_ci([0.5, 1.0], seed=0)
    assert (s2["scientific_score_ci95_lo"], s2["scientific_score_ci95_hi"]) == (round(lo2, 4), round(hi2, 4))
    # a row-level bootstrap would sample from six values and give a different interval
    row_ci = bootstrap_ci([1.0, 1.0, 0.0, 0.0, 1.0, 1.0], seed=0)
    assert row_ci != (lo2, hi2)


def test_aggregate_single_observation_has_no_interval():
    from repere_suites.rca.bench.report import aggregate

    rows = [_row("A", "A", e, 1.0) for e in (1, 2, 3)] + [_row("A-v", "A", e, 0.0) for e in (1, 2, 3)]
    (s,) = aggregate(rows)
    assert s["n_scored"] == 6
    assert s["n_observations"] == 1
    assert s["scientific_score_mean"] == pytest.approx(0.5)
    assert s["scientific_score_ci95_lo"] is None and s["scientific_score_ci95_hi"] is None


def test_aggregate_groups_by_condition_and_case():
    from repere_suites.rca.bench.report import aggregate

    rows = [_row("A", "A", 1, 1.0, cond="E0"), _row("A", "A", 1, 0.0, cond="E1"),
            _row("B", "B", 1, 1.0, cond="E1")]
    out = aggregate(rows, group=("condition", "case_id"))
    assert [(o["condition"], o["case_id"]) for o in out] == [("E0", "A"), ("E1", "A"), ("E1", "B")]
    assert [o["scientific_score_mean"] for o in out] == [1.0, 0.0, 1.0]


def test_aggregate_counts_error_rows_as_failures():
    """Errored samples are failed attempts: a condition cannot look better by failing (#1, #21)."""
    from repere.reliability import bootstrap_ci
    from repere_suites.rca.bench.report import aggregate

    rows = [_row(c, c, 1, 1.0) for c in ("A", "B", "C")] + [
        _row("D", "D", 1, None, status="error"), _row("E", "E", 1, None, status="error")]
    (s,) = aggregate(rows)
    assert s["n_attempted"] == 5 and s["n_scored"] == 3 and s["n_error"] == 2
    assert s["n_observations"] == 5
    assert s["n_observations_completed"] == 3
    assert s["scientific_score_mean"] == pytest.approx(0.6)
    assert s["task_success_mean"] == pytest.approx(0.6)
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 0.0, 0.0], seed=0)
    assert (s["scientific_score_ci95_lo"], s["scientific_score_ci95_hi"]) == (round(lo, 4), round(hi, 4))
    # the completed-only view, reported next to it
    assert s["scientific_score_mean_completed"] == pytest.approx(1.0)
    assert s["task_success_mean_completed"] == pytest.approx(1.0)
    assert json.loads(s["failures"]) == {"error": 2}


def test_aggregate_excludes_void_rows():
    """Harness-side failures (retrieval_error, kb_leak) are counted, never averaged."""
    from repere_suites.rca.bench.report import aggregate

    rows = [_row("A", "A", 1, 1.0), _row("B", "B", 1, 0.0),
            _row("V", "V", 1, None, status="void"), _row("V", "V", 2, None, status="void"),
            _row("IMG", "IMG", 1, None, status="unsupported_modality")]
    (s,) = aggregate(rows)
    assert s["n_rows"] == 5 and s["n_void"] == 2 and s["n_unsupported"] == 1
    assert s["n_observations"] == 2
    assert s["scientific_score_mean"] == pytest.approx(0.5)
    assert s["scientific_score_mean_completed"] == pytest.approx(0.5)


def test_aggregate_interval_does_not_depend_on_row_order():
    """The bootstrap sees observation means sorted by observation_id, not in row order (#10)."""
    from repere_suites.rca.bench.report import aggregate

    scores = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    rows = [_row(f"c{i}", f"o{i}", e, sc) for i, sc in enumerate(scores) for e in (1, 2)]
    (a,) = aggregate(rows)
    (b,) = aggregate(list(reversed(rows)))
    (c,) = aggregate(rows[1::2] + rows[0::2])
    for m in ("scientific_score", "task_success"):
        key = (f"{m}_ci95_lo", f"{m}_ci95_hi")
        assert (a[key[0]], a[key[1]]) == (b[key[0]], b[key[1]]) == (c[key[0]], c[key[1]])
    assert a["scientific_score_ci95_lo"] is not None


# ---------------------------------------------------------------------------
# Runner guards and provenance helpers (no model)
# ---------------------------------------------------------------------------


def _cfg(tmp_path: Path, **kw):
    from repere_suites.rca.bench.experiment import ExperimentConfig, GenerationSettings

    base = {"experiment_id": "t", "description": "", "dataset": {"source": "local", "path": str(tmp_path / "ds")},
            "model": {"endpoint": "mockllm"}, "generation": GenerationSettings(),
            "retrieval": {"backend": "mock", "k": 4, "graph_hops": 2}, "tool_budget": {"max_tool_calls": 3},
            "conditions": ["E0"], "epochs": 1}
    base.update(kw)
    return ExperimentConfig(**base)


def test_refuses_output_dir_tracked_by_git(tmp_path, monkeypatch):
    """Rows carry prompts and reference values: a tracked output path is refused before any work (#14)."""
    import subprocess

    pytest.importorskip("inspect_ai")
    from repere.hidden import TrackedOutputError
    from repere_suites.rca.bench import runner

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("private/\n")
    monkeypatch.setattr(runner, "REPO", repo)
    tracked = repo / "results"
    with pytest.raises(TrackedOutputError):
        runner.run_experiment(_cfg(tmp_path, output_dir=str(tracked)), model_override="mockllm")
    assert not tracked.exists()
    # an ignored path passes the check (it then fails later on the missing dataset, not on the path)
    with pytest.raises(FileNotFoundError):
        runner.run_experiment(_cfg(tmp_path, output_dir=str(repo / "private" / "runs")),
                              model_override="mockllm")


def test_make_dirs_chmods_only_what_it_creates(tmp_path):
    from repere_suites.rca.bench.runner import _make_dirs

    existing = tmp_path / "mine"
    existing.mkdir()
    existing.chmod(0o755)
    _make_dirs([existing, existing / "exp", existing / "exp" / "run"])
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755
    assert stat.S_IMODE((existing / "exp").stat().st_mode) == 0o700
    assert stat.S_IMODE((existing / "exp" / "run").stat().st_mode) == 0o700


def test_gpu_sampler_tolerates_na(monkeypatch):
    """'[N/A]' from nvidia-smi gives None, and a failing poll does not end sampling (#27)."""
    import subprocess
    import time
    from types import SimpleNamespace

    from repere_suites.rca.bench import runner

    out = {"stdout": "1024, [N/A]\n2048, 50\n"}
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out["stdout"]))
    g = runner.GPUSampler("0,1")
    assert g._poll() == (3072, 50)
    out["stdout"] = "1024, [N/A]\n"
    assert g._poll() == (1024, None)
    out["stdout"] = "[N/A], [N/A]\n"
    assert g._poll() is None
    assert subprocess.SubprocessError  # the real module is untouched

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("bad reading")
        return (100, None)

    g = runner.GPUSampler("0", interval_s=0.01)
    g._poll = flaky
    with g:
        deadline = time.time() + 5
        while not g.samples and time.time() < deadline:
            time.sleep(0.01)
    assert g.samples, "the sampling thread died on the first bad reading"
    assert g.summary()["peak_memory_used_mib"] == 100
    assert g.summary()["mean_utilization_pct"] is None


def test_git_failure_is_unknown_not_clean(monkeypatch):
    """A failed git lookup gives commit None, dirty None and a warning (#7)."""
    from repere_suites.rca.bench import runner

    monkeypatch.setattr(runner, "_git", lambda args: None)
    warnings: list[str] = []
    h = runner.harness_identity(warnings)
    assert h["commit"] is None and h["dirty"] is None
    assert any("git commit unknown" in w for w in warnings)


def test_hf_source_defaults_repo(monkeypatch, tmp_path):
    """A config without dataset.repo loads the default HF repo, not repo=None (#6)."""
    from repere_suites.rca.bench import runner
    from repere_suites.rca.bench.dataset import DEFAULT_HF_REPO

    seen = {}
    monkeypatch.setattr(runner, "load_hf", lambda repo, *, revision: seen.update(repo=repo, revision=revision))
    runner.load_dataset(_cfg(tmp_path, dataset={"source": "hf", "revision": "a" * 40}))
    assert seen == {"repo": DEFAULT_HF_REPO, "revision": "a" * 40}


class _FakeKB:
    def __init__(self, version):
        self._v = version

        self.preflighted = False

    def preflight(self):
        self.preflighted = True

    @property
    def identity(self):
        return {"corpus_id": "atlas-graphrag", "corpus_version": self._v, "graph_snapshot_id": self._v,
                "embedding_model": "bge", "synthetic": self.preflighted and self._v == "synthetic"}


def _ds_with_build(build_id):
    from types import SimpleNamespace

    return SimpleNamespace(provenance=SimpleNamespace(atlas_snapshot={"build_id": build_id} if build_id else None))


def test_real_kb_version_checks(monkeypatch, tmp_path):
    """Non-synthetic KB: no version -> refuse (unless allowed); version != dataset build -> refuse (#4)."""
    from repere_suites.rca.bench import runner

    def kb(version):
        monkeypatch.setattr(runner, "make_retriever", lambda *a, **k: _FakeKB(version))

    atlas = {"backend": "atlas", "k": 4}
    kb(None)
    with pytest.raises(SystemExit, match="allow_unversioned_kb"):
        runner.knowledge_base_identity(_cfg(tmp_path, retrieval=atlas), _ds_with_build("b1"), [], {}, [])
    w: list[str] = []
    ident = runner.knowledge_base_identity(_cfg(tmp_path, retrieval={**atlas, "allow_unversioned_kb": True}),
                                           _ds_with_build("b1"), [], {}, w)
    assert ident["corpus_version"] is None and ident["dataset_atlas_build_id"] == "b1"
    assert any("UNVERSIONED" in x for x in w)

    kb("b2")
    with pytest.raises(SystemExit, match="allow_kb_mismatch"):
        runner.knowledge_base_identity(_cfg(tmp_path, retrieval=atlas), _ds_with_build("b1"), [], {}, [])
    w = []
    ident = runner.knowledge_base_identity(_cfg(tmp_path, retrieval={**atlas, "allow_kb_mismatch": True}),
                                           _ds_with_build("b1"), [], {}, w)
    assert ident["version_check"].startswith("mismatch") and any("KB MISMATCH" in x for x in w)

    kb("b1")
    w = []
    ident = runner.knowledge_base_identity(_cfg(tmp_path, retrieval=atlas), _ds_with_build("b1"), [], {}, w)
    assert ident["version_check"] == "match" and ident["corpus_version"] == "b1" and not w


def _status_file(root: Path, port: int, **kw) -> Path:
    import os

    p = root / "logs" / f"vllm_{port}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"model_id": "Org/M", "revision": "r1", "pid": os.getpid(), **kw}))
    return p


def test_served_status_file(monkeypatch, tmp_path):
    """The serve script's status file is read for a loopback endpoint whose server is alive (#5)."""
    from types import SimpleNamespace

    from repere_suites.rca.bench import runner

    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    ep = SimpleNamespace(base_url="http://127.0.0.1:8123/v1")
    assert runner.served_status(ep) == (None, tmp_path / "logs" / "vllm_8123.json")
    p = _status_file(tmp_path, 8123)
    st, path = runner.served_status(ep)
    assert path == p and st["revision"] == "r1"
    p.write_text(json.dumps({"model_id": "Org/M", "revision": "r1", "pid": 2**22 + 12345}))
    assert runner.served_status(ep)[0] is None  # stale: no such process
    assert runner.served_status(SimpleNamespace(base_url="http://10.0.0.5:8123/v1")) == (None, None)


def _fake_local_endpoint(revision="r-expected"):
    from types import SimpleNamespace

    return SimpleNamespace(
        name="local", kind="openai_compatible", base_url="http://127.0.0.1:8124/v1", model_id="Org/M",
        revision=revision, extra={}, reachable=lambda: {"ok": True, "models": ["Org/M"],
                                                         "max_model_len": {"Org/M": 4096}},
        public=lambda: {"name": "local"})


def test_runner_refuses_served_revision_mismatch(monkeypatch, tmp_path, fixture_ds):
    """vLLM started on another revision than the runner expects: refuse before any model call (#5)."""
    pytest.importorskip("inspect_ai")
    from repere_suites.rca.bench import runner

    ds, _ = fixture_ds
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    _status_file(tmp_path, 8124, revision="r-other")
    monkeypatch.setattr(runner, "load_endpoints", lambda: {"local": _fake_local_endpoint()})
    cfg = _cfg(tmp_path, dataset={"source": "local", "path": str(ds.root)}, model={"endpoint": "local"},
               output_dir=str(tmp_path / "runs"))
    with pytest.raises(SystemExit, match="r-other"):
        runner.run_experiment(cfg)
    assert not (tmp_path / "runs" / "t").exists()


def test_local_endpoint_path_records_unverified_state(monkeypatch, tmp_path, fixture_ds, capsys):
    """Offline pass through the real-endpoint branch: matching status file, no snapshot on disk,
    vision undetermined -> the image case is unsupported with a loud warning (#5, vision)."""
    pytest.importorskip("inspect_ai")
    from inspect_ai.model import get_model

    from repere_suites.rca.bench import probe, runner

    ds, _ = fixture_ds
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("INSPECT_LOG_DIR", str(tmp_path / "inspect_default"))
    _status_file(tmp_path, 8124, revision="r-expected")
    monkeypatch.setattr(runner, "load_endpoints", lambda: {"local": _fake_local_endpoint()})
    monkeypatch.setattr(runner, "inspect_model_for", lambda ep, config=None: get_model("mockllm/model"))
    monkeypatch.setattr(probe, "hf_snapshot_info", lambda m, r: {"hf_home": str(tmp_path), "on_disk": False})
    cfg = _cfg(tmp_path, dataset={"source": "local", "path": str(ds.root)}, model={"endpoint": "local"},
               output_dir=str(tmp_path / "runs"))
    run_dir = runner.run_experiment(cfg)
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["model"]["served_status"]["revision"] == "r-expected"
    assert not any("served revision not verified" in w for w in meta["warnings"])
    assert any("model snapshot" in w for w in meta["warnings"])
    assert any("vision could not be determined" in w and IMAGE_CASE in w for w in meta["warnings"])
    assert "vision could not be determined" in capsys.readouterr().err
    assert meta["model"]["vision_source"].startswith("undetermined")


def test_paid_endpoint_message_names_config_key(monkeypatch, tmp_path, fixture_ds):
    pytest.importorskip("inspect_ai")
    from types import SimpleNamespace

    from repere_suites.rca.bench import runner

    ds, _ = fixture_ds
    paid = SimpleNamespace(name="anthropic", kind="inspect_provider", extra={"paid": True})
    monkeypatch.setattr(runner, "load_endpoints", lambda: {"anthropic": paid})
    cfg = _cfg(tmp_path, dataset={"source": "local", "path": str(ds.root)}, model={"endpoint": "anthropic"},
               output_dir=str(tmp_path / "runs"))
    with pytest.raises(SystemExit, match="allow_paid: true in the experiment config"):
        runner.run_experiment(cfg)


# ---------------------------------------------------------------------------
# Solver: void rows, leakage, exact tool budget (mockllm with scripted outputs)
# ---------------------------------------------------------------------------


def _run_info():
    return {"experiment_id": "t", "run_id": "r", "harness": {"commit": None, "dirty": None},
            "model": {"model_id": "mockllm/model", "revision": None, "endpoint": "mockllm"}, "generation": {},
            "dataset": {"dataset_id": "d", "content_sha256": "0" * 64},
            "knowledge_base": {"corpus_version": "v", "synthetic": True}}


def _eval_one(tmp_path, cfg, cond_id, ds, answers, case_id, *, outputs=None, retriever=None):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from repere_suites.rca.bench.experiment import CONDITIONS
    from repere_suites.rca.bench.runner import make_task, rows_from_log

    q = next(q for q in ds.questions if q["id"] == case_id)
    cond = CONDITIONS[cond_id]
    task = make_task(cfg, cond, ds, [q], answers, vision=False, retriever=retriever)
    model = get_model("mockllm/model", custom_outputs=outputs or [])
    (log,) = inspect_eval(task, model=model, epochs=1, log_dir=str(tmp_path / "logs"), log_format="json",
                          display="none", fail_on_error=False, score_display=False)
    rows = rows_from_log(log, _run_info(), cond, {q["id"]: q}, {}, lambda tok: None)
    return log.samples[0], rows[0], q


class _StubRetriever:
    mode, backend = "keyword", "stub"

    def __init__(self, rec):
        self.rec, self.calls = rec, 0

    def retrieve(self, question, *, k=5, expert_ids=None):
        self.calls += 1
        return self.rec


def test_retrieval_error_voids_the_row_without_calling_the_model(tmp_path, fixture_ds):
    """A failed retrieval is an infrastructure failure, not a recall failure (#22)."""
    pytest.importorskip("inspect_ai")
    from repere_suites.rca.bench.retrieval import RetrievalRecord

    ds, answers = fixture_ds
    rec = RetrievalRecord(mode="keyword", backend="stub", question="q", search_query="q",
                          error="Atlas /v1/search: unreachable")
    s, row, _ = _eval_one(tmp_path, _cfg(tmp_path), "E1", ds, answers, "rca-syn-clockdrift-001",
                          retriever=_StubRetriever(rec))
    assert not s.model_usage, "the model was called"
    assert row["status"] == "void" and row["failure_reason"] == "retrieval_error"
    assert row["scientific_score"] is None and row["retrieval_recall"] is None
    assert row["retrieval_error"].startswith("Atlas")


def test_leaking_evidence_voids_the_row(tmp_path, fixture_ds):
    """Every backend call is checked; a leaking item is dropped and the row is void (kb_leak)."""
    pytest.importorskip("inspect_ai")
    from repere_suites.rca.bench.retrieval import RetrievalRecord, RetrievedItem

    ds, answers = fixture_ds
    q = next(q for q in ds.questions if q["id"] == "rca-syn-clockdrift-001")
    leak = RetrievedItem(id="doc:leak", kind="document", title="copied", text=q["question"], rank=1, score=1.0)
    ok = RetrievedItem(id="doc:ok", kind="document", title="fine", text="Clock drift primer.", rank=2, score=0.5)
    rec = RetrievalRecord(mode="keyword", backend="stub", question="q", search_query="q", items=[leak, ok])
    s, row, _ = _eval_one(tmp_path, _cfg(tmp_path), "E1", ds, answers, q["id"], retriever=_StubRetriever(rec))
    assert not s.model_usage
    assert row["status"] == "void" and row["failure_reason"] == "kb_leak"
    assert row["leak_flags"] == ["doc:leak"]
    assert row["retrieved_ids"] == ["doc:ok"]
    assert "[doc:leak]" not in row["prompt"]


def _tool_turn(n, start):
    from inspect_ai.model import ChatMessageAssistant, ModelOutput
    from inspect_ai.tool import ToolCall

    calls = [ToolCall(id=f"call{start + i}", function="list_case_files", arguments={}) for i in range(n)]
    out = ModelOutput.from_content("mockllm/model", "")
    out.choices[0].message = ChatMessageAssistant(content="", tool_calls=calls, model="mockllm/model")
    out.choices[0].stop_reason = "tool_calls"
    return out


def test_tool_budget_is_exact_and_recorded(tmp_path, fixture_ds):
    """max_tool_calls=3 with 2 parallel calls per turn: 3 run, 1 dropped, then a tool-free answer (#20)."""
    pytest.importorskip("inspect_ai")
    from inspect_ai.model import ModelOutput

    ds, answers = fixture_ds
    final = ModelOutput.from_content("mockllm/model", "no JSON here")
    outputs = [_tool_turn(2, 0), _tool_turn(2, 2), final]
    s, row, _ = _eval_one(tmp_path, _cfg(tmp_path), "E5", ds, answers, "rca-syn-clockdrift-001",
                          outputs=outputs)
    tool_msgs = [m for m in s.messages if m.role == "tool"]
    assert len(tool_msgs) == 3
    assert s.store["n_tool_calls_executed"] == 3 and s.store["tool_calls_dropped"] == 1
    assert s.store["budget_exhausted"] is True
    assert any(m.role == "user" and "Tool budget spent" in m.text for m in s.messages)
    assert s.output.completion == "no JSON here"
    assert row["status"] == "scored"
    assert row["budget_exhausted"] is True and row["tool_calls_dropped"] == 1
    assert row["failure_reason"] == "budget_exhausted:tool_calls"
    assert row["scorer_failure_reason"] == "unparseable_answer"
    assert len(row["tool_calls"]) == 3


def test_tool_budget_not_hit_is_not_exhausted(tmp_path, fixture_ds):
    pytest.importorskip("inspect_ai")
    from inspect_ai.model import ModelOutput

    ds, answers = fixture_ds
    final = ModelOutput.from_content("mockllm/model", "no JSON here")
    s, row, _ = _eval_one(tmp_path, _cfg(tmp_path), "E5", ds, answers, "rca-syn-clockdrift-001",
                          outputs=[_tool_turn(1, 0), final])
    assert s.store["n_tool_calls_executed"] == 1 and s.store["budget_exhausted"] is False
    assert row["budget_exhausted"] is False
    assert row["failure_reason"] == "unparseable_answer"


# ---------------------------------------------------------------------------
# Scoring without a model: a correct answer scores 1.0
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_ds(tmp_path_factory):
    pytest.importorskip("obspy")
    from repere_suites.rca.bench.dataset import load_local
    from repere_suites.rca.bench.fixture import build_dataset

    root = tmp_path_factory.mktemp("rca_fixture") / "ds"
    build_dataset(root, partition="dev")
    ds = load_local(root)
    return ds, ds.reference_answers()


def _correct_completion(q, a) -> str:
    if a["should_abstain"]:
        return 'Not in the evidence.\n{"answer": {}, "abstain": true, "citations": [], "confidence": 0.9}'
    cites = list(a["gold_evidence_ids"])
    body = {"answer": dict(a["reference"]), "abstain": False, "citations": cites, "confidence": 0.8}
    return "Reasoning ...\n" + json.dumps(body)


def test_correct_answers_score_one(fixture_ds):
    from repere_suites.rca.bench.report import aggregate
    from repere_suites.rca.bench.scoring import score_response

    ds, answers = fixture_ds
    rows = []
    for q in ds.questions:
        a = answers[q["id"]]
        m = score_response(q, a, _correct_completion(q, a), retrieved_ids=a["expert_evidence_ids"],
                           condition_retrieval="expert", tools_offered=False, tool_calls=[],
                           stop_reason="stop")
        assert m["scientific_score"] == 1.0, (q["id"], m["failure_reason"], m["per_field"])
        assert m["task_success"] is True
        assert m["well_formed"] is True
        assert m["failure_reason"] is None
        assert m["abstention_correct"] is True
        if not a["should_abstain"]:
            assert m["answer_accuracy"] == 1.0
            assert m["citation_validity"] == 1.0 and m["citation_support"] == 1.0
            assert m["fabricated_citations"] == 0
        if a["gold_evidence_ids"]:
            assert m["retrieval_recall"] == 1.0
        rows.append({"condition": "E4", "case_id": q["id"], "observation_id": q["observation_id"],
                     "epoch": 1, "status": "scored", "failure_reason": m["failure_reason"], **m})
    (s,) = aggregate(rows)
    assert s["scientific_score_mean"] == 1.0
    assert s["n_observations"] == len(ds.questions)


def test_wrong_and_truncated_answers(fixture_ds):
    from repere_suites.rca.bench.scoring import score_response

    ds, answers = fixture_ds
    q = next(q for q in ds.questions if q["id"] == "rca-syn-clockdrift-001")
    a = answers[q["id"]]
    wrong = dict(a["reference"])
    wrong["drift_s_per_day"] = float(wrong["drift_s_per_day"]) * 3
    m = score_response(q, a, json.dumps({"answer": wrong, "abstain": False}), retrieved_ids=[],
                       condition_retrieval="none", tools_offered=False)
    assert m["scientific_score"] == 0.5
    assert m["failure_reason"] == "wrong_value: drift_s_per_day"
    m = score_response(q, a, 'Step 1: fit a line to the', retrieved_ids=[], condition_retrieval="none",
                       tools_offered=False, stop_reason="max_tokens")
    assert m["failure_reason"] == "truncated_max_tokens"
    assert m["scientific_score"] == 0.0
    # abstaining on an answerable case is a false abstention
    m = score_response(q, a, '{"answer": {}, "abstain": true}', retrieved_ids=[],
                       condition_retrieval="none", tools_offered=False)
    assert m["failure_reason"] == "false_abstention" and m["scientific_score"] == 0.0
