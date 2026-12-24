"""Cross-module contracts of the RCA bench harness (runner <-> retrieval, scoring, experiment).

These pin the seams the per-module fixes rely on: the runner reads the KB
identity from a preflighted retriever (so a synthetic Atlas is labelled
synthetic), passes the tool budget to the scorer, and maps an Inspect limit
through the scorer's own failure-reason contract. Offline: the only server is
the mock Atlas on 127.0.0.1.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest


def _cfg(tmp_path: Path, **kw):
    from repere_suites.rca.bench.experiment import ExperimentConfig, GenerationSettings

    base = {"experiment_id": "t", "description": "", "dataset": {"source": "local", "path": str(tmp_path / "ds")},
            "model": {"endpoint": "mockllm"}, "generation": GenerationSettings(),
            "retrieval": {"backend": "atlas", "k": 4, "graph_hops": 2}, "tool_budget": {"max_tool_calls": 3},
            "conditions": ["E0", "E1", "E3"], "epochs": 1}
    base.update(kw)
    return ExperimentConfig(**base)


def _ds(build_id=None):
    from types import SimpleNamespace

    return SimpleNamespace(provenance=SimpleNamespace(atlas_snapshot={"build_id": build_id} if build_id else None))


@pytest.fixture
def mock_atlas(monkeypatch):
    from repere_suites.rca.bench.mock_services import start_in_thread

    srv, url = start_in_thread(0)
    monkeypatch.setenv("ATLAS_API_URL", url)
    monkeypatch.delenv("ATLAS_API_KEY", raising=False)
    monkeypatch.delenv("ATLAS_BUILD_ID", raising=False)
    yield url
    srv.shutdown()
    srv.server_close()


def test_kb_identity_comes_from_the_preflighted_retriever(tmp_path, mock_atlas):
    """The mock Atlas answers /health with synthetic: true; run.json must say synthetic (no hard-coded False)."""
    from repere_suites.rca.bench import runner

    cfg = _cfg(tmp_path)
    retrievers = runner.make_retrievers(cfg)
    kb = next(retrievers[c.id] for c in cfg.condition_objs() if c.retrieval != "none")
    warnings: list[str] = []
    ident = runner.knowledge_base_identity(cfg, _ds("b1"), [], {}, warnings, retriever=kb)
    assert ident["synthetic"] is True and ident["backend"] == "atlas"
    assert ident["version_check"] == "not applicable (synthetic KB)"
    assert any("SYNTHETIC knowledge base" in w for w in warnings)


def test_kb_identity_without_retriever_preflights_its_own(tmp_path, mock_atlas):
    from repere_suites.rca.bench import runner

    ident = runner.knowledge_base_identity(_cfg(tmp_path), _ds(None), [], {}, [])
    assert ident["synthetic"] is True


def test_preflight_failure_stops_before_any_model_call(tmp_path, monkeypatch):
    from repere_suites.rca.bench import runner

    monkeypatch.setenv("ATLAS_API_URL", "http://127.0.0.1:9")  # discard port: nothing listens
    with pytest.raises(RuntimeError, match="Atlas preflight failed"):
        runner.make_retrievers(_cfg(tmp_path))


def test_runner_uses_the_scorer_limit_contract():
    """No feature probing left: score_response and failure_reason take ``limit_type``."""
    from repere_suites.rca.bench import runner, scoring

    assert "limit_type" in inspect.signature(scoring.score_response).parameters
    assert not hasattr(runner, "_scorer_takes")
    m = {"well_formed": True, "task_success": False, "failure_reason": "wrong:station"}
    assert scoring.failure_reason(m, None, limit_type=runner.BUDGET_LIMIT_TYPE) == "budget_exhausted:tool_calls"


def test_rows_from_log_maps_an_inspect_limit_through_failure_reason(tmp_path):
    """An Inspect limit (message backstop) becomes budget_exhausted:<type>; the scorer's reason is kept."""
    from types import SimpleNamespace

    from repere_suites.rca.bench import runner
    from repere_suites.rca.bench.experiment import CONDITIONS

    q = {"id": "c1", "family": "f", "modalities": ["text"], "difficulty": "easy"}
    score = SimpleNamespace(metadata={"scientific_score": 0.0, "task_success": False, "well_formed": False,
                                      "failure_reason": "unparseable"})
    sample = SimpleNamespace(id="c1", epoch=1, scores={"bench_scorer": score}, store={}, model_usage={},
                             error=None, limit=SimpleNamespace(type="message", limit=14), output=None, uuid="u1",
                             messages=[], total_time=1.0, working_time=1.0, started_at=None, completed_at=None)
    run = {"experiment_id": "t", "run_id": "r", "config_sha256": "x",
           "model": {"endpoint": "mockllm", "model_id": "mockllm/model", "revision": None},
           "harness": {"commit": None, "dirty": None}, "generation": {},
           "dataset": {"dataset_id": "d", "content_sha256": "0"}, "knowledge_base": {}}
    (row,) = runner.rows_from_log(SimpleNamespace(samples=[sample], location="log.json"), run, CONDITIONS["E5"], {"c1": q}, {},
                                  lambda tok: None)
    assert row["failure_reason"] == "budget_exhausted:message"
    assert row["scorer_failure_reason"] == "unparseable"
    assert row["budget_exhausted"] is True and row["sample_limit"] == {"type": "message", "limit": 14}


def test_model_override_changes_config_hash(tmp_path):
    from repere_suites.rca.bench.experiment import load_config

    p = tmp_path / "c.yaml"
    p.write_text(Path(__file__).resolve().parents[1].joinpath("config/rca/pilot.yaml").read_text())
    a, b = load_config(p, model="mockllm"), load_config(p, model="local")
    assert a.model["endpoint"] == "mockllm" and b.model["endpoint"] == "local"
    assert a.config_sha256 != b.config_sha256
    assert "message_limit" not in a.tool_budget


def _write_atlas_config(root: Path) -> Path:
    cfg = root / "experiment.yaml"
    cfg.write_text(
        "schema: rca.experiment.v0.1\n"
        "experiment_id: rca-bench-integration\n"
        "description: offline mockllm run against the SYNTHETIC mock Atlas over HTTP\n"
        "dataset:\n"
        "  source: local\n"
        f"  path: {root / 'ds'}\n"
        "  build_if_missing: fixture\n"
        "  partition: dev\n"
        "model:\n"
        "  endpoint: local\n"
        "  vision: true\n"
        "generation:\n"
        "  temperature: 0.0\n"
        "  max_tokens: 256\n"
        "retrieval:\n"
        "  backend: atlas\n"
        "  k: 4\n"
        "tool_budget:\n"
        "  max_tool_calls: 2\n"
        "conditions: [E0, E1, E4]\n"
        "epochs: 1\n"
        f"output_dir: {root / 'runs'}\n"
    )
    return cfg


def test_offline_run_against_mock_atlas_http(tmp_path, monkeypatch, mock_atlas):
    """End to end: the HTTP mock is labelled synthetic in run.json; bare expert ids void E4
    (retrieval_error, model not called); vision from the config is recorded for mockllm."""
    pytest.importorskip("inspect_ai")
    pytest.importorskip("obspy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")
    import json

    from repere_suites.rca.bench.experiment import load_config
    from repere_suites.rca.bench.runner import run_experiment

    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path / "eval_data"))
    monkeypatch.setenv("INSPECT_LOG_DIR", str(tmp_path / "inspect_default"))
    monkeypatch.delenv("ATLAS_EXPERT_COLLECTION", raising=False)
    cfg = load_config(_write_atlas_config(tmp_path), model="mockllm")
    run_dir = Path(run_experiment(cfg, model_override="mockllm"))
    run = json.loads((run_dir / "run.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines() if line]

    assert run["knowledge_base"]["synthetic"] is True and run["knowledge_base"]["backend"] == "atlas"
    assert any("SYNTHETIC knowledge base" in w for w in run["warnings"])
    assert run["model"]["vision"] is True and run["model"]["vision_source"] == "config"
    assert run["config"]["model"]["endpoint"] == "mockllm"
    by_cond: dict[str, list[dict]] = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    assert {r["status"] for r in by_cond["E0"]} == {"scored"}  # calibration image sent: vision true
    assert {r["status"] for r in by_cond["E1"]} == {"scored"}
    assert all(r["kg_synthetic"] is True for r in rows)
    e4 = by_cond["E4"]
    assert e4 and all(r["status"] == "void" and r["failure_reason"] == "retrieval_error" for r in e4)
    assert all("ATLAS_EXPERT_COLLECTION" in (r["retrieval_error"] or "") for r in e4)
    assert all(not r.get("leak_flags") for r in rows)


def test_fixture_deployment_case_lists_distractors(tmp_path):
    """#24 in the fixture: naming every epoch's sensor fails the sensor field."""
    pytest.importorskip("obspy")
    import json

    from repere_suites.rca.bench.fixture import build_dataset
    from repere_suites.rca.bench.scoring import score_response

    out = tmp_path / "ds"
    build_dataset(out, partition="dev")
    qs = {q["id"]: q for q in map(json.loads, (out / "inputs" / "questions.jsonl").read_text().splitlines())}
    ans = {a["id"]: a for a in map(json.loads, (out / "scorer" / "answers.jsonl").read_text().splitlines())}
    a = ans["rca-syn-deployment-001"]
    others = a["tolerance"]["sensor"]["distractors"]
    assert others and a["reference"]["sensor"] not in others
    q = qs[a["id"]]
    ok = json.dumps({"answer": {"sensor": a["reference"]["sensor"], "epoch_number": a["reference"]["epoch_number"]}})
    every = json.dumps({"answer": {"sensor": " or ".join([a["reference"]["sensor"], *others]),
                                   "epoch_number": a["reference"]["epoch_number"]}})
    kw = {"retrieved_ids": [], "condition_retrieval": "none", "tools_offered": False, "tool_calls": []}
    assert score_response(q, a, ok, **kw)["scientific_score"] == 1.0
    assert score_response(q, a, every, **kw)["scientific_score"] < 1.0
