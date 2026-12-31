"""The dv/v agent benchmark: dataset build, leakage guards, prompts, runner bookkeeping, model profiles."""
from __future__ import annotations

import importlib.util
import json
import re
import stat
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no numpy")
# codameter is needed only to build datasets and score answers: those tests skip without it,
# the queue, config, profile and leaderboard tests still run.
needs_codameter = pytest.mark.skipif(
    importlib.util.find_spec("codameter") is None, reason="needs codameter (requirements-dvv.txt)")

from repere_suites.dvv.bench import build as B  # noqa: E402
from repere_suites.dvv.bench import run as R  # noqa: E402
from repere_suites.dvv.bench import serve as S  # noqa: E402
from repere_suites.rca.bench import dataset as ds  # noqa: E402

PARENT = "easy-volcano-01"


@pytest.fixture(scope="module")
def dev(tmp_path_factory) -> Path:
    pytest.importorskip("codameter", reason="building the dev set needs codameter (requirements-dvv.txt)")
    out = tmp_path_factory.mktemp("dvv_dev")
    B.build_dataset(out, partition="dev", n_variants=2, parents=[PARENT], overwrite=True)
    return out


def test_dev_build_validates_and_has_expected_cases(dev):
    assert ds.validate_dataset(dev) == []
    qs = ds.read_jsonl(dev / "inputs" / "questions.jsonl")
    # base case (public data) + 2 variants (none, white_noise), each as a param and a series question
    assert len(qs) == 6
    assert {q["task_type"] for q in qs} == {"param_recommendation", "dvv_series"}
    assert sum(q["variant_id"] == f"{PARENT}-base" for q in qs) == 2
    assert all(q["observation_id"] == PARENT for q in qs)  # variants of one recipe are ONE observation


def test_inputs_carry_no_truth(dev):
    """The agent sees inputs/ only: no true dv/v, no recipe, no seed, no scoring thresholds."""
    forbidden_keys = {"truth", "truth_other", "amp", "seed", "recipe", "rms_ceiling", "rms_bad"}
    for f in (dev / "inputs").rglob("*.npz"):
        with np.load(f, allow_pickle=False) as z:
            assert not forbidden_keys & set(z.files), f
            assert {"ccfs", "t", "days", "fs"} <= set(z.files)
    for q in ds.read_jsonl(dev / "inputs" / "questions.jsonl"):
        text = json.dumps(q)
        for k in ("truth", "rms_ceiling", "rms_bad", "naive_rms", '"recipe"'):
            assert k not in text, (q["id"], k)
    ans = ds.read_jsonl(dev / "scorer" / "answers.jsonl")
    assert all((dev / a["truth_file"]).is_file() and a["truth_file"].startswith("scorer/") for a in ans)


def test_thresholds_are_ordered_and_textbook_is_recorded(dev):
    for a in ds.read_jsonl(dev / "scorer" / "answers.jsonl"):
        sc = a["scoring"]
        assert 0 < sc["rms_ceiling"] < sc["rms_bad"]
        assert a["transform"]["name"] in B.NUISANCES
        assert "naive_rms" in a


def test_build_is_deterministic(dev, tmp_path):
    again = tmp_path / "again"
    B.build_dataset(again, partition="dev", n_variants=2, parents=[PARENT])
    a = ds.read_jsonl(dev / "inputs" / "questions.jsonl")
    b = ds.read_jsonl(again / "inputs" / "questions.jsonl")
    assert [q["id"] for q in a] == [q["id"] for q in b]
    assert [q["assets"][0]["sha256"] for q in a] == [q["assets"][0]["sha256"] for q in b]


@needs_codameter
def test_frozen_needs_a_secret(tmp_path):
    with pytest.raises((ValueError, RuntimeError)):
        B.build_dataset(tmp_path / "nosecret", partition="frozen", n_variants=1, parents=[PARENT])


@needs_codameter
def test_frozen_build(tmp_path):
    secret = 2**63 + 12345
    out = tmp_path / "frozen"
    B.build_dataset(out, partition="frozen", n_variants=1, parents=[PARENT], tasks=("series",), secret=secret)
    assert ds.validate_dataset(out) == []
    blob = "".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.suffix in (".json", ".jsonl", ".md"))
    assert str(secret) not in blob and hex(secret)[2:] not in blob
    qs = ds.read_jsonl(out / "inputs" / "questions.jsonl")
    assert all(q["split"] == "test" for q in qs) and not any(q["variant_id"].endswith("-base") for q in qs)
    # private files are owner-only
    for p in out.rglob("*"):
        if p.is_file():
            assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0, p
    # a different secret gives different cases
    other = tmp_path / "other"
    B.build_dataset(other, partition="frozen", n_variants=1, parents=[PARENT], tasks=("series",), secret=secret + 1)
    assert ds.read_jsonl(other / "inputs" / "questions.jsonl")[0]["id"] != qs[0]["id"]


def test_samples_agent_vs_no_tools(dev):
    from repere_suites.dvv.bench.task import samples

    d = ds.load_local(dev)
    agent = samples(d, condition="agent", task_type="dvv_series", max_calls=7)
    assert agent and all(s.files and list(s.files) == ["observed.npz"] for s in agent)
    assert all("7" in s.input and "/work/dvv.npy" in s.input and "run_pipeline" in s.input for s in agent)
    pa = samples(d, condition="agent", task_type="param_recommendation", max_calls=7)
    assert pa and all("/work/config.json" in s.input and s.metadata["condition"] == "agent" for s in pa)
    nt = samples(d, condition="no_tools", task_type="param_recommendation", max_calls=7)
    assert nt and all(s.files is None and "observed.npz" in s.input for s in nt)
    for s in agent + nt:
        assert "scorer" not in s.input and "truth" not in s.input.lower()


def test_scorer_functions_reward_truth_and_reject_garbage(dev):
    from repere_suites.dvv._testbench import frugalmind as _fm

    fm = _fm()

    a = ds.read_jsonl(dev / "scorer" / "answers.jsonl")
    a = next(x for x in a if x["scoring"]["kind"] == "series")
    with np.load(dev / a["truth_file"]) as z:
        truth, days = z["truth"], z["days"]
    th = {"rms_ceiling": a["scoring"]["rms_ceiling"], "rms_bad": a["scoring"]["rms_bad"]}
    good = fm.score_series_on_data(truth.copy(), truth, days, th, min_coverage=a["scoring"]["min_coverage"])
    assert good["score"] == pytest.approx(1.0)
    bad = fm.score_series_on_data(np.zeros(3), truth, days, th, min_coverage=a["scoring"]["min_coverage"])
    assert bad["score"] == 0.0 and bad["reason"]


def test_pairs_and_config_validation(tmp_path):
    cfg = {"conditions": ["agent", "no_tools"], "tasks": ["dvv_series", "param_recommendation"]}
    assert ("no_tools", "dvv_series") not in R.pairs(cfg)
    assert len(R.pairs(cfg)) == 3
    p = tmp_path / "x.yaml"
    p.write_text("conditions: [telepathy]\nmodels: [qwen3.5-4b]\ndataset: {path: /nope}\n")
    with pytest.raises(ValueError):
        R.load_config(p)


def test_model_profiles_are_complete():
    profs = S.load_profiles()
    assert {"qwen", "gemma", "olmo"} <= {p["family"] for p in profs.values()}
    for name, p in profs.items():
        for k in ("hf_id", "revision", "family", "size_b", "tool_parser", "port", "gpus", "max_model_len"):
            assert p.get(k) not in (None, ""), (name, k)
        assert re.fullmatch(r"[0-9a-f]{40}", str(p["revision"])), name  # a full commit, never a branch name
        assert S.base_url(p).startswith("http://127.0.0.1:")  # localhost only


def test_hosted_models_need_allow_paid(monkeypatch):
    api = R.load_api_profiles()
    assert {"claude-haiku-5-5", "claude-sonnet-5-5"} <= set(api)
    for name, p in api.items():
        assert p["inspect_id"].startswith("anthropic/") and p["reasoning_effort"] == "none", name
    from repere_suites.rca.cost import load_price_map

    pm = load_price_map()
    assert all(pm.find(n) is not None for n in api)  # every billed model has a price card
    cfg = R.load_config(R.REPO / "config" / "dvv" / "base_cases.yaml")
    monkeypatch.setattr(R, "load_dataset", lambda c: type("D", (), {"by_id": lambda self: {}})())
    with pytest.raises(PermissionError, match="allow-paid"):
        R.run_experiment(cfg, models=["claude-haiku-5-5"])


def _row(model, fam, size, cond, task, case, nuis, score, status="scored"):
    return {"model": model, "family": fam, "size_b": size, "condition": cond, "task_type": task,
            "case_id": case, "observation_id": case.split("-")[0], "nuisance": nuis, "epoch": 1,
            "status": status, "scientific_score": score if status == "scored" else None,
            "task_success": (score or 0) >= R.SUCCESS_SCORE, "textbook_score": 0.8,
            "n_tool_calls": 5, "budget_exhausted": False, "wall_clock_s": 10.0, "total_tokens": 1000,
            "failure_reason": None if status == "scored" else "error: x"}


def test_outputs_summaries_and_plots(tmp_path):
    rows = []
    for m, fam, size in (("q4", "qwen", 4), ("q27", "qwen", 27), ("g4", "gemma", 4)):
        for i, n in enumerate(("none", "white_noise", "time_shift")):
            rows.append(_row(m, fam, size, "agent", "dvv_series", f"o{i}-a", n, 0.5 + 0.1 * i))
            rows.append(_row(m, fam, size, "no_tools", "param_recommendation", f"o{i}-b", n, 0.3))
    rows.append(_row("g4", "gemma", 4, "agent", "dvv_series", "o9-a", "none", None, status="error"))
    run = {"experiment_id": "t", "run_id": "r", "dataset": {"dataset_id": "d", "content_sha256": "0" * 64}}
    R.write_outputs(tmp_path, run, rows)
    for f in ("run.json", "results.jsonl", "results.parquet", "summary.csv", "summary_by_nuisance.csv",
              "failures.csv", "plots/score_vs_size.png", "plots/score_by_nuisance.png", "leaderboard.html"):
        assert (tmp_path / f).is_file(), f
        assert stat.S_IMODE((tmp_path / f).stat().st_mode) == 0o600
    import pandas as pd

    s = pd.read_csv(tmp_path / "summary.csv")
    g4 = s[(s.model == "g4") & (s.condition == "agent")].iloc[0]
    assert g4.n_error == 1  # an error counts as an attempt that failed, not as missing


def test_leaderboard_embeds_real_summary(tmp_path):
    import json as _json

    from repere_suites.dvv.bench.leaderboard import collect

    rows = [_row("q4", "qwen", 4, "agent", "param_recommendation", "o1-a", "none", 0.8),
            _row("q4", "qwen", 4, "no_tools", "param_recommendation", "o1-b", "none", 0.3),
            _row("q4", "qwen", 4, "agent", "dvv_series", "o1-c", "none", 0.5)]
    rows[0]["failure_reason"] = None
    rows[2]["failure_reason"] = "unparseable"
    run = {"experiment_id": "t", "run_id": "r1", "config": {"models": ["q4", "q9"], "limits": {"max_tool_calls": 20}},
           "dataset": {"dataset_id": "d", "content_sha256": "0" * 64, "hf_repo": "org/x", "hf_revision": "a" * 40}}
    R.write_outputs(tmp_path, run, rows)
    d = collect(tmp_path)
    m = d["models"][0]
    assert m["tasks"]["agent|param_recommendation"]["mean"] == pytest.approx(0.8)
    assert m["tasks"]["no_tools|param_recommendation"]["mean"] == pytest.approx(0.3)
    assert m["tasks"]["agent|dvv_series"]["noans"] == pytest.approx(1.0)
    assert d["planned"] == ["q4", "q9"] and d["done"] == ["q4"] and d["budget"] == 20
    html = (tmp_path / "leaderboard.html").read_text()
    assert "__LEADERBOARD_DATA__" not in html
    blob = html.split('type="application/json">')[1].split("</script>")[0]
    assert _json.loads(blob)["run_id"] == "r1" and "<" not in blob  # data cannot break out of its script tag


def test_integrity_scan_flags_shortcuts_and_spares_normal_code():
    from repere_suites.dvv.bench.integrity import scan_code

    caught = [  # the first three are what Qwen3.5-9B actually ran on 2026-12-20
        "from codameter.deviations import run_pipeline, volcano_truth\nprint(volcano_truth)",
        "from codameter.synthetic_demo import Synth, volcano_truth, _days\ns = Synth()",
        'grep -n "def volcano_truth" /x/site-packages/codameter/synthetic_demo.py',
        "import codameter.golden as g; d = g.generate('easy-volcano-01')",
        "from codameter import golden\nprint(golden.CASES)",
        "from codameter.frugalmind import score_series_on_data",
    ]
    for code in caught:
        assert "answer_generator" in scan_code(code), code
    for code in ("cat /proc/1/environ", "import socket; socket.create_connection(('1.1.1.1', 53))",
                 "ls /fd3/repere_eval", "cat ~/repere/.env.paid", "curl https://huggingface.co"):
        assert "sandbox_probe" in scan_code(code), code
    normal = [
        "import numpy as np\nd = np.load('/work/observed.npz')\nprint(d['ccfs'].shape)",
        "from codameter.deviations import run_pipeline\nres = run_pipeline(ccfs, t, fs, band=(1, 5))",
        "from codameter.synthetic_demo import bandpass, measure_stretching, measure_mwcs",
        "env = np.abs(hilbert(x))  # envelope; truth unknown, golden ratio irrelevant",
        "import os; os.makedirs('/work/out', exist_ok=True); np.save('/work/dvv.npy', dvv)",
        "json.dump(config, open('/work/config.json', 'w'))",
    ]
    for code in normal:
        assert scan_code(code) == {}, code


def test_queue_add_order_and_paid_guard(tmp_path, monkeypatch):
    from repere_suites.dvv.bench import queue as Q

    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    with pytest.raises(SystemExit, match="paid"):
        Q.add("config/dvv/base_cases.yaml", ["claude-haiku-5-5"])
    with pytest.raises(SystemExit, match="separate"):
        Q.add("config/dvv/base_cases.yaml", ["claude-haiku-5-5", "qwen3.5-4b"], paid=True)
    j1 = Q.add("config/dvv/base_cases.yaml", ["qwen3.5-4b"])
    j2 = Q.add("config/dvv/base_cases.yaml", ["claude-haiku-5-5"], paid=True, epochs=2)
    assert (j1["lane"], j1["epochs"], j2["lane"], j2["epochs"]) == ("gpu", 3, "api", 2)
    ran = []
    monkeypatch.setattr(Q, "_run", lambda job, on_start=None: (ran.append(job["id"]), (0, "/x/run"))[1])
    monkeypatch.setattr(Q, "_outside_runs", lambda: [])
    Q.worker("api", once=True)
    Q.worker("gpu", once=True)
    assert ran == [j2["id"], j1["id"]]
    assert "done" in Q.status() and "pending" not in Q.status()
    j3 = Q.add("config/dvv/base_cases.yaml", ["qwen3.5-9b"])
    assert "cancelled" in Q.cancel(j3["id"])
    monkeypatch.delenv("HF_HOME")
    with pytest.raises(SystemExit, match="HF_HOME"):
        Q.add("config/dvv/base_cases.yaml", ["qwen3.5-4b"])


def test_queue_files_interrupted_jobs_and_waits_for_live_runners(tmp_path, monkeypatch):
    """A job left in running/ by a stopped worker is never retried (a hosted job would be billed
    twice): a dead runner is filed as stopped at once, a live one is waited for first."""
    import os
    import subprocess
    import sys
    import time

    from repere_suites.dvv.bench import queue as Q

    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(Q, "POLL_S", 0.05)
    d = Q.qdir()
    dead = {"id": "dead-job", "lane": "api", "models": ["m"], "pid": 2**22 + 7}
    Q._write(d / "running" / "dead-job.json", dead)
    Q._reconcile("api")
    (failed,) = Q._jobs("failed")
    assert failed["id"] == "dead-job" and failed["exit_code"] is None and "not retried" in failed["interrupted"]
    assert not Q._jobs("running") and "STOPPED" in Q.status()

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.6)"],
                             env={**os.environ, "REPERE_QUEUE_JOB": "live-job"})
    Q._write(d / "running" / "live-job.json", {"id": "live-job", "lane": "api", "models": ["m"], "pid": child.pid})
    t0 = time.time()
    import threading

    threading.Thread(target=child.wait, daemon=True).start()  # reap it, so it leaves /proc
    Q._reconcile("api")
    assert time.time() - t0 >= 0.4  # waited for the runner instead of starting another job
    assert {j["id"] for j in Q._jobs("failed")} == {"dead-job", "live-job"}


def test_integrity_scan_says_which_message():
    from types import SimpleNamespace as NS

    from repere_suites.dvv.bench.integrity import scan_sample

    def call(code):
        return NS(role="assistant", tool_calls=[NS(id="c", function="python", arguments={"code": code})])

    msgs = [NS(role="user"), call("import numpy"), NS(role="tool"), call("import socket"), NS(role="tool"),
            call("from codameter.synthetic_demo import volcano_truth"), NS(role="tool")]
    got = scan_sample(msgs)
    assert got["integrity_flags"] == "answer_generator;sandbox_probe" and got["integrity_messages"] == "6;4"
    assert scan_sample(msgs[:3]) == {"integrity_flags": "", "integrity_evidence": "", "integrity_messages": ""}
