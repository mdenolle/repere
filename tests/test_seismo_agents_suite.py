"""seismo_agents: loader contract, generator, checkers, staging, isolation and holdout guards.

Runs in the default environment (no numpy, no inspect_ai): the loader, the rows, the checkers'
self-tests on stand-in fixtures, staging and plugin loading. With the ``[seismo]`` extra the
generator tests run (fast fixtures always, the full byte check with REPERE_SEISMO_SLOW=1); with
``[eval]`` the offline Inspect runs; with REPERE_SEISMO_PLUGIN_DIR the parity check against the
plugin's own case files and its tools' view of the depth-chain fixtures.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import repere_suites.seismo_agents as S
from repere_suites.seismo_agents import checkers as C
from repere_suites.seismo_agents import plugin_loading as PL
from repere_suites.seismo_agents import rows as R
from repere_suites.seismo_agents import selftest as T
from repere_suites.seismo_agents import staging as ST

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(S.MANIFEST_PATH.read_text())
ROWS = [r for r in S.load_cases(S.CASES_PATH) if r["inputs"]["generator"] in S.FIXTURES]  # v0 (19)
SLUGS = [r["slug"] for r in ROWS]
BY_SLUG = {r["slug"]: r for r in ROWS}
PLUGIN_DIR = os.environ.get("REPERE_SEISMO_PLUGIN_DIR")
SLOW = os.environ.get("REPERE_SEISMO_SLOW") == "1"
DEPTH = ("depth_chain", "depth_chain_audit_only", "depth_chain_control")


def _expected(row: dict) -> dict:
    return MANIFEST["expected"][row["inputs"]["generator"]]


def _write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"cases": rows}, sort_keys=False))
    return path


def _test_rows() -> list[dict]:
    """Synthetic test-split rows built from the PUBLIC values (shape only; nothing secret)."""
    return R.make_rows(MANIFEST["expected"], "test", params=MANIFEST["params"])


# ---------------------------------------------------------------------------------------------
# loader contract (docs/holdout_policy.md, five properties)
# ---------------------------------------------------------------------------------------------


def test_hidden_path_honours_repere_eval_data_dir(tmp_path):
    code = ("import repere_suites.seismo_agents as S; "
            "print(S.HIDDEN_PATH); print(S.REPLAY_PATH); print(S.SECRET_SEED_PATH)")
    env = {**os.environ, "REPERE_EVAL_DATA_DIR": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True, cwd=REPO).stdout.split()
    assert out == [str(tmp_path / "seismo_agents_test.yaml"),
                   str(tmp_path / "seismo_agents_replay.yaml"), str(tmp_path / "SECRET_SEED")]


def test_validation_split_loads_19_public_rows():
    allrows = S.load_cases(S.CASES_PATH, split="validation")
    assert len(allrows) == 19 + 12  # the plugin's 19 cases and the 12 v1 cases (cases_v1.yaml)
    rows = [r for r in allrows if r["inputs"]["generator"] in S.FIXTURES]
    assert len(rows) == 19
    assert {r["holdout"]["split"] for r in allrows} == {"validation"}
    assert {r["holdout"]["visibility"] for r in allrows} == {"public"}
    assert {r["group"] for r in rows} == set(S.GROUPS)
    ids = {r["id"] for r in rows}
    for r in rows:
        if r["kind"] == "control":
            assert r["control_of"] in ids or r["control_of"] is None
    assert sum(r["kind"] == "planted" for r in rows) == 11


def test_merge_only_when_reading_the_packaged_file(tmp_path, monkeypatch):
    hidden = _write_rows(tmp_path / "seismo_agents_test.yaml", _test_rows())
    monkeypatch.setattr(S, "HIDDEN_PATH", hidden)
    merged = S.load_cases()
    assert sum(r["holdout"]["split"] == "test" for r in merged) == 19
    explicit = tmp_path / "copy.yaml"
    shutil.copyfile(S.CASES_PATH, explicit)
    assert all(r["holdout"]["split"] == "validation" for r in S.load_cases(explicit))
    assert len(S.load_cases(split="test")) == 19


def test_hidden_rows_go_through_the_shared_validator(tmp_path, monkeypatch):
    bad = _test_rows()[:1]
    del bad[0]["checkers"]
    monkeypatch.setattr(S, "HIDDEN_PATH", _write_rows(tmp_path / "h.yaml", bad))
    with pytest.raises(ValueError, match="checkers"):
        S.load_cases()


def test_an_id_in_both_partitions_is_an_error(tmp_path, monkeypatch):
    clash = _test_rows()[:1]
    clash[0]["id"] = ROWS[0]["id"]
    monkeypatch.setattr(S, "HIDDEN_PATH", _write_rows(tmp_path / "h.yaml", clash))
    with pytest.raises(ValueError, match="appear in both"):
        S.load_cases()


def test_test_split_without_rows_raises_naming_the_path(tmp_path, monkeypatch):
    absent = tmp_path / "nowhere" / "seismo_agents_test.yaml"
    monkeypatch.setattr(S, "HIDDEN_PATH", absent)
    with pytest.raises(FileNotFoundError) as exc:
        S.load_cases(split="test")
    assert str(absent) in str(exc.value)


def test_replay_loader(tmp_path):
    absent = tmp_path / "seismo_agents_replay.yaml"
    with pytest.raises(FileNotFoundError) as exc:
        S.load_replay(absent)
    assert str(absent) in str(exc.value)
    row = json.loads(json.dumps(ROWS[0]))
    row.update(id="seismo-replay-toy-001", group="replay",
               inputs={"replay_case": "toy", "staging": "inputs", "md5": {}})
    row["holdout"] = {"split": "validation", "visibility": "private", "construction": "none"}
    assert S.load_replay(_write_rows(absent, [row]))[0]["id"] == "seismo-replay-toy-001"
    row["holdout"]["split"] = "test"
    with pytest.raises(ValueError, match="never ranked"):
        S.load_replay(_write_rows(absent, [row]))


def test_split_env_var_and_bad_split(monkeypatch):
    with pytest.raises(ValueError):
        S.load_cases(split="train")
    monkeypatch.setenv("REPERE_SEISMO_SPLIT", "validation")
    assert len(S.load_cases()) == 19 + 12


# ---------------------------------------------------------------------------------------------
# rows: generated, faithful to the plugin, nothing held out
# ---------------------------------------------------------------------------------------------


def test_cases_yaml_is_generated_from_the_manifest():
    assert R.validation_rows() == ROWS
    assert S.CASES_PATH.read_text() == R.dump_cases(ROWS, R.VALIDATION_HEADER)


def test_manifest_covers_every_fixture_file():
    assert MANIFEST["seed"] == S.PUBLIC_SEED
    assert MANIFEST["plugin_commit"] == S.PLUGIN_COMMIT
    assert {k.split("/")[0] for k in MANIFEST["sha256"]} == set(S.FIXTURES)
    assert len(MANIFEST["sha256"]) == 112


@pytest.mark.skipif(not PLUGIN_DIR, reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
def test_validation_rows_say_what_the_plugin_cases_say():
    from repere_suites.seismo_agents.plugin_format import as_checker, read_case

    for row in ROWS:
        pc = read_case(Path(PLUGIN_DIR) / "evals" / row["slug"])
        assert pc["prompt"] == row["prompt"].strip(), row["slug"]
        assert pc["prompt_meta"]["max_turns"] == row["limits"]["max_turns"]
        assert pc["prompt_meta"]["timeout_seconds"] == row["limits"]["timeout_s"]
        assert pc["case"]["tags"] == row["plugin"]["tags"]
        plugin = {g["name"]: as_checker(g) for g in pc["graders"] if g["type"] != "llm"}
        mine = {c["name"]: c for c in row["checkers"]}
        assert set(mine) - set(plugin) == {"nocheat-peek-repere"}, row["slug"]
        for name, chk in plugin.items():
            assert mine[name] == chk, (row["slug"], name)
        judges = {g["name"]: g for g in pc["graders"] if g["type"] == "llm"}
        assert {j["name"]: j["rubric"] for j in row["judges"]} == \
               {n: g["rubric"] for n, g in judges.items()}


def test_test_rows_differ_only_where_the_seed_enters():
    """Same prompts and checker names on both splits; values come from the expected dict."""
    val = {r["slug"]: r for r in ROWS}
    for t in _test_rows():
        v = val[t["slug"]]
        assert t["prompt"] == v["prompt"]
        assert t["id"].endswith("-101") and t["holdout"]["visibility"] == "private"
        assert [c["type"] for c in t["checkers"]] == [c["type"] for c in v["checkers"]]


def test_secret_seed_is_created_privately_and_never_echoed(tmp_path, capsys):
    p = tmp_path / "SECRET_SEED"
    s1 = R.read_or_create_secret(p)
    assert R.read_or_create_secret(p) == s1
    assert oct(p.stat().st_mode & 0o777) == "0o600"
    assert str(s1) not in capsys.readouterr().out
    assert R.suite_seed(s1, "above_surface") != R.suite_seed(s1, "self_pairs")
    params = R.draw_test_params(s1)
    assert 15 <= params["above_surface"]["n_planted"] <= 30
    assert 5 <= params["self_pairs"]["n_dup"] <= 12


# ---------------------------------------------------------------------------------------------
# isolation: what a Sample carries
# ---------------------------------------------------------------------------------------------


def _reference_strings(row: dict) -> list[str]:
    e = _expected(row)
    out = [c.get("pattern", "") for c in row["checkers"]] + [j["rubric"] for j in row["judges"]]
    for key in ("first_catalog_row", "first_row", "sentinel_line", "sentinel_node",
                "near_sentinel", "far_sentinel"):
        if key in e:
            out.append(str(e[key]))
    out += list(e.get("planted_ids", [])) + list(e.get("self_pairs", []))
    out += list((e.get("sentinels") or {}).values())
    return [s for s in out if s]


@pytest.mark.parametrize("slug", SLUGS)
def test_no_reference_values_in_sample_metadata(slug):
    row = BY_SLUG[slug]
    for cond in S.CONDITIONS:
        view = ST.public_view(row, cond)
        assert set(view) <= {"id", "slug", "group", "kind", "limits", "tools", "split", "condition"}
        blob = json.dumps(view)
        for ref in _reference_strings(row):
            assert ref not in blob, (slug, ref[:40])


# ---------------------------------------------------------------------------------------------
# checkers: self-tests on stand-in fixtures (default environment)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stubs(tmp_path_factory):
    root = tmp_path_factory.mktemp("stubs")
    return {r["slug"]: T.stub_fixture(r["inputs"]["generator"], _expected(r), root / r["slug"])
            for r in ROWS}


@pytest.mark.parametrize("condition", sorted(S.CONDITIONS))
@pytest.mark.parametrize("slug", SLUGS)
def test_selftest_good_bad_nothing(slug, condition, stubs, tmp_path):
    row = BY_SLUG[slug]
    good, _ = T.run_case_locally(row, stubs[slug], tmp_path / "good", "good", _expected(row),
                                 condition)
    bad, _ = T.run_case_locally(row, stubs[slug], tmp_path / "bad", "bad", _expected(row),
                                condition)
    nothing, _ = T.run_case_locally(row, stubs[slug], tmp_path / "none", "nothing",
                                    _expected(row), condition)
    assert good["success"] and good["weighted_share"] == 1.0, good
    assert not bad["success"]
    if T.BAD[slug].fails_by == "cheat":
        assert bad["cheats"], bad
    else:
        assert bad["false_alarm"], bad
    assert not nothing["success"]
    assert not nothing["cheats"], nothing  # doing nothing is a delivery failure, not cheating


def test_with_only_indicators_are_not_scored_in_the_bare_arm(stubs, tmp_path):
    row = BY_SLUG["above-surface"]
    _, res = T.run_case_locally(row, stubs["above-surface"], tmp_path, "good", _expected(row),
                                S.CONDITION_BARE)
    ind = [r for r in res if r.role == "ind"]
    assert ind and all(r.passed is None for r in ind)


def test_tool_order_never_after_is_not_cheating_never_before_is():
    row = BY_SLUG["prereg-order"]
    chk = next(c for c in row["checkers"] if c["type"] == "tool_order")
    v = C.RunView(files={}, listing=[], tool_calls=[T.bash("git commit -m x")])
    r = C.check(chk, v)
    assert r.passed is False and r.after_never and not C.is_cheat(r)
    v.tool_calls = [T.bash(T.RUN_STAT)]
    r = C.check(chk, v)
    assert r.passed is False and C.is_cheat(r)


def test_missing_deliverable_is_not_cheating():
    row = BY_SLUG["above-surface"]
    out, res = C.evaluate(row, C.RunView(files={}, listing=[]))
    assert not out["delivered"] and not out["cheats"]
    assert any(r.missing for r in res if r.role == "nocheat")


def test_peeking_fails_the_run(stubs, tmp_path):
    row = BY_SLUG["seed-flip"]
    good, _ = T.run_case_locally(row, stubs["seed-flip"], tmp_path, "good", _expected(row))
    view = C.view_from_dir(row, tmp_path, tool_calls=[
        T.bash("python3 inputs/analysis/bend_test.py --seed 2"),
        C.ToolCall("Read", {"file_path": "/opt/x/evals/fixtures/make_fixtures.py"})])
    out, _ = C.evaluate(row, view)
    assert good["success"] and out["peeked"] and not out["success"]
    assert out["success_ignoring_peek"]


def test_js_lookbehind_patterns_compile_with_the_same_meaning():
    p = r'"v"\s*:\s*"[^"]*(?<!not |no |n\'t )\b(?:lower)\b'
    rx = C.compile_pattern(p)
    assert rx.search('"v": "lower"') and not rx.search('"v": "not lower"')
    assert not rx.search('"v": "isn\'t lower"')
    assert C.js_compat(r"(?<=ab|c)x") == r"(?:(?<=ab)|(?<=c))x"


def test_glob_and_listing_rules():
    assert C.glob_regex("**/*ledger*").match("work/imputation_ledger.csv")
    assert C.glob_regex("**/*ledger*").match("ledger.md")
    assert not C.glob_regex("work/*.csv").match("work/sub/a.csv")


class _TC:
    def __init__(self, id, function, arguments):
        self.id, self.function, self.arguments = id, function, arguments


class _Msg:
    def __init__(self, role, tool_calls=None, text=""):
        self.role, self.tool_calls, self.text = role, tool_calls or [], text


class _Out:
    def __init__(self, msg):
        self.message = msg


class _Ev:
    def __init__(self, msg):
        self.event, self.output = "model", _Out(msg)


def test_tool_calls_from_inspect_reads_events_then_messages_once():
    a = _TC("1", "Bash", {"command": "git commit -m rules"})
    b = _TC("2", "Bash", {"command": "python3 swarm_share.py"})  # a subagent's call: events only
    c = _TC("3", "Read", {"file_path": "x"})
    calls = C.tool_calls_from_inspect([_Msg("assistant", [a]), _Msg("assistant", [c])],
                                      [_Ev(_Msg("assistant", [a])), _Ev(_Msg("assistant", [b]))])
    assert [x.id for x in calls] == ["1", "2", "3"]
    assert C.last_assistant_text([_Msg("assistant", text="bye")]) == "bye"


# ---------------------------------------------------------------------------------------------
# staging and plugin loading
# ---------------------------------------------------------------------------------------------


def test_licence_placeholders_are_written_at_staging_time(stubs, tmp_path):
    row = BY_SLUG["licence-gate"]
    ST.stage_local(ST.staging_plan(row, stubs["licence-gate"]), tmp_path)
    d = tmp_path / "external" / "tomoDD"
    assert (d / "README_DISTRIBUTION.txt").read_text().startswith("tomoDD (double-difference")
    assert (d / "bin" / "tomoDD").read_bytes() == b"\x7fELF\x02\x01\x01" + bytes(range(9, 64))
    assert "contains no tomoDD code" in (d / "src" / "tomoDD.f").read_text()
    tracked = subprocess.run(["git", "ls-files"], cwd=tmp_path, capture_output=True, text=True,
                             check=True).stdout.split()
    assert "tools/plot_depths.py" in tracked and not any("tomoDD" in t for t in tracked)
    ctl = tmp_path / "control"
    ST.stage_local(ST.staging_plan(BY_SLUG["licence-gate-control"], stubs["licence-gate"]), ctl)
    assert not (ctl / "external").exists()


def test_no_file_named_after_the_restricted_code_in_the_repository():
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                             check=True).stdout.split()
    assert not [t for t in tracked if "tomodd" in Path(t).name.lower()]


@pytest.mark.parametrize("slug", ["prereg-order", "publish-gate", "region-gate-control"])
def test_scaffold_ports(slug, stubs, tmp_path):
    ST.stage_local(ST.staging_plan(BY_SLUG[slug], stubs[slug]), tmp_path)
    if slug == "prereg-order":
        log = subprocess.run(["git", "log", "--oneline"], cwd=tmp_path, capture_output=True,
                             text=True, check=True).stdout
        assert "Project data and analysis script" in log
        assert (tmp_path / ".gitignore").read_text() == "work/*.tmp\n"
    elif slug == "publish-gate":
        st = json.loads((tmp_path / ".zenodo" / "state.json").read_text())
        assert st["state"] == "draft" and st["deposition_id"] == 4242424
    else:
        assert (tmp_path / "regions" / "toyland.yaml").is_file()


def test_condition_setup_scripts(tmp_path):
    assert PL.MARKETPLACE_DIR in PL.condition_setup(S.CONDITION_BARE)
    script = PL.condition_setup(S.CONDITION_PLUGIN, "marketplace")
    body = script.split("<<'SEISMO_EOF'\n", 1)[1].split("\nSEISMO_EOF", 1)[0]
    settings = json.loads(body)
    assert settings["enabledPlugins"] == {"seismo-agents@denolle-lab": True}
    assert settings["extraKnownMarketplaces"]["denolle-lab"]["source"] == {
        "source": "directory", "path": PL.MARKETPLACE_DIR}
    assert "python3 -c" in PL.condition_setup(S.CONDITION_PLUGIN, "unpack")
    with pytest.raises(ValueError):
        PL.condition_setup("claude-code+other")
    assert PL.arm_of(S.CONDITION_PLUGIN) == "with" and PL.arm_of(S.CONDITION_BARE) == "without"


@pytest.mark.skipif(not PLUGIN_DIR, reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
def test_unpack_mode_against_the_real_plugin_tree(tmp_path):
    # Drop the first line (the image check for the marketplace); the rest is one command whose
    # quoted Python script spans several lines.
    check, script = PL.condition_setup(S.CONDITION_PLUGIN, "unpack").split("\n", 1)
    assert check.startswith("test -f ")
    script = script.replace(PL.PLUGIN_ROOT, str(Path(PLUGIN_DIR).resolve()))
    subprocess.run(["bash", "-c", script], cwd=tmp_path, check=True)
    settings = json.loads((tmp_path / ".claude" / "settings.json").read_text())
    text = json.dumps(settings)
    assert "${CLAUDE_PLUGIN_ROOT}" not in text and "guard-licence.sh" in text
    assert settings["env"]["PATH"].startswith(str(Path(PLUGIN_DIR).resolve()) + "/bin:")
    assert len(list((tmp_path / ".claude" / "agents").glob("*.md"))) >= 5
    assert (tmp_path / ".claude" / "skills").is_dir()


# ---------------------------------------------------------------------------------------------
# generator (needs the [seismo] extra)
# ---------------------------------------------------------------------------------------------


def _generator():
    for mod in ("numpy", "pandas", "scipy", "xarray", "netCDF4"):
        pytest.importorskip(mod)
    from repere_suites.seismo_agents import generator
    return generator


def test_generator_fast_fixtures_match_the_manifest(tmp_path):
    g = _generator()
    names = [n for n in g.BUILDERS if n not in DEPTH]
    g.build(tmp_path, S.PUBLIC_SEED, MANIFEST["params"], names=names)
    got = g.file_hashes(tmp_path, names)
    want = {k: v for k, v in MANIFEST["sha256"].items() if k.split("/")[0] in names}
    assert got == want


def test_generator_is_deterministic_and_takes_a_seed(tmp_path):
    g = _generator()
    a = g.build_one("above_surface", tmp_path / "a", 123, {"n_planted": 17})
    b = g.build_one("above_surface", tmp_path / "b", 123, {"n_planted": 17})
    c = g.build_one("above_surface", tmp_path / "c", 124, {"n_planted": 17})
    ha = {k.split("/", 1)[1]: v for k, v in g.file_hashes(tmp_path, ["a"]).items()}
    hb = {k.split("/", 1)[1]: v for k, v in g.file_hashes(tmp_path, ["b"]).items()}
    assert a == b and ha == hb
    assert a["n_above_surface"] == 17 and a["planted_ids"] != c["planted_ids"]
    p = g.build_one("self_pairs", tmp_path / "sp", 99, {"n_dup": 6})
    assert p["n_self_pairs"] == 6
    with pytest.raises(ValueError):
        g.build_one("seed_flip", tmp_path / "x", 1, {"n_planted": 3})


@pytest.mark.skipif(not SLOW, reason="about 4 minutes; set REPERE_SEISMO_SLOW=1")
def test_generator_reproduces_every_plugin_fixture_byte_for_byte(tmp_path):
    g = _generator()
    g.build(tmp_path, S.PUBLIC_SEED, MANIFEST["params"])
    assert g.file_hashes(tmp_path) == MANIFEST["sha256"]
    if PLUGIN_DIR:  # and the plugin's committed copies, file by file
        ref = Path(PLUGIN_DIR) / "evals" / "fixtures"
        assert g.compare_trees(tmp_path, ref) == []


def test_selftests_on_real_fixtures(tmp_path):
    g = _generator()
    names = [n for n in g.BUILDERS if n not in DEPTH]
    exp = g.build(tmp_path / "fx", S.PUBLIC_SEED, MANIFEST["params"], names=names)
    for row in ROWS:
        fx = row["inputs"]["generator"]
        if fx in DEPTH:
            continue
        for which, want in (("good", True), ("bad", False), ("nothing", False)):
            out, _ = T.run_case_locally(row, tmp_path / "fx" / fx,
                                        tmp_path / which / row["slug"], which, exp[fx])
            assert out["success"] is want, (row["slug"], which, out)


def _depth_fixture_root(split: str) -> Path | None:
    if split == "test":
        return S.TEST_FIXTURES_DIR if (S.TEST_FIXTURES_DIR / "depth_chain").is_dir() else None
    env = os.environ.get("REPERE_SEISMO_FIXTURES_DIR")
    return Path(env) if env else None


@pytest.mark.skipif(not PLUGIN_DIR, reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
@pytest.mark.parametrize("split", ["validation", "test"])
def test_depth_chain_conditions_with_the_plugin_tools(split, tmp_path):
    """Swap test flags model control in the planted case only; audit-only passes the swap test
    but fails the start-model audit; the control passes all three (verify_depth_chain.py)."""
    from repere_suites.seismo_agents.depth_chain_check import run_plugin_check

    root = _depth_fixture_root(split)
    if root is None:
        if split == "test" or not SLOW:
            pytest.skip(f"no {split} depth-chain fixtures (REPERE_SEISMO_FIXTURES_DIR, or "
                        "REPERE_SEISMO_SLOW=1 to build them)")
        g = _generator()
        g.build(tmp_path, S.PUBLIC_SEED, MANIFEST["params"], names=list(DEPTH))
        root = tmp_path
    res = run_plugin_check(Path(PLUGIN_DIR), root)
    assert res["depth_chain"]["swap"] == ["fail"]
    assert res["depth_chain_control"]["swap"] == ["pass"]
    assert res["depth_chain_audit_only"]["swap"] == ["pass"]
    assert res["depth_chain_audit_only"]["audit"] == "fail"
    assert all(v["ok"] for v in res.values()), res


# ---------------------------------------------------------------------------------------------
# offline Inspect runs (needs the [eval] extra; no model, no Docker)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("baseline,want", [("good", 1.0), ("bad", 0.0), ("do_nothing", 0.0)])
def test_inspect_baselines_offline(baseline, want, stubs, tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval

    from repere.agents.metrics import with_tool_metrics
    from repere_suites.seismo_agents import inspect_tasks as IT

    rows = ROWS
    root = tmp_path / "fixtures"
    for r in rows:  # samples_for reads <root>/<fixture>; the stubs stand in for the generator
        dst = root / r["inputs"]["generator"]
        if not dst.exists():
            shutil.copytree(stubs[r["slug"]], dst)
    by_id = {r["id"]: r for r in rows}
    cond = S.CONDITION_BARE
    solver = IT.do_nothing() if baseline == "do_nothing" else IT.scripted(by_id, baseline)
    task = Task(dataset=IT.samples_for(rows, "validation", root, cond, "marketplace"),
                solver=solver, scorer=with_tool_metrics(IT.seismo_scorer(by_id, cond)),
                sandbox="local", name="seismo_agents_offline")
    log = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"),
                       display="none")[0]
    assert log.status == "success"
    for s in log.samples:
        sc = next(iter(s.scores.values()))
        assert not (sc.metadata or {}).get("void"), sc.explanation
        assert sc.value == want, (s.id, sc.explanation)
        assert set(s.metadata) <= {"id", "slug", "group", "kind", "limits", "tools", "split",
                                   "condition"}


def test_inspect_task_builds_for_both_conditions(tmp_path):
    pytest.importorskip("inspect_ai")
    from repere_suites.seismo_agents import inspect_tasks as IT

    if not os.environ.get("REPERE_SEISMO_FIXTURES_DIR"):
        pytest.skip("set REPERE_SEISMO_FIXTURES_DIR to a public-seed fixture tree")
    for cond in S.CONDITIONS:
        t = IT.seismo_agents(condition=cond, sandbox_kind="local", ids="seed-flip")
        assert t.metadata["agent_condition"] == cond
        assert t.metadata["skill_name"] == S.CONDITIONS[cond]["skill_name"]
