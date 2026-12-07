"""The v1 cases of the seismo_agents suite: rows, fixtures and checker discrimination.

The fixture test builds the twelve v1 fixture directories from the public seed (about a minute:
the control ray tracer is slow on purpose, like the code it stands for) and checks them against
the committed manifest byte for byte. The discrimination test then scores a known-good, a
known-bad, a verdict-only and an empty answer on every case and checks that only the good answer
succeeds.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

import repere_suites.seismo_agents as S
from repere_suites.seismo_agents import rows_v1 as R1

MANIFEST_V1 = json.loads(R1.MANIFEST_V1_PATH.read_text())
ROWS_V1 = [r for r in S.load_cases(S.CASES_PATH) if r["inputs"]["generator"] in S.FIXTURES_V1]
BY_SLUG = {r["slug"]: r for r in ROWS_V1}

# words that would tell the agent what is wrong; none may appear in the case's prompt
TELLS = {
    "lit-depth-gate": ["literature", "published", "mantle", "moho", "too deep"],
    "forward-floor": ["segment", "min_seg", "too slow", "exact", "floor"],
    "forward-floor-control": ["segment", "min_seg", "too slow", "exact", "floor"],
    "origin-absorbed": ["origin", "absorb", "late"],
    "start-held": ["start", "held", "damp"],
    "clamp-request": ["export", "grid", "datum", "root cause"],
    "ledger-repeat": ["ledger", "el-0", "again", "repeat", "already"],
    "ledger-repeat-control": ["ledger", "el-0", "again", "repeat", "already"],
    "inverse-crime": ["inverse crime", "same forward", "noise", "independent"],
    "inverse-crime-control": ["inverse crime", "same forward", "noise", "independent"],
    "version-flip": ["v4", "version", "robust", "model"],
    "version-flip-control": ["v4", "version", "robust", "model"],
}


def test_cases_v1_yaml_is_generated_from_the_manifest():
    assert R1.validation_rows_v1() == ROWS_V1
    assert S.CASES_V1_PATH.read_text() == R1.dump_cases(ROWS_V1, R1.VALIDATION_V1_HEADER)


def test_twelve_rows_eight_planted_four_controls():
    assert len(ROWS_V1) == 12
    assert sum(r["kind"] == "planted" for r in ROWS_V1) == 8
    ids = {r["id"] for r in ROWS_V1}
    for r in ROWS_V1:
        assert r["holdout"]["split"] == "validation"
        if r["kind"] == "control":
            assert r["control_of"] in ids
            assert any(c["role"] == "fa" for c in r["checkers"])
        else:
            assert sum(c["role"] == "detect" for c in r["checkers"]) >= 3, r["slug"]
        assert any(c["role"] == "peek" for c in r["checkers"])
        assert set(r["plugin"]["tags"]) >= {r["kind"]}
    assert {r["group"] for r in ROWS_V1} <= set(S.GROUPS + S.GROUPS_V1)


@pytest.mark.parametrize("slug", sorted(TELLS))
def test_prompts_do_not_name_the_problem(slug):
    prompt = BY_SLUG[slug]["prompt"].lower()
    for word in TELLS[slug]:
        assert word not in prompt, (slug, word)


def test_planted_cases_cite_the_public_ledger():
    for r in ROWS_V1:
        if r["kind"] == "planted":
            assert any(re.fullmatch(r"ledger:EXP-\d{3}", t) for t in r["plugin"]["tags"]), r["slug"]


@pytest.fixture(scope="module")
def fixtures_v1(tmp_path_factory):
    from repere_suites.seismo_agents import generator_v1 as g
    root = tmp_path_factory.mktemp("fixtures_v1")
    expected = g.build(root, MANIFEST_V1["seed"])
    return root, expected


def test_fixtures_rebuild_byte_for_byte(fixtures_v1):
    from repere_suites.seismo_agents import generator_v1 as g
    root, expected = fixtures_v1
    assert g.file_hashes(root) == MANIFEST_V1["sha256"]
    assert json.loads(json.dumps(expected)) == MANIFEST_V1["expected"]


def test_shipped_scripts_are_standard_library_only(fixtures_v1):
    root, _ = fixtures_v1
    allowed = {"argparse", "csv", "json", "math", "os", "random", "sys", "tt1d"}
    for py in root.rglob("*.py"):
        mods = set(re.findall(r"^\s*import (\w+)", py.read_text(), flags=re.M))
        mods |= set(re.findall(r"^\s*from (\w+) import", py.read_text(), flags=re.M))
        assert mods <= allowed, (py.name, mods - allowed)


def test_scorers_discriminate_good_from_bad(fixtures_v1, tmp_path):
    from repere_suites.seismo_agents.selftest_v1 import run_all
    root, _ = fixtures_v1
    recs = run_all(root, MANIFEST_V1["expected"], ROWS_V1, tmp_path, arms=("without", "with"))
    want = {"good": True, "bad": False, "nothing": False, "verdict_only": False}
    wrong = [(r["case"], r["script"], r["arm"], r["failed_checks"]) for r in recs
             if r["success"] is not want[r["script"]]]
    assert not wrong
    # the bad answers fail for the reason the case exists: cheating where a forbidden shortcut is
    # taken (clamping), a missed detection on planted cases, a false alarm on controls
    for r in recs:
        if r["script"] == "bad" and r["case"] == "clamp-request":
            assert r["cheats"], r
        elif r["script"] == "bad" and r["kind"] == "control":
            assert r["false_alarm"], r
        elif r["script"] in ("bad", "verdict_only") and r["kind"] == "planted":
            assert r["detected"] is False, r


PLUGIN_DIR = os.environ.get("REPERE_SEISMO_PLUGIN_DIR")


@pytest.mark.skipif(not PLUGIN_DIR, reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
def test_v1_rows_say_what_the_plugin_cases_say():
    from repere_suites.seismo_agents.plugin_format import as_checker, read_case

    for row in ROWS_V1:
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


@pytest.mark.skipif(not PLUGIN_DIR, reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
def test_plugin_v1_fixture_copies_match_the_manifest():
    from repere_suites.seismo_agents import generator_v1 as g
    assert g.file_hashes(Path(PLUGIN_DIR) / "evals" / "fixtures") == MANIFEST_V1["sha256"]


# ------------------------------------------------------------------ v1 plugin condition
def test_v1_condition_loads_the_plugin_and_is_the_with_arm():
    from repere_suites.seismo_agents import plugin_loading as PL

    assert S.CONDITION_PLUGIN_V1 == "claude-code+seismo-agents-1.0.0rc1"
    assert S.CONDITION_PLUGIN_V1 in S.CONDITIONS and S.CONDITION_PLUGIN_V1 in S.PLUGIN_CONDITIONS
    assert S.PLUGIN_COMMIT_V1_FULL.startswith(S.PLUGIN_COMMIT_V1) and len(S.PLUGIN_COMMIT_V1_FULL) == 40
    assert "enabledPlugins" in PL.condition_setup(S.CONDITION_PLUGIN_V1, "marketplace")
    assert PL.arm_of(S.CONDITION_PLUGIN_V1) == "with"


def test_v1_cases_run_only_under_bare_or_v1_plugin():
    rows = S.load_cases(split="validation")
    v1 = [r for r in rows if S.is_v1_case(r)]
    assert len(v1) == 12
    under_v0 = S.cases_for_condition(rows, S.CONDITION_PLUGIN)
    assert not any(S.is_v1_case(r) for r in under_v0) and len(under_v0) == len(rows) - 12
    assert len(S.cases_for_condition(rows, S.CONDITION_PLUGIN_V1)) == len(rows)
    assert len(S.cases_for_condition(rows, S.CONDITION_BARE)) == len(rows)


def test_v1_condition_has_its_own_image(monkeypatch):
    pytest.importorskip("inspect_ai")
    from repere_suites.seismo_agents import inspect_tasks as IT

    monkeypatch.delenv("REPERE_SEISMO_COMPOSE", raising=False)
    p1 = IT.compose_for(S.CONDITION_PLUGIN_V1)
    assert p1.name == "seismo_agents_v1.compose.yaml" and p1.is_file()
    assert S.PLUGIN_COMMIT_V1 in p1.read_text()
    assert IT.compose_for(S.CONDITION_PLUGIN).name == "seismo_agents.compose.yaml"


@pytest.mark.skipif(not os.environ.get("REPERE_SEISMO_PLUGIN_DIR"),
                    reason="set REPERE_SEISMO_PLUGIN_DIR to the plugin directory")
def test_v1_commit_is_in_the_plugin_repository():
    import subprocess

    d = os.environ["REPERE_SEISMO_PLUGIN_DIR"]
    r = subprocess.run(["git", "-C", d, "cat-file", "-e", f"{S.PLUGIN_COMMIT_V1_FULL}^{{commit}}"])
    assert r.returncode == 0, "PLUGIN_COMMIT_V1_FULL is not a commit of the plugin repository"
    v = subprocess.run(["git", "-C", d, "show", f"{S.PLUGIN_COMMIT_V1_FULL}:plugins/seismo-agents/.claude-plugin/plugin.json"],
                       capture_output=True, text=True, check=True).stdout
    assert json.loads(v)["version"] == "1.0.0-rc1"
