"""With-skill runs are labeled `drafted`; the skill is named by skill_name (docs/leaderboard_conditions.md)."""
import json
from pathlib import Path

from repere.cli import _resolve_skill_for_intent
from repere.leaderboard import NO_SKILL_CONDITION, SKILL_DRAFTED, SKILL_EVALUATED

ROOT = Path(__file__).resolve().parents[1]


def test_with_skill_runs_are_drafted():
    assert _resolve_skill_for_intent("stalta-detection", None) == ("stalta-detection", SKILL_DRAFTED)
    assert _resolve_skill_for_intent(None, "seismo-skill") == ("seismo-data-agent", SKILL_DRAFTED)
    assert _resolve_skill_for_intent(None, None) == (None, NO_SKILL_CONDITION)


def test_published_rows_use_only_known_conditions_and_name_their_skill():
    rows = json.loads((ROOT / "site/data/leaderboard.json").read_text())["leaderboard"]
    allowed = {NO_SKILL_CONDITION, SKILL_DRAFTED, SKILL_EVALUATED}
    assert {r["agent_condition"] for r in rows} <= allowed
    for r in rows:
        if r["agent_condition"] != NO_SKILL_CONDITION:
            assert r.get("skill_name"), "a with-skill row must name its skill for the board's Skill column"


def test_board_shows_a_skill_column():
    html = (ROOT / "site/index.html").read_text()
    assert '<th scope="col">Skill</th>' in html
    assert "skillLabel(r)" in (ROOT / "site/board.js").read_text()


def test_two_skills_on_one_model_write_different_result_files(tmp_path, monkeypatch):
    import repere.cli as cli

    monkeypatch.setattr(cli, "_ollama_generate", lambda **kw: ("", 0.0))
    monkeypatch.setattr(cli.SkillLoader, "get", lambda self, name: None)
    kw = dict(model="m:7b", results_dir=tmp_path, skill_mode="none", condition=None,
              host="http://localhost", timeout_s=1.0)
    a = cli._run_ollama_intent_eval(skill_name="stalta-detection", **kw)
    b = cli._run_ollama_intent_eval(skill_name="dvv-processing", **kw)
    c = cli._run_ollama_intent_eval(skill_name=None, **kw)
    assert len({a, b, c}) == 3
    assert json.loads(a.read_text())["skill_name"] == "stalta-detection"


def test_board_never_labels_a_with_skill_row_as_none():
    import re
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    js = (ROOT / "site/board.js").read_text()
    fn = re.search(r"function skillLabel\(r\) \{.*?\n\}", js, re.S).group(0)
    probe = fn + """
const rows = [
  {agent_condition: "generic-coding-agent", skill_name: "stalta-detection"},
  {agent_condition: "drafted"},
  {agent_condition: "drafted", skill_name: "stalta-detection", skill_version: "v0.3"},
];
console.log(JSON.stringify(rows.map(skillLabel)));
"""
    out = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["none", "skill not recorded", "stalta-detection v0.3"]
