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
