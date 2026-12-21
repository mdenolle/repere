"""The dashboard weighs categories equally and leaves out what a model could not attempt;
the AgentSeismo summary turns raw scores into skills against the trivial answer."""
from __future__ import annotations

import pytest

from repere_suites.agentseismo.run import skill, summarize
from repere_suites.dashboard.build import assemble, display_name, load_registry


def test_display_names():
    assert display_name("qwen3.5-9b") == "Qwen 3.5 9B"
    assert display_name("gemma4-e4b") == "Gemma 4 E4B"
    assert display_name("olmo3.1-32b") == "OLMo 3.1 32B"
    assert display_name("claude-sonnet-5-5") == "Claude Sonnet 5.5"


def test_registry_has_three_categories_and_every_task_once():
    cats = load_registry()
    assert [c["id"] for c in cats] == ["subsurface_structure_monitoring", "earthquake_catalog_building",
                                      "geophysical_observing_networks"]
    ids = [t["id"] for c in cats for t in c["tasks"]]
    assert len(ids) == len(set(ids))


def _ok(v):
    return {"status": "ok", "skill": v, "lo": v, "hi": v, "n": 1, "epochs": 1}


def test_categories_weigh_equally_and_gaps_give_no_average():
    cats = load_registry()
    full = {"dvv_series": _ok(1.0), "dvv_params": _ok(0.5), "dvv_params_notools": _ok(0.0),
            "phase_picking": _ok(0.2), "event_verification": _ok(0.2), "phase_association": _ok(0.2)}
    text_only = {**full, "phase_picking": {"status": "na", "reason": "text-only"}}
    rows = {r["id"]: r for r in assemble(cats, {"a": full, "b": text_only}, {}, {})}
    a = rows["a"]
    assert a["cat"]["subsurface_structure_monitoring"] == pytest.approx(0.75)  # no-tools variant not counted
    assert a["cat"]["earthquake_catalog_building"] == pytest.approx(0.2)
    assert a["avg"] == pytest.approx((0.75 + 0.2) / 2)  # 3 dv/v tasks do not outweigh 3 catalog tasks
    assert rows["b"]["cat"]["earthquake_catalog_building"] is None and rows["b"]["avg"] is None


def test_skill_against_trivial_answer():
    assert skill("event_verification", 0.5, 0.5) == 0.0
    assert skill("event_verification", 0.75, 0.5) == pytest.approx(0.5)
    assert skill("phase_picking", 0.1, 0.275) == 0.0
    rows = [{"model": "m", "task": "event_verification", "sample_id": str(i), "epoch": 1, "score": s,
             "cluster": str(i), "label": lab, "input_tokens": 1, "output_tokens": 1, "error": None}
            for i, (s, lab) in enumerate([(1, "T"), (1, "T"), (1, "T"), (0, "F")])]  # always says T
    (r,) = summarize(rows, {"event_verification": 0.5})
    assert r["raw"] == pytest.approx(0.5) and r["skill"] == 0.0
