"""The dashboard weighs categories equally and leaves out what a model could not attempt;
the AgentSeismo summary turns raw scores into skills against the trivial answer."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("inspect_ai", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no Inspect")
pytest.importorskip("numpy", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no numpy")

from repere_suites.agentseismo.run import raw_metric, skill, summarize  # noqa: E402
from repere_suites.dashboard.build import (  # noqa: E402
    _refuse_partial,
    assemble,
    display_name,
    load_registry,
)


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
    assert skill("phase_picking", 0.1, 0.275) < 0  # worse than the trivial answer stays visible
    rows = [{"model": "m", "task": "event_verification", "sample_id": str(i), "epoch": 1, "score": s,
             "cluster": str(i), "label": lab, "input_tokens": 1, "output_tokens": 1, "error": None}
            for i, (s, lab) in enumerate([(1, "T"), (1, "T"), (1, "T"), (0, "F")])]  # always says T
    (r,) = summarize(rows, {"event_verification": 0.5})
    assert r["raw"] == pytest.approx(0.5) and r["skill"] == 0.0


def test_verification_hit_rates_and_no_all_correct():
    rows = [{"model": "m", "task": "event_verification", "sample_id": str(i), "epoch": 1, "score": s,
             "cluster": str(i), "label": lab, "input_tokens": 1, "output_tokens": 1, "error": None}
            for i, (s, lab) in enumerate([(1, "True Seismic"), (0, "True Seismic"), (1, "False Positive")])]
    (r,) = summarize(rows, {"event_verification": 0.5})
    assert r["success"] is None and r["hit_real"] == 0.5 and r["hit_false"] == 1.0


def test_association_is_pooled_over_settings():
    qs = [{"value": 1.0, "weight": 1}, {"value": 0.0, "weight": 3}]  # 1 of 4 settings matched
    assert raw_metric("phase_association", qs) == pytest.approx(0.25)


def test_partial_runs_are_refused(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"limit": 2}))
    with pytest.raises(ValueError):
        _refuse_partial(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"limit": None}))
    assert _refuse_partial(tmp_path)["limit"] is None


def test_page_says_it_is_in_development_and_reports_flags():
    from repere_suites.dashboard.build import render

    cats = load_registry()
    flagged = {**_ok(0.9), "n": 10, "epochs": 3, "m": {"flags": 4, "flag_kinds": {"answer_not_from_tools": 4}}}
    clean = {**_ok(0.5), "n": 10, "epochs": 3, "m": {"flags": 0, "flag_kinds": {}}}
    old = {**_ok(0.5), "n": 10, "epochs": 3, "m": {"flags": None}}
    rows = assemble(cats, {"a": {"phase_picking_tools": flagged}, "b": {"phase_picking": clean},
                           "c": {"phase_picking": old}}, {}, {})
    page = render(cats, rows, {"rows": [], "built": "now"}, None)
    assert "Under active development" in page
    assert ">4 of 30</td>" in page and "answer not from tools 4" in page and ">0 of 30</td>" in page
    assert "not checked" in page  # a run from before the flags is not shown as clean


def test_flag_kinds_count_answers_with_several_flags():
    from repere_suites.dashboard.build import _kinds

    assert _kinds(["a;b", "a", ""]) == {"a": 2, "b": 1}
