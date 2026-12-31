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


def test_scores_with_failed_searches_are_marked_and_flagged_answers_listed():
    from repere_suites.dashboard.build import render

    cats = load_registry()
    m = {"flags": 1, "flag_kinds": {"citation_not_found": 1}}
    bad = {**_ok(0.4), "n": 10, "epochs": 3, "m": {**m, "searches": 40.0, "searches_failed": 39.0}, "flagged_answers": [
        {"question": "pa_1", "repeat": "2", "score": 0.25, "flags": "citation_not_found", "evidence": "DOI <x>",
         "messages": "9", "log": "run_a.eval"}]}
    fine = {**_ok(0.3), "n": 10, "epochs": 3, "m": {"flags": 0, "flag_kinds": {}, "searches": 40.0, "searches_failed": 2.0}}
    page = render(cats, assemble(cats, {"a": {"phase_association_tools": bad}, "b": {"phase_association_tools": fine}}, {}, {}),
                  {"rows": [], "built": "now"}, None)
    assert "39 of 40 literature searches failed" in page and "39 of 40</td>" in page
    assert ">40.0<sup>†</sup></td>" in page and ">30.0</td>" in page  # 2 of 40 is not worth a mark
    assert page.count('class="small dagger"') == 1  # the note stands under the one table with a marked score
    assert "run_a.eval, message 9" in page and "DOI &lt;x&gt;" in page
    clean = render(cats, assemble(cats, {"b": {"phase_association_tools": fine}}, {}, {}), {"rows": [], "built": "now"}, None)
    assert "†" not in clean and "Every flagged answer" not in clean


def test_only_the_public_evidence_reaches_the_page(tmp_path):
    import csv

    from repere_suites.agentseismo.run import FLAGGED_COLS
    from repere_suites.dashboard.build import agentseismo_cells

    (tmp_path / "run.json").write_text(json.dumps({"run_id": "r", "limit": None}))
    (tmp_path / "summary.csv").write_text("model,task,skill,skill_lo,skill_hi,raw,baseline,n_questions,epochs\n"
                                          "m,phase_picking_tools,0.5,0.4,0.6,0.5,0.1,2,1\n")
    row = {"model": "m", "task": "phase_picking_tools", "epoch": 1, "score": 0, "integrity_flags": "invented_tool_output",
           "integrity_evidence": "invented_tool_output: THEIRS | answer_lookup: THEIRS", "integrity_messages": "3"}
    tasks = [{"id": "phase_picking_tools", "source": {"task": "phase_picking_tools"}}]

    def shown(cols, **extra):
        with open(tmp_path / "integrity.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerow({**row, "sample_id": "q1", **extra})
        cells, _ = agentseismo_cells(tmp_path, tasks)
        (answer,) = cells["m"]["phase_picking_tools"]["flagged_answers"]
        assert "THEIRS" not in json.dumps(answer)
        return answer["evidence"]

    assert shown(FLAGGED_COLS, integrity_evidence_public="invented_tool_output: made up") == "invented_tool_output: made up"
    old = [c for c in FLAGGED_COLS if c != "integrity_evidence_public"]
    assert "rescore" in shown(old)  # a run from before this field: nothing is shown, never the full excerpt
