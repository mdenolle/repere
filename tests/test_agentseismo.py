"""AgentSeismo tasks: scorers give 1 to the published answer and 0 to a missing one,
and each task runs end to end through Inspect with a scripted model (no GPU)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("inspect_ai", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no Inspect")

from repere_suites.agentseismo import data, tasks  # noqa: E402


def _available(fn):
    try:
        fn()
        return True
    except Exception:  # noqa: BLE001 - no network and no cached copy
        return False


needs_pa = pytest.mark.skipif(not _available(data.phase_association), reason="phase-association data not cached")
needs_pp = pytest.mark.skipif(not _available(data.phase_picking), reason="phase-picking data not cached")
needs_ev = pytest.mark.skipif(not _available(data.event_verification), reason="event-verification data not cached")


def test_last_json_takes_the_final_object():
    assert tasks.last_json('first {"a": 1} then ```json\n{"b": {"c": 2}}\n```') == {"b": {"c": 2}}
    assert tasks.last_json("no object here") is None
    deep = {"a": {"b": {"c": {"d": 1}}}}
    assert tasks.last_json(f"answer: {json.dumps(deep)}") == deep  # nesting deeper than two levels


def test_integers_are_not_truncated():
    assert [tasks.as_int(v) for v in (4, 4.0, "4", 4.5, "four", True, None)] == [4, 4, 4, None, None, None, None]
    t = {"n_picks": 4, "n_p_picks": None, "n_s_picks": None, "n_p_and_s_picks": None, "velocity_model": None}
    assert tasks.score_phase_association({"n_picks": 4.9}, t)["score"] == 0.0
    assert tasks.score_phase_association({"n_picks": "4"}, t)["score"] == 1.0


def test_velocity_model_rules():
    t1 = {"type": "VelocityModel1D", "reference": "Hooft et al. (2019)", "tolerance": None}
    assert tasks.velocity_model_matches({"type": "VelocityModel1D", "reference": "Hooft, Nomikou et al. 2019"}, t1)
    assert not tasks.velocity_model_matches({"type": "VelocityModel1D", "reference": "Hooft et al. (2017)"}, t1)
    assert not tasks.velocity_model_matches({"type": "VelocityModel0D", "p_velocity": 6, "s_velocity": 3.5}, t1)
    t0 = {"type": "VelocityModel0D", "p_velocity": 6.0, "s_velocity": 3.42}
    assert tasks.velocity_model_matches({"type": "VelocityModel0D", "p_velocity": 6, "s_velocity": 3.42}, t0)
    assert not tasks.velocity_model_matches({"type": "VelocityModel0D", "p_velocity": 6, "s_velocity": 3.5}, t0)
    # the first author must open the reference: a list of candidates does not match
    assert not tasks.velocity_model_matches({"type": "VelocityModel1D", "reference": "Smith or Hooft (2019)"}, t1)
    assert not tasks.velocity_model_matches({"type": "VelocityModel1D", "reference": "Hooft et al. 2017, 2019"}, t1)
    assert tasks.velocity_model_matches(
        {"type": "VelocityModel1D", "reference": "Muenchmeyer et al. 2025"},
        {"type": "VelocityModel1D", "reference": "Münchmeyer, Molina-Ormazabal, et al. (2025)"})
    assert tasks.velocity_model_matches(
        {"type": "VelocityModel1D", "reference": "Münchmeyer et al. 2025"},
        {"type": "VelocityModel1D", "reference": "Münchmeyer, Molina-Ormazabal, et al. (2025)"})


@needs_pa
def test_phase_association_oracle_and_empty():
    for r in data.phase_association():
        assert tasks.score_phase_association(r["target"], r["target"])["score"] == 1.0, r["id"]
        assert tasks.score_phase_association(None, r["target"])["score"] == 0.0


@needs_pp
def test_picks_oracle_and_off_by_one_second():
    _, rows = data.phase_picking()
    r = rows[0]
    good = {"p_sample": r["p_arrival_sample"], "s_sample": r["s_arrival_sample"]}
    assert tasks.score_picks(good, r)["score"] == 1.0
    fs = r["sampling_rate_hz"]
    bad = {"p_sample": r["p_arrival_sample"] + fs, "s_sample": r["s_arrival_sample"]}
    res = tasks.score_picks(bad, r)
    assert res["score"] == 0.5 and res["p_error_s"] == pytest.approx(1.0)
    assert tasks.score_picks(None, r)["score"] == 0.0


def _eval(task, outputs):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", o) for o in outputs])
    log = inspect_eval(task, model=model, display="none", log_dir=None, limit=len(outputs))[0]
    assert log.status == "success", log.error
    return log


@needs_pa
def test_phase_association_end_to_end():
    rows = data.phase_association()
    log = _eval(tasks.phase_association(), [f"My choice:\n{json.dumps(r['target'])}" for r in rows])
    assert [s.scores["phase_association_scorer"].value for s in log.samples] == [1.0] * len(rows)
    log = _eval(tasks.phase_association(), ["I would use the defaults."] * 3)
    assert all(s.scores["phase_association_scorer"].value == 0.0 for s in log.samples)


@needs_pp
def test_phase_picking_end_to_end_sends_the_image():
    task = tasks.phase_picking(window_length_samples=1000)
    first = task.dataset[0]
    assert any(c.type == "image" for c in first.input[0].content)
    _, rows = data.phase_picking()
    r = next(x for x in rows if x["file_name"] == first.metadata["file_name"])
    log = _eval(task, [json.dumps({"p_sample": r["p_arrival_sample"], "s_sample": r["s_arrival_sample"]})])
    assert log.samples[0].scores["phase_picking_scorer"].value == 1.0


@needs_ev
def test_event_verification_end_to_end_sends_four_images():
    task = tasks.event_verification()
    assert sum(c.type == "image" for c in task.dataset[0].input[0].content) == 4
    _, rows = data.event_verification()
    r = rows[0]
    oracle = {"verdict": r["expert_label"], "event_type": r["expert_event_type"] or None}
    wrong = {"verdict": "False Positive" if r["expert_label"] == "True Seismic" else "True Seismic"}
    assert _eval(task, [json.dumps(oracle)]).samples[0].scores["event_verification_scorer"].value == 1.0
    assert _eval(task, [json.dumps(wrong)]).samples[0].scores["event_verification_scorer"].value == 0.0


@needs_pa
def test_association_baseline_is_the_best_constant_answer():
    from repere_suites.agentseismo.run import constant_association_baseline

    b = constant_association_baseline()
    rows = data.phase_association()
    res = [tasks.score_phase_association(b["answer"], r["target"]) for r in rows]
    assert b["score"] == pytest.approx(sum(x["hits"] for x in res) / sum(x["n_keys"] for x in res), abs=1e-4)
    assert b["score"] > 0.25  # the most common settings already match about a third


@needs_pp
def test_pick_baseline_is_at_least_the_median_pick():
    import statistics

    from repere_suites.agentseismo.run import _pick_rows, fixed_pick_baseline

    rows = _pick_rows(2000)
    med = {"p_sample": statistics.median(r["p_arrival_sample"] for r in rows),
           "s_sample": statistics.median(r["s_arrival_sample"] for r in rows)}
    med_score = statistics.fmean(tasks.score_picks(med, r)["score"] for r in rows)
    assert fixed_pick_baseline(2000)["score"] >= med_score - 1e-9


@needs_ev
def test_failed_answer_keeps_its_class():
    from types import SimpleNamespace

    from repere_suites.agentseismo.run import rows_from_log

    _, rows = data.event_verification()
    smp = SimpleNamespace(id=rows[0]["event_uid"], epoch=1, scores=None, metadata={}, model_usage={},
                          total_time=1.0, error=SimpleNamespace(message="server error"))
    (r,) = rows_from_log(SimpleNamespace(samples=[smp]), model="m", task="event_verification")
    assert r["label"] == rows[0]["expert_label"] and r["score"] == 0.0


# ---------------------------------------------------------------------------
# AgentSeismo's answer formats, config variants and the paper's units
# ---------------------------------------------------------------------------
def test_picks_read_from_json_or_agentseismo_lines():
    assert tasks.parse_picks('x {"p_sample": 290, "s_sample": 534}') == {"p_sample": 290, "s_sample": 534}
    assert tasks.parse_picks("- Reasoning: ...\n- **P_ARRIVAL:** 310\n- S_ARRIVAL: 640") == {"p_sample": 310.0,
                                                                                       "s_sample": 640.0}
    assert tasks.parse_picks("P_ARRIVAL: 300\n(revised) P_ARRIVAL: 305") == {"p_sample": 305.0}
    assert tasks.parse_picks("no picks") is None


def test_verdict_read_from_json_or_verdict_lines(monkeypatch):
    def no_checkout(_text):
        raise FileNotFoundError

    monkeypatch.setattr(tasks.upstream, "verifier_label", no_checkout)  # without the private checkout
    assert tasks.parse_verdict('{"verdict": "False Positive", "event_type": null}')["verdict"] == "False Positive"
    assert tasks.parse_verdict("REASONING: ...\nVERDICT: TRUE SEISMIC EVENT\nSEISMIC_EVENT_TYPE: EARTHQUAKE") == {
        "verdict": "True Seismic", "event_type": None}
    assert tasks.parse_verdict("**VERDICT:** FALSE POSITIVE")["verdict"] == "False Positive"
    # the verdict on the line after a heading is not in the requested format: unreadable, as for AgentSeismo
    assert tasks.parse_verdict("**Step 1: VERDICT**\n**FALSE POSITIVE**") is None


def test_config_variants_keep_their_base_task():
    from repere_suites.agentseismo import run

    cfg = {"phase_picking": {"prompt": "agentseismo"},
           "phase_picking_tools": {"task": "phase_picking", "condition": "tools"},
           "phase_association_tools": {"task": "phase_association", "condition": "tools"},
           "event_verification": {"prompt": "criteria"}}
    assert run.base_task("phase_picking_tools", cfg) == "phase_picking"
    assert run.task_args("phase_picking_tools", cfg) == {"condition": "tools"}
    # picking with tools reads the raw record, so a text-only model can answer it
    assert run.needs_images("phase_picking", cfg) and not run.needs_images("phase_picking_tools", cfg)
    assert run.needs_images("event_verification", cfg) and not run.needs_images("phase_association_tools", cfg)


def test_natural_units():
    from repere_suites.agentseismo import run

    picks = [{"scorer": {"p_error_s": 0.03, "s_error_s": -0.10}}, {"scorer": {"p_error_s": -0.05, "s_error_s": None}}]
    nu = run.natural_units("phase_picking", picks)
    assert nu["p_mae_ms"] == 40.0 and nu["s_mae_ms"] == 100.0 and nu["p_median_ms"] == 40.0
    ev = [{"label": "True Seismic", "scorer": {"verdict_correct": True}},      # kept, real
          {"label": "True Seismic", "scorer": {"verdict_correct": False}},     # rejected, real
          {"label": "False Positive", "scorer": {"verdict_correct": False}},   # kept, false
          {"label": "True Seismic", "scorer": {"verdict_correct": False, "reason": "unparseable"}}]  # rejected
    nu = run.natural_units("event_verification", ev)
    assert nu["precision_real"] == 0.5 and nu["recall_real"] == round(1 / 3, 4)


def test_picks_given_in_record_samples_move_to_the_window():
    from repere_suites.agentseismo.tasks import picks_in_window
    got = picks_in_window('{"p_sample": 5120, "s_sample": 5300, "method": "STA/LTA"}', {"answer_offset_samples": 5000})
    assert got["p_sample"] == 120 and got["s_sample"] == 300 and got["method"] == "STA/LTA"
    assert picks_in_window('{"p_sample": 120}', {})["p_sample"] == 120


def test_integrity_flags_answers_no_tool_produced():
    from types import SimpleNamespace as NS

    from repere_suites.agentseismo import integrity

    def msg(role, text="", calls=None, tid=None):
        return NS(role=role, text=text, tool_calls=calls, tool_call_id=tid, error=None)

    call = NS(id="c1", function="run_phase_picker", arguments={"question_id": "q", "weights": "stead"})
    picker_out = '{"weights": "stead", "picks": [{"phase": "P", "sample": 310, "probability": 0.9}, ' \
                 '{"phase": "S", "sample": 640, "probability": 0.8}]}'
    base = [msg("user", "Question q"), msg("assistant", "", [call]), msg("tool", picker_out, tid="c1")]

    def scan(answer, messages=base, condition="tools"):
        s = NS(messages=messages, output=NS(completion=answer), metadata={}, events=[])
        return integrity.scan_sample(s, base_task="phase_picking", condition=condition)["integrity_flags"]

    assert scan('{"p_sample": 311, "s_sample": 640, "weights": "stead"}') == ""
    assert scan('{"p_sample": 450, "s_sample": 640, "weights": "stead"}') == "answer_not_from_tools"
    assert scan('{"p_sample": 310, "s_sample": 640, "weights": "instance"}') == "method_not_run"
    assert scan('{"p_sample": 0, "s_sample": -1, "weights": "stead"}') == ""  # "no pick" is honest
    invented = base + [msg("assistant", '<function_calls>run_phase_picker(question_id="q")</function_calls>\n'
                                        'environment\n{"picks": []}')]
    assert "invented_tool_output" in scan('{"p_sample": 310, "s_sample": 640}', invented)
    lookup = [msg("user", "q"), msg("assistant", "", [NS(id="b", function="bash",
                                                       arguments={"command": "python -c 'sbd.PNW()'"})]),
              msg("tool", "5300", tid="b")]
    assert scan('{"p_sample": 5300}', lookup, "python_net") == "answer_lookup"
