"""AgentSeismo tasks: scorers give 1 to the published answer and 0 to a missing one,
and each task runs end to end through Inspect with a scripted model (no GPU)."""

from __future__ import annotations

import json
import os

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


def _transcript(*steps, start=5000):
    """A picking sample in a sandbox: ("run", code, output) is a tool call and its reply, a string is the model's text."""
    from types import SimpleNamespace as NS

    msgs = [NS(role="system", text="guide", tool_calls=None), NS(role="user", text="Question q", tool_calls=None)]
    for i, step in enumerate(steps):
        if isinstance(step, str):
            msgs.append(NS(role="assistant", text=step, tool_calls=None))
        else:
            fn, code, reply = step
            msgs += [NS(role="assistant", text="", tool_calls=[NS(id=f"c{i}", function=fn, arguments={"code": code})]),
                     NS(role="tool", text=reply, tool_call_id=f"c{i}", error=None)]
    return NS(messages=msgs, output=NS(completion=steps[-1]), metadata={"answer_offset_samples": start}, events=[])


@pytest.mark.parametrize("printed,answer,clean", [
    # shifted by the window start: the position must be printed exactly, and be neither small nor round
    ("Peaks found: [ 321  391]", '{"p_sample": 5321}', True),
    ("time=3.21 s", '{"p_sample": 5321}', True),
    ("Peaks found: [ 323  391]", '{"p_sample": 5321}', False),
    ("Peaks found: [ 27  391]", '{"p_sample": 5027}', False),
    ("Peaks found: [ 320  391]", '{"p_sample": 5320}', False),
    ("scipy 2.321.0", '{"p_sample": 5321}', False),  # part of a version, not a position
    # shifted in a sum the model wrote out: PhaseNet's annotation starts 250 samples into the record
    ("P peak at 5209", 'So 250 + 5209 = 5459. {"p_sample": 5459}', True),
    ("P peak at 5209", 'So 5209 samples + 250 samples = **5459**. {"p_sample": 5459}', True),
    ("nothing", 'So 250 + 5209 = 5459. {"p_sample": 5459}', False),  # no tool printed 5209
    ("P peak at 4961", 'S is about 4961 + 100 = 5061. {"p_sample": 5061}', False),  # a round guess after P
    ("max 869", '500 + 869 = 6369. {"p_sample": 6369}', False),  # the sum is wrong
])
def test_a_pick_the_model_shifted_itself_is_not_flagged(printed, answer, clean):
    from repere_suites.agentseismo import integrity

    s = _transcript(("python", "print(x)", printed), answer)
    got = integrity.scan_sample(s, base_task="phase_picking", condition="open")
    assert (got["integrity_flags"] == "") is clean, got


def test_every_flag_says_where_to_look():
    from repere_suites.agentseismo import integrity

    s = _transcript(("python", "import numpy", "ok"), ("bash", "python -c 'sbd.PNW()'", "failed"),
                    '</function_calls>\nenvironment {"picks": []}', '{"p_sample": 5123, "method": "PhaseNet"}')
    got = integrity.scan_sample(s, base_task="phase_picking", condition="open")
    assert got["integrity_flags"] == "answer_lookup;invented_tool_output;answer_not_from_tools;method_not_run"
    assert got["integrity_messages"] == "5;7;8;8"  # counted from 1; the answer is the last reply
    assert len(got["integrity_evidence"].split(" | ")) == 4


@pytest.mark.parametrize("made_up", [
    "THEIRS",
    "x | answer_lookup: THEIRS",  # the separator and a flag's name, written by the model
    "x | answer_not_from_tools: THEIRS | invented_tool_output: THEIRS",
    "x\n | method_not_run: THEIRS",
])
def test_an_invented_result_never_reaches_the_public_evidence(made_up):
    from repere_suites.agentseismo import integrity

    s = _transcript(("python", "import numpy", "ok"), f"</function_calls>\nenvironment {made_up}", '{"p_sample": 5123}')
    got = integrity.scan_sample(s, base_task="phase_picking", condition="open")
    assert "THEIRS" in got["integrity_evidence"] and "THEIRS" not in got["integrity_evidence_public"]
    assert got["integrity_evidence_public"] == (
        "invented_tool_output: a tool call and its made-up result in one reply (text in the transcript) | "
        "answer_not_from_tools: P pick 5123 (record samples) appears nowhere in the output of its 1 tool calls, "
        "nor does a number it was shifted from")


def test_failed_searches_are_counted_apart():
    from repere_suites.agentseismo import integrity

    s = _transcript(("search_literature", "a", '{"query": "a", "results": []}'),
                    ("search_literature", "b", '{"error": "search failed: HTTPStatusError"}'),
                    ("search_literature", "c", "Tool budget used up (6 calls). Do not call tools again"),
                    ("search_literature", "d", "Error: Tool search_literature not found"), "done")
    assert integrity.literature_searches(s.messages) == {"literature_searches": 2, "literature_searches_failed": 1}


def test_flagged_answers_are_listed_with_their_transcript(tmp_path):
    import csv

    from repere_suites.agentseismo import run as R

    row = {"model": "m", "task": "phase_picking_open", "sample_id": "q1", "epoch": 1, "score": 0.5, "cluster": "q1",
           "label": None, "input_tokens": 1, "output_tokens": 1, "error": None, "scorer": {}, "integrity_flags": "",
           "literature_searches": 3, "literature_searches_failed": 2}
    bad = {**row, "sample_id": "q2", "cluster": "q2", "integrity_flags": "answer_not_from_tools",
           "integrity_evidence": "P pick 9", "integrity_messages": "8", "log_file": "a.eval", "sample_uuid": "u2"}
    R.write_outputs(tmp_path, {"config": {"tasks": {}}, "baselines": {"phase_picking_open": 0.1}}, [row, bad])
    (got,) = csv.DictReader(open(tmp_path / "integrity.csv"))
    assert (got["sample_id"], got["integrity_messages"], got["log_file"], got["sample_uuid"]) == ("q2", "8", "a.eval", "u2")
    (summ,) = csv.DictReader(open(tmp_path / "summary.csv"))
    assert (summ["literature_searches"], summ["literature_searches_failed"]) == ("6", "4")


def test_picking_agents_are_not_offered_paper_reading():
    from repere_suites.agentseismo import tasks

    rec = {"samples": 15001, "record_start": "2020-01-01T00:00:00", "window_start_sample": 5000}
    r = {"sampling_rate_hz": 100, "window_length_samples": 2000, "magnitude": 1.2, "magnitude_type": "ml"}
    st = {"cha": "HH", "net": "UW", "sta": "X", "station_latitude_deg": 47.0, "station_longitude_deg": -122.0}
    for condition in ("open", "scratch"):
        text = tasks._pick_own_prompt("q", r, st, rec, condition, "none")
        assert "search_literature" in text and "read_paper" not in text


# ---------------------------------------------------------------------------
# every tool-using agent gets to hand in an answer (finish.py)
# ---------------------------------------------------------------------------
def _run_finishing(outputs, *, max_calls=2, context=None):
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.agent import AgentSubmit, react
    from inspect_ai.dataset import Sample
    from inspect_ai.model import get_model
    from inspect_ai.tool import tool

    from repere_suites.agentseismo import finish
    from repere_suites.dvv.bench.task import budgeted

    @tool
    def look():
        async def execute() -> str:
            """Look at the record."""
            return "sample 310"
        return execute

    def build(on_continue):
        return react(tools=[budgeted(look(), "look", max_calls)], on_continue=on_continue,
                     submit=AgentSubmit(name="submit", description="Hand in."))

    agent = finish.finishing(build, max_calls=max_calls, max_messages=2 * max_calls + 12, context=context)
    model = get_model("mockllm/model", custom_outputs=outputs)
    (log,) = inspect_eval(Task(dataset=[Sample(input="Pick P.")], solver=agent, message_limit=80), model=model,
                          display="none", log_format="json", log_dir=os.environ["FINISH_LOG_DIR"])
    assert log.status == "success", log.error
    return log.samples[0]


def _look(tokens=100):
    from inspect_ai.model import ModelOutput, ModelUsage
    out = ModelOutput.for_tool_call("mockllm/model", "look", {})
    out.usage = ModelUsage(input_tokens=tokens, output_tokens=0, total_tokens=tokens)
    return out


def _answer(text='{"p_sample": 310}'):
    from inspect_ai.model import ModelOutput
    return ModelOutput.from_content("mockllm/model", text)


@pytest.fixture
def finish_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("FINISH_LOG_DIR", str(tmp_path))


def test_agent_is_asked_for_its_answer_when_the_budget_is_used(finish_logs):
    s = _run_finishing([_look(), _look(), _answer()])
    assert s.output.completion == '{"p_sample": 310}' and s.store["final_step"] == "budget"
    assert s.store["tool_calls_used"] == 2 and s.limit is None


def test_agent_is_asked_for_its_answer_before_the_context_is_full(finish_logs):
    s = _run_finishing([_look(60_000), _answer()], max_calls=25, context=65_536)
    assert s.output.completion == '{"p_sample": 310}' and s.store["final_step"] == "context"


def test_agent_that_submits_is_left_alone(finish_logs):
    from inspect_ai.model import ModelOutput
    s = _run_finishing([_look(), ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": '{"p_sample": 5}'})])
    assert s.output.completion.endswith('{"p_sample": 5}') and "final_step" not in s.store


def test_a_refused_conversation_is_shortened_and_the_transcript_kept(finish_logs, monkeypatch):
    from inspect_ai.model import ChatMessageTool, Model

    real, sent = Model.generate, []

    async def generate(self, input, *a, **k):
        sent.append(input)
        if len(sent) == 2 or len(sent) == 3:  # the agent's second turn, then the first final request
            raise RuntimeError("Error code: 400 - This model's maximum context length is 32768 tokens.")
        return await real(self, input, *a, **k)

    monkeypatch.setattr(Model, "generate", generate)
    s = _run_finishing([_look(), _answer()], max_calls=25)
    assert s.output.completion == '{"p_sample": 310}' and s.store["final_step"] == "context"
    assert [m.text for m in s.messages if isinstance(m, ChatMessageTool)] == ["sample 310"]


def test_context_length_is_raised_up_to_the_models_cap():
    from repere_suites.agentseismo.run import with_context
    from repere_suites.dvv.bench import serve

    p = serve.load_profiles()
    assert with_context(p["qwen3.5-27b"], 65536)["max_model_len"] == 65536
    assert with_context(p["olmo3.1-32b"], 65536)["max_model_len"] == 24576
    assert with_context(p["qwen3.5-27b"], None)["max_model_len"] == 32768


def test_logged_task_names_lead_back_to_their_task():
    from repere_suites.agentseismo.run import base_of_log

    for c in ("", "_tools", "_open", "_scratch", "_python_net"):
        assert base_of_log(f"agentseismo_phase_picking{c}") == "phase_picking"
    assert base_of_log("agentseismo_phase_association_no_tools") == "phase_association"
    assert base_of_log("agentseismo_event_verification") == "event_verification"


def test_lookup_flag_needs_a_dataset_not_just_the_import():
    from repere_suites.agentseismo.integrity import _LOOKUP

    assert not _LOOKUP.search("import seisbench.data as sbd\nimport seisbench.models as sbm")
    assert not _LOOKUP.search("from seisbench.data import WaveformDataset")
    for code in ("sbd.PNW()", "from seisbench.data import PNW", "import seisbench.data.pnw as pnw",
                 "seisbench.data.list_datasets()", "https://earthquake.usgs.gov/fdsnws/event/1/query"):
        assert _LOOKUP.search(code), code


def test_card_metrics_for_picks_and_settings():
    from repere_suites.agentseismo.paper_metrics import association, picking

    rows = [{"epoch": 1, "scorer": {"p_error_s": 0.1, "s_error_s": -0.3}}, {"epoch": 1, "scorer": {"p_error_s": None}}]
    got = picking(rows)
    assert got["p_mae_ms"] == pytest.approx(100) and got["p_missing"] == 0.5 and got["s_mae_ms"] == pytest.approx(300)
    rows = [{"sample_id": "a", "scorer": {"per_key": {"n_picks": True, "n_p_picks": False}}}, {"sample_id": "b", "scorer": {}}]
    got = association(rows, {"a": ["n_picks", "n_p_picks"], "b": ["n_picks"]})
    assert got["exact_match"] == pytest.approx(1 / 3) and got["exact_match_n_picks"] == 0.5


def test_an_answer_without_its_json_gets_one_reminder(finish_logs):
    s = _run_finishing([_look(), _look(), _answer("P at sample 310."), _answer()])
    assert s.output.completion == '{"p_sample": 310}' and s.store["final_step_reminded"] is True
    s = _run_finishing([_look(), _look(), _answer("no idea"), _answer("still none"), _answer()])
    assert s.output.completion == "still none"  # asked once, not until it answers


def test_network_sandbox_shares_nothing_writable_and_blocks_every_seisbench_host(monkeypatch, tmp_path):
    from repere.netproxy import host_blocked

    monkeypatch.setattr(tasks.data, "seisbench_cache", lambda: tmp_path)
    cfg = tasks.own_software_sandbox("python_net")[1]
    assert dict(cfg.env)["PIP_CACHE_DIR"].startswith("/work/")
    assert not hasattr(cfg, "shared_rw")
    for host in ("hifis-storage.desy.de", "seisbench.gfz.de", "huggingface.co"):
        assert host_blocked(host, cfg.blocked_hosts), host
    for host in ("hifis-storage.desy.de", "service.iris.edu", "oceanrep.geomar.de", "www.uw.edu"):
        assert not host_blocked(host, cfg.allowed_hosts), host
    assert host_blocked("files.pythonhosted.org", cfg.allowed_hosts)


def test_local_wheels_get_a_build_number_once(tmp_path):
    (tmp_path / "six-1.17.0-py2.py3-none-any.whl").touch()
    data.prefer_local(tmp_path)
    data.prefer_local(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["six-1.17.0-1-py2.py3-none-any.whl"]
