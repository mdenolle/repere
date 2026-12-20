"""Unit tests for the RCA benchmark scoring (src/repere_suites/rca/bench/scoring.py).

Pure-Python, offline, deterministic: no GPU, no network, no obspy/inspect_ai needed.
All cases are SYNTHETIC; no held-out or Atlas rows appear here.
"""

from __future__ import annotations

import json
import time

import pytest

from repere_suites.rca.bench.scoring import (
    compare_field,
    failure_reason,
    parse_answer,
    retrieval_metrics,
    score_response,
)

# ---------------------------------------------------------------------------
# parse_answer
# ---------------------------------------------------------------------------


def test_parse_answer_empty_and_none():
    assert parse_answer("") is None
    assert parse_answer(None) is None  # type: ignore[arg-type]


def test_parse_answer_no_json():
    assert parse_answer("I think the station drifted by about 3 seconds.") is None


def test_parse_answer_json_without_answer_or_abstain_key():
    assert parse_answer('{"note": "nothing here"}') is None


def test_parse_answer_fenced_json():
    text = 'Here is my answer:\n```json\n{"answer": {"drift_s": 1.5}, "citations": ["doc:a"]}\n```\n'
    assert parse_answer(text) == {"answer": {"drift_s": 1.5}, "citations": ["doc:a"]}


def test_parse_answer_fence_without_language():
    text = '```\n{"abstain": true, "reason": "no data"}\n```'
    assert parse_answer(text) == {"abstain": True, "reason": "no data"}


def test_parse_answer_trailing_prose():
    text = 'Reasoning... {"answer": {"n": 3}} Hope this helps; let me know.'
    assert parse_answer(text) == {"answer": {"n": 3}}


def test_parse_answer_nested_objects():
    obj = {"answer": {"a": {"b": {"c": 1}}, "d": [1, {"e": 2}]}, "confidence": 0.7}
    assert parse_answer("prefix " + json.dumps(obj) + " suffix") == obj


def test_parse_answer_multiple_objects_last_with_answer_wins():
    text = (
        'Draft: {"answer": {"x": 1}}\n'
        'Revised: {"answer": {"x": 2}}\n'
        'Metadata: {"tokens": 12}'
    )
    assert parse_answer(text) == {"answer": {"x": 2}}


def test_parse_answer_multiple_objects_abstain_last():
    text = '{"answer": {"x": 1}} on reflection: {"abstain": true}'
    assert parse_answer(text) == {"abstain": True}


def test_parse_answer_invalid_json_then_valid_earlier():
    text = '{"answer": {"x": 1}} and then broken {"answer": {"x": }'
    assert parse_answer(text) == {"answer": {"x": 1}}


def test_parse_answer_balanced_braces_inside_strings():
    # Balanced braces inside a string do not break the depth count.
    obj = {"answer": {"note": "set {a} and {b}"}}
    assert parse_answer(json.dumps(obj)) == obj


def test_parse_answer_unbalanced_close_brace_inside_string():
    obj = {"answer": {"comment": "the gap ends at sample } 42"}}
    assert parse_answer(json.dumps(obj)) == obj


def test_parse_answer_unbalanced_open_brace_inside_string():
    obj = {"answer": {"station": "SYNTH-OBS-120 {"}}
    assert parse_answer("Final: " + json.dumps(obj)) == obj


# ---------------------------------------------------------------------------
# compare_field
# ---------------------------------------------------------------------------


def test_compare_number_abs_tolerance():
    assert compare_field("number", 10.0, 10.4, {"abs": 0.5})["ok"] is True
    r = compare_field("number", 10.0, 10.6, {"abs": 0.5})
    assert r["ok"] is False
    assert r["abs_error"] == pytest.approx(0.6)
    assert r["tolerance"] == pytest.approx(0.5)
    assert r["rel_error"] == pytest.approx(0.06)


def test_compare_number_rel_tolerance():
    assert compare_field("number", 200.0, 209.0, {"rel": 0.05})["ok"] is True
    assert compare_field("number", 200.0, 211.0, {"rel": 0.05})["ok"] is False


def test_compare_number_takes_larger_of_abs_and_rel():
    tol = {"abs": 1.0, "rel": 0.01}  # rel*100 = 1.0; abs dominates for small refs
    assert compare_field("number", 2.0, 2.9, tol)["ok"] is True
    assert compare_field("number", 1000.0, 1009.0, tol)["ok"] is True
    assert compare_field("number", 1000.0, 1011.0, tol)["ok"] is False


def test_compare_number_exact_boundary_and_zero_tolerance():
    assert compare_field("number", 1.0, 1.5, {"abs": 0.5})["ok"] is True
    assert compare_field("number", 3.0, 3.0, {})["ok"] is True
    assert compare_field("number", 3.0, 3.0001, {})["ok"] is False


def test_compare_number_zero_reference_rel_error_none():
    r = compare_field("number", 0.0, 0.0, {})
    assert r["ok"] is True
    assert r["rel_error"] is None


def test_compare_number_from_string_with_units():
    assert compare_field("number", 2.5, "about 2.5 s", {"abs": 0.01})["ok"] is True
    assert compare_field("number", -0.3, "-0.3", {})["ok"] is True
    assert compare_field("number", 1.2e-3, "1.2e-3", {"abs": 1e-9})["ok"] is True


def test_compare_number_not_a_number():
    r = compare_field("number", 1.0, "unknown", {"abs": 10})
    assert r["ok"] is False
    assert r["why"] == "not a number"


def test_compare_number_bool_is_not_a_number():
    r = compare_field("number", 1.0, True, {"abs": 0})
    assert r["ok"] is False
    assert r["why"] == "not a number"


def test_compare_integer():
    assert compare_field("integer", 400, 400, {})["ok"] is True
    assert compare_field("integer", 400, "400 samples", {})["ok"] is True
    assert compare_field("integer", 400, 401, {})["ok"] is False
    assert compare_field("integer", 400, 401, {"abs": 1})["ok"] is True


def test_compare_datetime_z_and_offset_equivalent():
    r = compare_field("datetime", "2021-03-04T05:06:07Z", "2021-03-04T06:06:07+01:00", {})
    assert r["ok"] is True
    assert r["abs_error"] == 0.0


def test_compare_datetime_fractional_seconds_and_tolerance():
    ref = "2021-03-04T05:06:07.250Z"
    assert compare_field("datetime", ref, "2021-03-04T05:06:07.750Z", {"abs_seconds": 0.5})["ok"] is True
    r = compare_field("datetime", ref, "2021-03-04T05:06:08.000Z", {"abs_seconds": 0.5})
    assert r["ok"] is False
    assert r["abs_error"] == pytest.approx(0.75)
    assert r["tolerance"] == 0.5


def test_compare_datetime_zero_tolerance_default():
    assert compare_field("datetime", "2021-03-04T05:06:07Z", "2021-03-04T05:06:07Z", {})["ok"] is True
    assert compare_field("datetime", "2021-03-04T05:06:07Z", "2021-03-04T05:06:08Z", {})["ok"] is False


def test_compare_datetime_unparseable():
    r = compare_field("datetime", "2021-03-04T05:06:07Z", "early March", {"abs_seconds": 1e9})
    assert r["ok"] is False
    assert r["why"] == "not an ISO-8601 time"


def test_compare_datetime_naive_is_utc_regardless_of_host_tz(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset not available")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        r = compare_field("datetime", "2021-03-04T05:06:07Z", "2021-03-04T05:06:07", {})
    finally:
        monkeypatch.undo()
        time.tzset()
    assert r["ok"] is True


def test_compare_string_token_boundaries():
    ref = "SYNTH-OBS-120"
    assert compare_field("string", ref, "SYNTH-OBS-120", {})["ok"] is True
    assert compare_field("string", ref, "synth-obs-120", {})["ok"] is True
    assert compare_field("string", ref, "SYNTH-OBS-1200", {})["ok"] is False
    assert compare_field("string", ref, "XSYNTH-OBS-120", {})["ok"] is False
    assert compare_field("string", ref, "The affected station is SYNTH-OBS-120.", {})["ok"] is True
    assert compare_field("string", ref, "station (SYNTH-OBS-120) drifted", {})["ok"] is True
    assert compare_field("string", ref, "station SYNTH-OBS-1200 drifted", {})["ok"] is False


def test_compare_string_regex_metacharacters_escaped():
    assert compare_field("string", "a.b", "axb", {})["ok"] is False
    assert compare_field("string", "a.b", "value a.b here", {})["ok"] is True


def test_compare_unknown_type_falls_back_to_string():
    assert compare_field("category", "drift", "clock drift", {})["ok"] is True


@pytest.mark.parametrize("ftype", ["number", "integer", "datetime", "string"])
@pytest.mark.parametrize("got", [None, ""])
def test_compare_missing_values(ftype, got):
    r = compare_field(ftype, "1", got, {})
    assert r["ok"] is False
    assert r["why"] == "missing"
    assert r["type"] == ftype


def test_compare_zero_is_not_missing():
    assert compare_field("number", 0.0, 0, {})["ok"] is True


# ---------------------------------------------------------------------------
# retrieval_metrics
# ---------------------------------------------------------------------------


def test_retrieval_metrics_no_gold():
    assert retrieval_metrics([], ["a", "b"]) == {
        "retrieval_recall": None, "retrieval_precision": None, "retrieval_mrr": None,
    }


def test_retrieval_metrics_nothing_retrieved():
    m = retrieval_metrics(["a"], [])
    assert m["retrieval_recall"] == 0.0
    assert m["retrieval_precision"] is None
    assert m["retrieval_mrr"] == 0.0


def test_retrieval_metrics_basic():
    m = retrieval_metrics(["d1", "d2"], ["x", "d2", "y", "d1"])
    assert m["retrieval_recall"] == 1.0
    assert m["retrieval_precision"] == 0.5
    assert m["retrieval_mrr"] == 0.5


def test_retrieval_metrics_collection_and_chunk_ids_normalised():
    # Gold may be bare chunk ids, retrieved may carry collection prefixes or brackets.
    gold = ["chunk-7", "[chunk-9]"]
    retrieved = ["synthetic-coll/chunk-3", "synthetic-coll/chunk-9", "[synthetic-coll/chunk-7]"]
    m = retrieval_metrics(gold, retrieved)
    assert m["retrieval_recall"] == 1.0
    assert m["retrieval_precision"] == pytest.approx(2 / 3)
    assert m["retrieval_mrr"] == 0.5


def test_retrieval_metrics_miss_and_duplicates():
    m = retrieval_metrics(["g"], ["a", "b"])
    assert m == {"retrieval_recall": 0.0, "retrieval_precision": 0.0, "retrieval_mrr": 0.0}
    m = retrieval_metrics(["g", "h"], ["g", "g"])
    assert m["retrieval_recall"] == 0.5
    assert m["retrieval_precision"] == 0.5
    assert m["retrieval_mrr"] == 1.0


# ---------------------------------------------------------------------------
# score_response
# ---------------------------------------------------------------------------

QUESTION = {
    "answer_format": {
        "fields": {
            "station": {"type": "string"},
            "drift_s": {"type": "number"},
            "gap_start": {"type": "datetime"},
        }
    }
}
REFERENCE = {
    "should_abstain": False,
    "reference": {
        "station": "SYNTH-OBS-120",
        "drift_s": 1.5,
        "gap_start": "2021-03-04T05:06:07Z",
    },
    "tolerance": {"drift_s": {"abs": 0.1}, "gap_start": {"abs_seconds": 1.0}},
    "gold_evidence_ids": ["doc:synthetic-1"],
    "expected_tools": ["read_csv", "read_mseed"],
}
ABSTAIN_REF = {"should_abstain": True, "reference": {}, "gold_evidence_ids": []}
RETRIEVED = ["coll/doc:synthetic-1", "coll/doc:synthetic-2"]


def _answer(**over):
    ans = {"station": "SYNTH-OBS-120", "drift_s": 1.52, "gap_start": "2021-03-04T05:06:07.400Z"}
    ans.update(over)
    return ans


def _score(completion, reference=REFERENCE, **kw):
    kw.setdefault("retrieved_ids", RETRIEVED)
    kw.setdefault("condition_retrieval", "bm25")
    kw.setdefault("tools_offered", False)
    return score_response(QUESTION, reference, completion, **kw)


def test_score_correct_answer():
    comp = json.dumps({"answer": _answer(), "citations": ["doc:synthetic-1"], "confidence": 0.8})
    m = _score(comp)
    assert m["parsed"] is True
    assert m["abstained"] is False
    assert m["answer_accuracy"] == 1.0
    assert m["numerical_accuracy"] == 1.0
    assert m["well_formed"] is True
    assert m["scientific_score"] == 1.0
    assert m["task_success"] is True
    assert m["abstention_correct"] is True
    assert m["confidence"] == 0.8
    assert m["cited_ids"] == ["doc:synthetic-1"]
    assert m["fabricated_citations"] == 0
    assert m["citation_validity"] == 1.0
    assert m["citation_support"] == 1.0
    assert m["retrieval_recall"] == 1.0
    assert m["retrieval_precision"] == 0.5
    assert m["retrieval_mrr"] == 1.0
    assert m["failure_reason"] is None
    assert set(m["per_field"]) == {"station", "drift_s", "gap_start"}


def test_score_wrong_numeric():
    comp = json.dumps({"answer": _answer(drift_s=2.0)})
    m = _score(comp)
    assert m["per_field"]["drift_s"]["ok"] is False
    assert m["answer_accuracy"] == pytest.approx(2 / 3)
    assert m["numerical_accuracy"] == pytest.approx(1 / 2)
    assert m["well_formed"] is True
    assert m["scientific_score"] == pytest.approx(2 / 3)
    assert m["task_success"] is False
    assert m["failure_reason"] == "wrong_value: drift_s"


def test_score_multiple_wrong_fields_sorted():
    comp = json.dumps({"answer": _answer(station="SYNTH-OBS-1200", drift_s=9)})
    m = _score(comp)
    assert m["failure_reason"] == "wrong_value: drift_s,station"


def test_score_false_abstention():
    m = _score(json.dumps({"abstain": True, "reason": "insufficient data"}))
    assert m["abstained"] is True
    assert m["false_abstention"] is True
    assert m["missed_abstention"] is False
    assert m["abstention_correct"] is False
    assert m["scientific_score"] == 0.0
    assert m["task_success"] is False
    assert m["answer_accuracy"] == 0.0  # fields compared against missing answer
    assert m["failure_reason"] == "false_abstention"


def test_score_correct_abstention():
    m = _score(json.dumps({"abstain": True}), reference=ABSTAIN_REF, retrieved_ids=[])
    assert m["abstained"] is True
    assert m["abstention_correct"] is True
    assert m["per_field"] == {}
    assert m["answer_accuracy"] is None
    assert m["numerical_accuracy"] is None
    assert m["well_formed"] is True
    assert m["scientific_score"] == 1.0
    assert m["task_success"] is True
    assert m["failure_reason"] is None
    assert m["retrieval_recall"] is None  # no gold ids


def test_score_missed_abstention():
    m = _score(json.dumps({"answer": _answer()}), reference=ABSTAIN_REF)
    assert m["abstained"] is False
    assert m["missed_abstention"] is True
    assert m["abstention_correct"] is False
    assert m["scientific_score"] == 0.0
    assert m["task_success"] is False
    assert m["answer_accuracy"] is None
    assert m["failure_reason"] == "missed_abstention"


def test_score_abstain_false_string_not_abstention():
    m = _score(json.dumps({"abstain": "true"}), reference=ABSTAIN_REF)
    assert m["abstained"] is False
    assert m["failure_reason"] == "missed_abstention"


def test_score_fabricated_citations():
    comp = (
        "Based on [coll/doc:synthetic-2] and [doc:invented-9], see also [1].\n"
        + json.dumps({"answer": _answer(), "citations": ["doc:synthetic-1", "doc:made-up", "", 3]})
    )
    m = _score(comp)
    # Canonical ids keep the collection when one is given.
    assert m["cited_ids"] == ["coll/doc:synthetic-2", "doc:invented-9", "doc:made-up", "doc:synthetic-1"]
    assert m["fabricated_citations"] == 2
    assert m["citation_validity"] == 0.5
    assert m["citation_support"] == 0.25
    # Correct answer with bad citations is still a task success: metrics are separate.
    assert m["task_success"] is True


def test_score_no_citations_are_undefined():
    m = _score(json.dumps({"answer": _answer()}))
    assert m["cited_ids"] == []
    assert m["fabricated_citations"] == 0
    assert m["citation_validity"] is None
    assert m["citation_support"] is None


def test_score_citations_without_retrieval_are_all_fabricated():
    comp = json.dumps({"answer": _answer(), "citations": ["doc:synthetic-1"]})
    m = _score(comp, retrieved_ids=None, condition_retrieval="none")
    assert m["fabricated_citations"] == 1
    assert m["citation_validity"] == 0.0
    assert m["retrieval_recall"] is None
    assert m["retrieval_precision"] is None
    assert m["retrieval_mrr"] is None


def test_score_bracketed_time_is_not_a_citation():
    comp = "The gap starts at [2021-03-04T05:06:07Z].\n" + json.dumps({"answer": _answer()})
    m = _score(comp)
    assert m["cited_ids"] == []
    assert m["fabricated_citations"] == 0


def test_score_tool_selection_and_execution():
    calls = [
        {"function": "read_csv"},
        {"function": "plot", "error": "unsupported"},
        {"function": "read_csv", "error": None},
    ]
    m = _score(json.dumps({"answer": _answer()}), tools_offered=True, tool_calls=calls)
    assert m["n_tool_calls"] == 3
    assert m["n_tool_errors"] == 1
    assert m["tool_selection"] == 0.5  # read_csv of {read_csv, read_mseed}
    assert m["tool_execution"] == pytest.approx(2 / 3)


def test_score_tool_metrics_undefined():
    m = _score(json.dumps({"answer": _answer()}), tools_offered=False, tool_calls=None)
    assert m["tool_selection"] is None
    assert m["tool_execution"] is None
    assert m["n_tool_calls"] == 0
    # Offered but nothing expected -> selection undefined.
    m = _score(json.dumps({"abstain": True}), reference=ABSTAIN_REF, tools_offered=True,
               tool_calls=[{"function": "read_csv"}])
    assert m["tool_selection"] is None
    assert m["tool_execution"] == 1.0
    # Offered and expected but nothing called -> 0.
    m = _score(json.dumps({"answer": _answer()}), tools_offered=True, tool_calls=[])
    assert m["tool_selection"] == 0.0
    assert m["tool_execution"] is None


def test_score_truncated_max_tokens_vs_unparseable():
    partial = 'Let me compute the drift... {"answer": {"station": "SYNTH-OBS-120", "drift'
    m = _score(partial, stop_reason="max_tokens")
    assert m["parsed"] is False
    assert m["well_formed"] is False
    assert m["scientific_score"] == 0.0
    assert m["stop_reason"] == "max_tokens"
    assert m["failure_reason"] == "truncated_max_tokens"
    m = _score(partial, stop_reason="stop")
    assert m["failure_reason"] == "unparseable_answer"
    m = _score("no json at all")
    assert m["failure_reason"] == "unparseable_answer"


def test_score_missing_fields_not_well_formed():
    ans = _answer()
    del ans["gap_start"]
    m = _score(json.dumps({"answer": ans}))
    assert m["parsed"] is True
    assert m["well_formed"] is False
    assert m["per_field"]["gap_start"]["why"] == "missing"
    assert m["task_success"] is False
    assert m["failure_reason"] == "missing_fields"


def test_score_answer_not_a_dict():
    m = _score(json.dumps({"answer": "SYNTH-OBS-120"}))
    assert m["parsed"] is True
    assert m["answer_accuracy"] == 0.0
    assert m["failure_reason"] == "missing_fields"


def test_score_error_path():
    long = "x" * 500
    m = _score(json.dumps({"answer": _answer()}), error=long)
    assert m["well_formed"] is False
    assert m["task_success"] is False
    assert m["failure_reason"] == "error: " + "x" * 200
    m = _score("", error="timeout")
    assert m["failure_reason"] == "error: timeout"


def test_score_confidence_out_of_range_dropped():
    assert _score(json.dumps({"answer": _answer(), "confidence": 1.5}))["confidence"] is None
    assert _score(json.dumps({"answer": _answer(), "confidence": "high"}))["confidence"] is None
    assert _score(json.dumps({"answer": _answer(), "confidence": 0}))["confidence"] == 0.0


def test_score_is_deterministic():
    comp = json.dumps({"answer": _answer(drift_s=1.7), "citations": ["doc:x"]})
    assert _score(comp) == _score(comp)


# ---------------------------------------------------------------------------
# failure_reason ordering
# ---------------------------------------------------------------------------


def _m(**over):
    base = {
        "parsed": True, "missed_abstention": False, "false_abstention": False,
        "well_formed": True, "per_field": {}, "stop_reason": None,
    }
    base.update(over)
    return base


def test_failure_reason_success_is_none():
    assert failure_reason(_m(per_field={"a": {"ok": True}}), None) is None


def test_failure_reason_error_beats_everything():
    m = _m(parsed=False, missed_abstention=True, well_formed=False,
           per_field={"a": {"ok": False}}, stop_reason="max_tokens")
    assert failure_reason(m, "boom") == "error: boom"


def test_failure_reason_unparsed_beats_abstention_and_fields():
    m = _m(parsed=False, missed_abstention=True, false_abstention=True, well_formed=False,
           per_field={"a": {"ok": False}})
    assert failure_reason(m, None) == "unparseable_answer"
    m["stop_reason"] = "max_tokens"
    assert failure_reason(m, None) == "truncated_max_tokens"


def test_failure_reason_missed_beats_false_abstention_and_format():
    m = _m(missed_abstention=True, false_abstention=True, well_formed=False,
           per_field={"a": {"ok": False}})
    assert failure_reason(m, None) == "missed_abstention"


def test_failure_reason_false_abstention_beats_format():
    m = _m(false_abstention=True, well_formed=False, per_field={"a": {"ok": False}})
    assert failure_reason(m, None) == "false_abstention"


def test_failure_reason_missing_fields_beats_wrong_value():
    m = _m(well_formed=False, per_field={"a": {"ok": False}})
    assert failure_reason(m, None) == "missing_fields"


def test_failure_reason_wrong_values_sorted():
    m = _m(per_field={"zeta": {"ok": False}, "alpha": {"ok": False}, "mid": {"ok": True}})
    assert failure_reason(m, None) == "wrong_value: alpha,zeta"


def test_failure_reason_empty_error_string_is_not_error():
    assert failure_reason(_m(), "") is None


# ---------------------------------------------------------------------------
# Regression tests for review findings #19, #24, #25, #26, #28 and the budget reason
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("got", [
    "2024-05-01T00:04:00",
    "2024-05-01 00:04:00",
    "2024-05-01 00:04:00 UTC",
    "2024-05-01T00:04:00UTC",
    "2024-05-01T00:04:00 utc",
    "2024-05-01T00:04:00z",
])
def test_19_naive_and_utc_suffixed_times_are_utc(monkeypatch, got):
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset not available")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        r = compare_field("datetime", "2024-05-01T00:04:00.000Z", got, {"abs_seconds": 0.02})
    finally:
        monkeypatch.undo()
        time.tzset()
    assert r["ok"] is True
    assert r["abs_error"] == 0.0


def test_19_naive_reference_is_utc_too(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset not available")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        r = compare_field("datetime", "2024-05-01T00:04:00", "2024-05-01T00:04:00+00:00", {})
    finally:
        monkeypatch.undo()
        time.tzset()
    assert r["ok"] is True


def test_19_offset_still_respected():
    r = compare_field("datetime", "2024-05-01T00:04:00Z", "2024-04-30T17:04:00-07:00", {})
    assert r["ok"] is True
    r = compare_field("datetime", "2024-05-01T00:04:00Z", "2024-05-01T00:04:00-07:00", {})
    assert r["ok"] is False and r["abs_error"] == 7 * 3600


@pytest.mark.parametrize("got", ["SYNTH-OBS-120-B", "SYNTH-OBS-120.5", "sensor SYNTH-OBS-120-x"])
def test_24_suffix_after_reference_does_not_match(got):
    assert compare_field("string", "SYNTH-OBS-120", got, {})["ok"] is False


def test_24_sentence_punctuation_after_reference_still_matches():
    for got in ("SYNTH-OBS-120.", "It is SYNTH-OBS-120, I think", "(SYNTH-OBS-120)", "SYNTH-OBS-120.\n"):
        assert compare_field("string", "SYNTH-OBS-120", got, {})["ok"] is True, got


def test_24_decimal_suffix_on_short_code():
    assert compare_field("string", "SYNTH-SP-2", "SYNTH-SP-2.5", {})["ok"] is False
    assert compare_field("string", "SYNTH-SP-2", "SYNTH-SP-2.", {})["ok"] is True


def test_24_listing_every_candidate_fails_with_tolerance_distractors():
    tol = {"distractors": ["SYNTH-OBS-60", "SYNTH-SP-2", "SYNTH-OBS-120"]}
    got = "SYNTH-OBS-60, SYNTH-OBS-120, SYNTH-SP-2"
    r = compare_field("string", "SYNTH-OBS-120", got, tol)
    assert r["ok"] is False
    assert r["distractors_found"] == ["SYNTH-OBS-60", "SYNTH-SP-2"]
    # The reference itself in the distractor list is ignored, and distractors not named do not hurt.
    assert compare_field("string", "SYNTH-OBS-120", "SYNTH-OBS-120", tol)["ok"] is True
    # A distractor that only appears as a prefix of a longer token is not named.
    assert compare_field("string", "SYNTH-OBS-120", "SYNTH-OBS-120 (not SYNTH-OBS-600)",
                         {"distractors": ["SYNTH-OBS-60"]})["ok"] is True


def test_24_without_distractors_listing_still_passes_backward_compat():
    got = "SYNTH-OBS-60, SYNTH-OBS-120, SYNTH-SP-2"
    assert compare_field("string", "SYNTH-OBS-120", got, {})["ok"] is True


def test_24_top_level_distractors_in_answer_row():
    ref = dict(REFERENCE, distractors={"station": ["SYNTH-OBS-60"]})
    m = _score(json.dumps({"answer": _answer(station="SYNTH-OBS-120 or SYNTH-OBS-60")}), reference=ref)
    assert m["per_field"]["station"]["ok"] is False
    assert m["failure_reason"] == "wrong_value: station"
    m = _score(json.dumps({"answer": _answer()}), reference=ref)
    assert m["per_field"]["station"]["ok"] is True
    # The reference row is not modified.
    assert "distractors" not in (ref["tolerance"].get("station") or {})


def test_24_top_level_and_tolerance_distractors_merge():
    ref = dict(REFERENCE, tolerance=dict(REFERENCE["tolerance"], station={"distractors": ["SYNTH-SP-2"]}),
               distractors={"station": ["SYNTH-OBS-60"]})
    for bad in ("SYNTH-OBS-120 SYNTH-SP-2", "SYNTH-OBS-120 SYNTH-OBS-60"):
        m = _score(json.dumps({"answer": _answer(station=bad)}), reference=ref)
        assert m["per_field"]["station"]["ok"] is False, bad


def test_25_braces_in_strings_and_last_answer_wins():
    text = ('draft {"answer": {"x": "a}b"}} then {"note": "{"} and final '
            '{"answer": {"x": "c{d"}, "abstain": false}')
    assert parse_answer(text) == {"answer": {"x": "c{d"}, "abstain": False}


def test_25_nested_answer_key_does_not_replace_outer():
    obj = {"answer": {"sub": {"answer": 1}}, "citations": []}
    assert parse_answer("x " + json.dumps(obj)) == obj


def test_25_answer_inside_non_answer_wrapper_is_found():
    assert parse_answer('{"result": {"answer": {"x": 1}}}') == {"answer": {"x": 1}}


def test_25_fenced_with_brace_in_string():
    obj = {"answer": {"comment": "ends at } here"}}
    assert parse_answer("```json\n" + json.dumps(obj) + "\n```") == obj


@pytest.mark.parametrize("got,ref,tol", [
    ("1,500", 1500.0, {"rel": 0.01}),
    ("1,500,000 samples", 1.5e6, {"rel": 0.01}),
    ("1,500.25", 1500.25, {"abs": 0.01}),
    ("1\u202f500", 1500.0, {"abs": 0.5}),
    ("\u22120.042", -0.042, {"abs": 0.001}),
    ("\u22124.2e-2 s/day", -0.042, {"abs": 0.001}),
    ("4.2e-2", 0.042, {"abs": 0.001}),
    ("4.2E-02", 0.042, {"abs": 0.001}),
    ("1.5e3", 1500.0, {"abs": 0.5}),
])
def test_26_number_formats(got, ref, tol):
    r = compare_field("number", ref, got, tol)
    assert r["ok"] is True, r


def test_26_comma_that_is_not_a_thousands_separator():
    # "1,5" is not a thousands group; the first number is 1.
    assert compare_field("number", 1.0, "1,5", {})["ok"] is True
    assert compare_field("number", 3.0, "3, 4", {})["ok"] is True


def test_28_collections_are_kept():
    m = retrieval_metrics(["collA/chunk-1"], ["collB/chunk-1"])
    assert m == {"retrieval_recall": 0.0, "retrieval_precision": 0.0, "retrieval_mrr": 0.0}
    m = retrieval_metrics(["collA/chunk-1"], ["collA/chunk-1"])
    assert m["retrieval_recall"] == 1.0
    # One side with no collection matches on the chunk id.
    m = retrieval_metrics(["chunk-1"], ["collB/chunk-1"])
    assert m["retrieval_recall"] == 1.0 and m["retrieval_mrr"] == 1.0
    m = retrieval_metrics(["collA/chunk-1"], ["[chunk-1]"])
    assert m["retrieval_recall"] == 1.0


def test_28_citation_in_other_collection_is_fabricated():
    comp = json.dumps({"answer": _answer(), "citations": ["other/doc:synthetic-1"]})
    m = _score(comp)
    assert m["cited_ids"] == ["other/doc:synthetic-1"]
    assert m["fabricated_citations"] == 1
    assert m["citation_validity"] == 0.0
    # Gold is bare, so it matches on the chunk id regardless of collection.
    assert m["citation_support"] == 1.0


@pytest.mark.parametrize("tok", ["2021-03-04T05:06:07Z", "2021-03-04T05:06:07.5Z", "00:04:00",
                                 "05:06", "2021-03-04T05:06:07-08:00"])
def test_28_bracketed_times_are_not_citations(tok):
    m = _score(f"Gap at [{tok}].\n" + json.dumps({"answer": _answer()}))
    assert m["cited_ids"] == []


def test_28_bracketed_ids_still_count():
    m = _score("See [coll/doc:synthetic-1] and [doc:x] but not [1] or [chunk-7].\n"
               + json.dumps({"answer": _answer()}))
    assert m["cited_ids"] == ["coll/doc:synthetic-1", "doc:x"]


def test_budget_limit_type_overrides_unparseable_and_truncated():
    call = "I'll call a tool now"
    m = _score(call, limit_type="message")
    assert m["failure_reason"] == "budget_exhausted:message"
    assert m["scorer_failure_reason"] == "unparseable_answer"
    assert m["limit_type"] == "message"
    m = _score(call, limit_type="token", stop_reason="max_tokens")
    assert m["failure_reason"] == "budget_exhausted:token"
    assert m["scorer_failure_reason"] == "truncated_max_tokens"


def test_budget_limit_type_absent_keeps_old_behaviour():
    m = _score("no json", stop_reason="max_tokens")
    assert m["failure_reason"] == m["scorer_failure_reason"] == "truncated_max_tokens"
    assert m["limit_type"] is None


def test_budget_error_still_first():
    m = _score("no json", limit_type="message", error="boom")
    assert m["failure_reason"] == "error: boom"
    assert failure_reason(_m(parsed=False), None, limit_type="time") == "budget_exhausted:time"
    assert failure_reason(_m(), "x", limit_type="time") == "error: x"
