"""Regression tests for review finding #13: the leakage guard flags a single
computed numeric answer, and a short value written after its field-name stem."""

from __future__ import annotations

import pytest

from repere_suites.rca.bench.mock_corpus import corpus
from repere_suites.rca.bench.retrieval import (
    EvalLeakageError,
    LeakageIndex,
    RetrievalRecord,
    RetrievedItem,
    assert_no_eval_leakage,
    check_record_leakage,
)

QS = [{"id": "rca-syn-deployment-001", "question": "Which sensor was installed?"},
      {"id": "rca-syn-clockdrift-001", "question": "Estimate the drift."},
      {"id": "rca-syn-missing-001", "question": "Where is the gap?"},
      {"id": "rca-syn-calfigure-001", "question": "Read the sensitivity and corner period."}]
ANS = [{"id": "rca-syn-deployment-001", "reference": {"epoch_number": 2, "sensor": "SYNTH-OBS-120"},
        "tolerance": {"epoch_number": {"abs": 0}}},
       {"id": "rca-syn-clockdrift-001", "reference": {"drift_s_per_day": 0.042, "offset_at_query_s": 2.87},
        "tolerance": {"drift_s_per_day": {"abs": 0.003}, "offset_at_query_s": {"abs": 0.05}}},
       {"id": "rca-syn-missing-001", "reference": {"first_missing_utc": "2024-05-01T00:04:00.000Z",
                                                   "n_missing": 750}, "tolerance": {}},
       {"id": "rca-syn-calfigure-001", "reference": {"sensitivity_v_per_m_s": 1500.0, "corner_period_s": 120.0},
        "tolerance": {"sensitivity_v_per_m_s": {"rel": 0.1}, "corner_period_s": {"rel": 0.2}}}]


def _doc(text: str) -> dict:
    return {"id": "doc:x", "title": "", "text": text}


@pytest.mark.parametrize("text", [
    "The sensor SYNTH-OBS-120 was installed in epoch 2.",
    "The station clock drifts by 0.042 s per day according to the GPS log.",
    "The gap analysis found 750 missing samples.",
    "At the query time the offset was 2.87 s.",
    "The plateau sensitivity is 1,500 V/(m/s).",
    "Deployment epoch #2 used a SYNTH-OBS-120.",
])
def test_single_computed_value_or_stem_value_is_flagged(text):
    with pytest.raises(EvalLeakageError, match="doc:x: contains a reference answer"):
        assert_no_eval_leakage([_doc(text)], QS, ANS)


@pytest.mark.parametrize("text", [
    "Ocean bottom seismometers record pressure and ground motion.",
    "A SYNTH-OBS-120 broadband sensor was deployed at the site.",  # lone string value
    "Epoch 1 used a SYNTH-OBS-60; epoch 2 used a SYNTH-OBS-120; epoch 3 a SYNTH-SP-2.",  # candidate list
    "The site has 2 sensors, one a SYNTH-OBS-120.",  # '2' not after the stem
    "Station SYNTH-OBS-120 and SYNTH-OBS-1200 notes, epoch 20.",  # inside ids / longer numbers
    "The drift was 0.04 s/day and offset 2.9 s.",  # different (coarser) numbers
])
def test_legitimate_evidence_passes(text):
    assert_no_eval_leakage([_doc(text)], QS, ANS)


def test_mock_corpus_still_clean():
    c = corpus()
    assert_no_eval_leakage(c["documents"], QS, ANS, nodes=c["nodes"], edges=c["edges"])


def test_reason_names_the_decisive_field_and_case():
    idx = LeakageIndex.build(QS, ANS)
    assert idx.reasons("found 750 missing samples", case_id="rca-syn-missing-001") == [
        "contains a reference answer (computed value of n_missing, case rca-syn-missing-001)"]
    # limited to another case, the same text is clean
    assert idx.reasons("found 750 missing samples", case_id="rca-syn-clockdrift-001") == []
    # a small integer alone is never decisive
    assert idx.reasons("epoch 2 began in August", case_id="rca-syn-deployment-001") == []


def test_record_check_drops_single_computed_value():
    items = [RetrievedItem("d1", "document", "t", "At the query time the offset was 2.87 s.", 1, None),
             RetrievedItem("d2", "document", "t", "Clocks drift on ocean-bottom instruments.", 2, None)]
    rec = RetrievalRecord(mode="keyword", backend="atlas", question="q", search_query="q", items=items)
    assert check_record_leakage(rec, questions=QS, answers=ANS, case_id="rca-syn-clockdrift-001") == ["d1"]
