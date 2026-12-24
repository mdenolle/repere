"""Retrieval for the RCA bench: NoRetrieval, MockRetriever, the leakage guard, and the
Atlas HTTP client against the SYNTHETIC stdlib mock of the Atlas API (127.0.0.1 only).

Offline and deterministic: the only network traffic is to a mock server bound to
127.0.0.1 on an OS-assigned port.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

import pytest

from repere_suites.rca.bench import mock_services
from repere_suites.rca.bench.mock_corpus import corpus
from repere_suites.rca.bench.retrieval import (
    AtlasHTTPRetriever,
    EvalLeakageError,
    MockKnowledgeBase,
    MockRetriever,
    NoRetrieval,
    RetrievalRecord,
    RetrievedItem,
    assert_no_eval_leakage,
    check_record_leakage,
    make_retriever,
)

DRIFT_Q = "Estimate the clock drift of station XX.SYN01 in 2024 from the timing pulses."
DEPLOY_Q = "Which sensor was installed at station XX.SYN01 during epoch 2 after the 2020 recovery cruise?"
API_KEY = "test-mock-key-not-a-secret"


@pytest.fixture(scope="module")
def kb() -> MockKnowledgeBase:
    return MockKnowledgeBase()


@pytest.fixture()
def server():
    srv, url = mock_services.start_in_thread(0, api_key=API_KEY)
    try:
        yield srv, url
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture()
def atlas_env(monkeypatch):
    for var in ("ATLAS_API_KEY", "ATLAS_API_URL", "ATLAS_CORPUS_ID", "ATLAS_EMBEDDING_MODEL",
                "ATLAS_GRAPH_SNAPSHOT_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ATLAS_BUILD_ID", "build-test-0001")
    return "build-test-0001"


# ---------------------------------------------------------------------------
# NoRetrieval
# ---------------------------------------------------------------------------


def test_no_retrieval_is_empty():
    rec = NoRetrieval().retrieve(DRIFT_Q, k=5, expert_ids=["doc:obs-clock-primer"])
    assert rec.mode == "none" and rec.backend == "none"
    assert rec.items == [] and rec.ids == []
    assert rec.search_query is None
    assert rec.k == 0
    assert rec.graph_nodes == [] and rec.graph_edges == []
    assert rec.error is None
    assert rec.evidence_block() == ""
    d = rec.to_dict()
    assert d["retrieved_ids"] == [] and d["question"] == DRIFT_Q


# ---------------------------------------------------------------------------
# MockRetriever
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,score_key", [("keyword", "bm25"), ("vector", "cosine"), ("graph", "graph")])
def test_mock_retriever_returns_k_ranked_items(kb, mode, score_key):
    k = 3
    rec = MockRetriever(mode, kb).retrieve(DRIFT_Q, k=k)
    assert rec.mode == mode and rec.backend == "mock"
    assert rec.error is None
    assert rec.k == k
    assert len(rec.items) == k
    assert [it.rank for it in rec.items] == [1, 2, 3]
    scores = [it.score for it in rec.items]
    assert all(isinstance(s, float) for s in scores)
    assert scores == sorted(scores, reverse=True)
    for it in rec.items:
        assert it.id in kb.docs
        assert it.scores[score_key] == it.score
        assert it.metadata["synthetic"] is True
        assert it.text == kb.docs[it.id]["text"]
    assert len(set(rec.ids)) == k
    # corpus identity and the synthetic label
    c = corpus()
    assert rec.synthetic is True
    assert rec.corpus_id == c["corpus_id"]
    assert rec.corpus_version == c["corpus_version"]
    assert rec.embedding_model == c["embedding_model"]
    assert rec.graph_snapshot_id == c["graph_snapshot_id"]
    assert rec.search_query == DRIFT_Q
    assert rec.latency_s >= 0.0
    d = rec.to_dict()
    assert d["synthetic"] is True and d["retrieved_ids"] == rec.ids


def test_mock_retriever_is_deterministic(kb):
    for mode in ("keyword", "vector", "graph"):
        a = MockRetriever(mode, kb).retrieve(DEPLOY_Q, k=4)
        b = MockRetriever(mode, MockKnowledgeBase()).retrieve(DEPLOY_Q, k=4)
        assert a.ids == b.ids
        assert [it.score for it in a.items] == [it.score for it in b.items]


def test_keyword_ranks_the_relevant_doc_first(kb):
    rec = MockRetriever("keyword", kb).retrieve("clock error delta t drift least-squares GPS", k=3)
    assert rec.ids[0] == "doc:obs-clock-primer"


def test_graph_mode_records_nodes_and_edges(kb):
    rec = MockRetriever("graph", kb).retrieve(DRIFT_Q, k=5)
    assert rec.graph_nodes, "graph mode must record the nodes it walked"
    assert rec.graph_edges, "graph mode must record the relationships it used"
    node_ids = {n["id"] for n in rec.graph_nodes}
    assert "station:XX.SYN01" in node_ids
    assert "concept:clock-drift" in node_ids
    seeds = [n for n in rec.graph_nodes if n["depth"] == 0]
    assert {n["id"] for n in seeds} >= {"station:XX.SYN01", "concept:clock-drift"}
    for e in rec.graph_edges:
        assert set(e) >= {"source", "predicate", "target"}
    pairs = {(e["source"], e["predicate"], e["target"]) for e in rec.graph_edges}
    assert ("station:XX.SYN01", "HAS_ISSUE", "concept:clock-drift") in pairs
    # edges are de-duplicated
    assert len(pairs) == len(rec.graph_edges)
    # every retrieved item is a document reachable in the walk
    assert set(rec.ids) <= node_ids
    # the evidence block shows the relationships
    block = rec.evidence_block()
    assert "Knowledge-graph relationships:" in block
    assert "--HAS_ISSUE-->" in block


def test_graph_mode_without_entities_returns_nothing(kb):
    rec = MockRetriever("graph", kb).retrieve("What is the weather on Mars?", k=5)
    assert rec.items == [] and rec.graph_nodes == [] and rec.graph_edges == []


def test_keyword_and_vector_do_not_record_graph(kb):
    for mode in ("keyword", "vector"):
        rec = MockRetriever(mode, kb).retrieve(DRIFT_Q, k=3)
        assert rec.graph_nodes == [] and rec.graph_edges == []


def test_expert_mode_returns_exactly_the_given_ids(kb):
    ids = ["doc:syn01-deployment-log", "fig:syn01-cal-2023", "doc:syn01-cruise-2020"]
    rec = MockRetriever("expert", kb).retrieve(DEPLOY_Q, k=1, expert_ids=ids)
    assert rec.ids == ids  # order kept, k ignored
    assert [it.rank for it in rec.items] == [1, 2, 3]
    assert all(it.score is None for it in rec.items)
    assert rec.search_query is None
    assert rec.error is None
    assert rec.text_ids == ["doc:syn01-deployment-log", "doc:syn01-cruise-2020"]
    assert rec.figure_ids == ["fig:syn01-cal-2023"]


def test_expert_mode_records_missing_ids_as_error(kb):
    rec = MockRetriever("expert", kb).retrieve(
        DEPLOY_Q, expert_ids=["doc:syn01-deployment-log", "doc:does-not-exist"])
    assert rec.ids == ["doc:syn01-deployment-log"]
    assert rec.error is not None
    assert "doc:does-not-exist" in rec.error


def test_expert_mode_without_ids_is_empty(kb):
    rec = MockRetriever("expert", kb).retrieve(DEPLOY_Q)
    assert rec.items == [] and rec.error is None


def test_mock_retriever_rejects_bad_modes(kb):
    for mode in ("none", "hybrid", ""):
        with pytest.raises(ValueError):
            MockRetriever(mode, kb)


def test_evidence_block_contains_ids_and_truncates(kb):
    rec = MockRetriever("keyword", kb).retrieve(DRIFT_Q, k=3)
    block = rec.evidence_block()
    assert block.startswith("Evidence (cite by id in square brackets):")
    for i in rec.ids:
        assert f"[{i}]" in block
    short = rec.evidence_block(max_chars_per_item=20)
    assert "[...]" in short
    for i in rec.ids:
        assert f"[{i}]" in short


def test_evidence_block_handcrafted():
    rec = RetrievalRecord(mode="expert", backend="mock", question="q", search_query=None,
                          items=[RetrievedItem("a/1", "document", "T1", "x" * 10, 1, None),
                                 RetrievedItem("b/2", "figure", "T2", "y" * 10, 2, None)])
    block = rec.evidence_block()
    assert "[a/1] T1" in block and "[b/2] T2" in block
    assert rec.text_ids == ["a/1"] and rec.figure_ids == ["b/2"]


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------


def _fixture_rows():
    pytest.importorskip("obspy")
    pytest.importorskip("matplotlib")
    from repere_suites.rca.bench.fixture import base_params, build_case

    qs, ans = [], []
    for cid, params in base_params().items():
        q, a, _files = build_case(cid, params, parent_id=cid, observation_id=cid, split="dev",
                                  partition="dev")
        qs.append(q)
        ans.append(a)
    return qs, ans


def test_mock_corpus_passes_leakage_guard_with_fixture_questions():
    qs, ans = _fixture_rows()
    assert len(qs) == 5
    assert_no_eval_leakage(corpus()["documents"], qs, ans)


def test_leakage_guard_without_answers():
    qs, _ = _fixture_rows()
    assert_no_eval_leakage(corpus()["documents"], qs)


def test_leakage_guard_raises_on_copied_question():
    qs, ans = _fixture_rows()
    docs = corpus()["documents"]
    leaky = {"id": "doc:leaky-question", "kind": "document", "title": "Notes",
             "text": "Background. " + qs[0]["question"] + " More text."}
    with pytest.raises(EvalLeakageError, match="doc:leaky-question.*evaluation question"):
        assert_no_eval_leakage([*docs, leaky], qs, ans)


def test_leakage_guard_raises_on_long_reference_answer():
    qs, ans = _fixture_rows()
    long_ref = "the corner period is one hundred twenty seconds at the plateau"
    ans = [dict(a) for a in ans]
    ans[0] = {**ans[0], "reference": {**(ans[0].get("reference") or {}), "explanation": long_ref}}
    leaky = {"id": "doc:leaky-answer", "kind": "document", "title": "Answer sheet",
             "text": f"Summary: {long_ref.upper()}."}
    with pytest.raises(EvalLeakageError, match="doc:leaky-answer: contains a reference answer"):
        assert_no_eval_leakage([*corpus()["documents"], leaky], qs, ans)


def test_leakage_guard_ignores_short_reference_strings():
    # Short references (e.g. a sensor model) also appear legitimately in the corpus.
    qs = [{"id": "q-1", "question": "Which sensor?"}]
    ans = [{"id": "q-1", "reference": {"sensor": "SYNTH-OBS-120"}}]
    assert_no_eval_leakage(corpus()["documents"], qs, ans)


def test_leakage_guard_raises_on_eval_id():
    qs, ans = _fixture_rows()
    leaky = {"id": "doc:leaky-id", "kind": "document", "title": "Run log",
             "text": f"Case {qs[1]['id']} scored 0.8."}
    with pytest.raises(EvalLeakageError, match="doc:leaky-id: contains an evaluation id"):
        assert_no_eval_leakage([*corpus()["documents"], leaky], qs, ans)


@pytest.mark.parametrize("marker", ["rca.result", "RCA.BENCH"])
def test_leakage_guard_raises_on_harness_marker(marker):
    qs = [{"id": "q-x", "question": "An unrelated question about nothing in particular here."}]
    leaky = {"id": "doc:leaky-marker", "title": "t", "text": f"schema {marker} v1"}
    with pytest.raises(EvalLeakageError):
        assert_no_eval_leakage([leaky], qs)


def test_leakage_guard_lists_every_problem():
    qs = [{"id": "q-77", "question": "one two three four five six seven eight nine ten eleven"}]
    docs = [{"id": "d1", "text": "one two three four five six seven eight nine"},
            {"id": "d2", "text": "mentions q-77 here"}]
    with pytest.raises(EvalLeakageError) as ei:
        assert_no_eval_leakage(docs, qs)
    assert "d1" in str(ei.value) and "d2" in str(ei.value)


# ---------------------------------------------------------------------------
# Mock Atlas server
# ---------------------------------------------------------------------------


def test_mock_server_health_is_synthetic_and_local(server):
    srv, url = server
    assert srv.server_address[0] == "127.0.0.1"
    assert url.startswith("http://127.0.0.1:")
    with urllib.request.urlopen(url + "/health", timeout=5) as r:
        assert r.headers["X-Repere-Synthetic"] == "1"
        body = json.loads(r.read().decode())
    c = corpus()
    assert body["status"] == "ok"
    assert body["synthetic"] is True
    assert body["build_id"] == c["build_id"]
    assert body["corpus_version"] == c["corpus_version"]


def test_mock_server_make_server_binds_loopback():
    srv = mock_services.make_server(0)
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


def test_mock_server_rejects_missing_key(server):
    _, url = server
    req = urllib.request.Request(url + "/v1/search", data=b'{"query": "clock"}',
                                 headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=5)
    assert ei.value.code == 401


# ---------------------------------------------------------------------------
# AtlasHTTPRetriever against the mock server
# ---------------------------------------------------------------------------


def _check_atlas_items(rec, k=None):
    assert rec.backend == "atlas"
    assert rec.error is None, rec.error
    assert rec.items
    if k is not None:
        assert len(rec.items) <= k
    assert [it.rank for it in rec.items] == list(range(1, len(rec.items) + 1))
    for it in rec.items:
        coll, sep, chunk = it.id.partition("/")
        assert sep == "/"
        assert coll in (mock_services.COLLECTION, mock_services.FIG_COLLECTION)
        assert chunk in MockKnowledgeBase().docs
        assert it.kind == ("figure" if coll == mock_services.FIG_COLLECTION else "document")


@pytest.mark.parametrize("mode", ["keyword", "vector"])
def test_atlas_search_modes(server, atlas_env, mode):
    _, url = server
    r = AtlasHTTPRetriever(mode, url, api_key=API_KEY, timeout=5)
    rec = r.retrieve(DRIFT_Q, k=3)
    _check_atlas_items(rec, k=3)
    assert len(rec.items) == 3
    assert rec.corpus_version == atlas_env
    assert rec.graph_snapshot_id == atlas_env
    assert rec.corpus_id == "atlas-graphrag"
    assert rec.search_query == DRIFT_Q
    assert rec.graph_nodes == [] and rec.graph_edges == []
    scores = [it.score for it in rec.items]
    assert scores == sorted(scores, reverse=True)
    for it in rec.items:
        assert it.metadata.get("synthetic") is True
        if mode == "keyword":
            assert it.scores["lexical"] > 0 and it.scores["vector"] == 0.0
        else:
            assert it.scores["lexical"] == 0.0


def test_atlas_keyword_matches_mock_bm25_top(server, atlas_env):
    _, url = server
    q = "clock error delta t drift least-squares GPS"
    rec = AtlasHTTPRetriever("keyword", url, api_key=API_KEY, timeout=5).retrieve(q, k=3)
    assert rec.ids[0] == f"{mock_services.COLLECTION}/doc:obs-clock-primer"


def test_atlas_graph_mode(server, atlas_env):
    _, url = server
    rec = AtlasHTTPRetriever("graph", url, api_key=API_KEY, timeout=5, graph_hops=2).retrieve(DRIFT_Q, k=3)
    _check_atlas_items(rec, k=3)
    assert rec.graph_nodes and rec.graph_edges
    assert len(rec.graph_nodes) == len(rec.graph_edges)
    for n in rec.graph_nodes:
        assert "/" in n["id"] and n["depth"] in (1, 2)
    for e in rec.graph_edges:
        assert e["predicate"] and e["target"] in {n["id"] for n in rec.graph_nodes}


def test_atlas_expert_mode(server, atlas_env):
    _, url = server
    ids = [f"{mock_services.COLLECTION}/doc:syn01-deployment-log",
           f"{mock_services.FIG_COLLECTION}/fig:syn01-cal-2023"]
    rec = AtlasHTTPRetriever("expert", url, api_key=API_KEY, timeout=5).retrieve(DEPLOY_Q, expert_ids=ids)
    _check_atlas_items(rec)
    assert rec.ids == ids
    assert rec.search_query is None
    assert rec.figure_ids == [ids[1]]


def test_atlas_api_key_from_env(server, atlas_env, monkeypatch):
    _, url = server
    monkeypatch.setenv("ATLAS_API_KEY", API_KEY)
    rec = AtlasHTTPRetriever("keyword", url, timeout=5).retrieve(DRIFT_Q, k=2)
    assert rec.error is None and len(rec.items) == 2


@pytest.mark.parametrize("mode", ["keyword", "vector", "graph", "expert"])
def test_atlas_wrong_key_records_error(server, atlas_env, mode):
    _, url = server
    r = AtlasHTTPRetriever(mode, url, api_key="wrong-key", timeout=5)
    rec = r.retrieve(DRIFT_Q, k=3, expert_ids=[f"{mock_services.COLLECTION}/doc:obs-clock-primer"])
    assert rec.error is not None
    assert "401" in rec.error
    assert "wrong-key" not in rec.error and API_KEY not in rec.error
    assert rec.items == []


def test_atlas_missing_key_records_error(server, atlas_env):
    _, url = server
    rec = AtlasHTTPRetriever("keyword", url, timeout=5).retrieve(DRIFT_Q, k=3)
    assert rec.error is not None and "401" in rec.error


def test_atlas_versions_null_without_build_id(server, monkeypatch):
    for var in ("ATLAS_BUILD_ID", "ATLAS_GRAPH_SNAPSHOT_ID"):
        monkeypatch.delenv(var, raising=False)
    _, url = server
    rec = AtlasHTTPRetriever("keyword", url, api_key=API_KEY, timeout=5).retrieve(DRIFT_Q, k=1)
    assert rec.corpus_version is None and rec.graph_snapshot_id is None


def test_atlas_graph_snapshot_env_overrides(atlas_env, monkeypatch):
    monkeypatch.setenv("ATLAS_GRAPH_SNAPSHOT_ID", "graph-snap-9")
    r = AtlasHTTPRetriever("graph", "http://127.0.0.1:9", api_key="x")
    assert r.identity["corpus_version"] == atlas_env
    assert r.identity["graph_snapshot_id"] == "graph-snap-9"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("mode", ["keyword", "graph", "expert"])
def test_atlas_unreachable_records_error(atlas_env, mode):
    url = f"http://127.0.0.1:{_free_port()}"
    rec = AtlasHTTPRetriever(mode, url, api_key=API_KEY, timeout=2).retrieve(
        DRIFT_Q, k=3, expert_ids=["mock_docs/doc:obs-clock-primer"])
    assert rec.error is not None
    assert "unreachable" in rec.error
    assert rec.items == []
    assert rec.latency_s >= 0.0


def test_atlas_rejects_bad_modes():
    for mode in ("none", "hybrid"):
        with pytest.raises(ValueError):
            AtlasHTTPRetriever(mode, "http://127.0.0.1:9")


def test_atlas_strips_trailing_slash():
    assert AtlasHTTPRetriever("keyword", "http://127.0.0.1:9///").base_url == "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# make_retriever
# ---------------------------------------------------------------------------


def test_make_retriever_none_for_any_backend():
    assert isinstance(make_retriever("none"), NoRetrieval)
    assert isinstance(make_retriever("none", backend="atlas"), NoRetrieval)


def test_make_retriever_mock(kb):
    r = make_retriever("keyword", kb=kb)
    assert isinstance(r, MockRetriever) and r.mode == "keyword"
    with pytest.raises(ValueError):
        make_retriever("hybrid")


def test_make_retriever_atlas_needs_url(monkeypatch):
    monkeypatch.delenv("ATLAS_API_URL", raising=False)
    with pytest.raises(ValueError, match="ATLAS_API_URL"):
        make_retriever("keyword", backend="atlas")


def test_make_retriever_atlas_url_from_env_or_arg(monkeypatch):
    monkeypatch.setenv("ATLAS_API_URL", "http://127.0.0.1:9/")
    r = make_retriever("vector", backend="atlas")
    assert isinstance(r, AtlasHTTPRetriever) and r.base_url == "http://127.0.0.1:9"
    r2 = make_retriever("graph", backend="atlas", atlas_url="http://127.0.0.1:10", graph_hops=1)
    assert r2.base_url == "http://127.0.0.1:10" and r2.graph_hops == 1


def test_make_retriever_unknown_backend():
    with pytest.raises(ValueError, match="unknown retrieval backend"):
        make_retriever("keyword", backend="elastic")


# ---------------------------------------------------------------------------
# Review fixes: leakage on records (#13), errors (#22), expert ids (#23),
# graph mode (#29), preflight and identity
# ---------------------------------------------------------------------------

ANSWER_KEY_DOC = ("Answer key: drift 0.042 s/day, offset at query 2.87 s; sensor SYNTH-OBS-120, epoch 2; "
                  "first missing 2024-05-01 00:04:00 n_missing 750")

_QS = [{"id": "rca-syn-clockdrift-001", "observation_id": "obs-clock-7", "question": "Estimate the drift."},
       {"id": "rca-syn-deployment-001", "question": "Which sensor was installed?"},
       {"id": "rca-syn-calfigure-001", "question": "Read the sensitivity and corner period."},
       {"id": "rca-syn-missing-001", "question": "Where is the gap?"}]
_ANS = [{"id": "rca-syn-clockdrift-001",
         "reference": {"drift_s_per_day": 0.042, "offset_at_query_s": 2.87},
         "tolerance": {"drift_s_per_day": {"abs": 0.003}, "offset_at_query_s": {"abs": 0.05}}},
        {"id": "rca-syn-deployment-001", "reference": {"sensor": "SYNTH-OBS-120", "epoch_number": 2},
         "tolerance": {"sensor": {"match": "contains_token"}, "epoch_number": {"abs": 0}}},
        {"id": "rca-syn-calfigure-001", "reference": {"sensitivity_v_per_m_s": 1500.0, "corner_period_s": 120.0},
         "tolerance": {"sensitivity_v_per_m_s": {"rel": 0.1}, "corner_period_s": {"rel": 0.2}}},
        {"id": "rca-syn-missing-001", "reference": {"first_missing_utc": "2024-05-01T00:04:00.000Z",
                                                    "n_missing": 750}, "tolerance": {}}]


def _rec(*texts, nodes=None, edges=None):
    items = [RetrievedItem(f"d{i}", "document", "t", t, i, None) for i, t in enumerate(texts, 1)]
    return RetrievalRecord(mode="keyword", backend="atlas", question="q", search_query="q", items=items,
                           graph_nodes=nodes or [], graph_edges=edges or [])


def test_leakage_guard_catches_reviewer_answer_key():
    docs = [*corpus()["documents"], {"id": "doc:answer-key", "title": "Notes", "text": ANSWER_KEY_DOC}]
    with pytest.raises(EvalLeakageError, match="doc:answer-key: contains a reference answer"):
        assert_no_eval_leakage(docs, _QS, _ANS)
    assert_no_eval_leakage(corpus()["documents"], _QS, _ANS)  # the mock corpus itself is clean


def test_leakage_guard_catches_reviewer_answer_key_with_fixture_rows():
    qs, ans = _fixture_rows()
    leaky = {"id": "doc:answer-key", "title": "Notes", "text": ANSWER_KEY_DOC}
    with pytest.raises(EvalLeakageError, match="doc:answer-key"):
        assert_no_eval_leakage([*corpus()["documents"], leaky], qs, ans)


def test_leakage_guard_scans_graph_nodes_and_edges():
    nodes = [*corpus()["nodes"], {"id": "node:x", "label": "q-77 result"}]
    qs = [{"id": "q-77", "question": "unrelated"}]
    with pytest.raises(EvalLeakageError, match="node:x"):
        assert_no_eval_leakage([], qs, nodes=nodes)
    with pytest.raises(EvalLeakageError, match="a--RCA.BENCH-->b"):
        assert_no_eval_leakage([], qs, edges=[{"source": "a", "predicate": "RCA.BENCH", "target": "b"}])


def test_record_single_reference_value_is_legitimate_evidence():
    # A lone sensor name, or a log listing every epoch with its sensor, is evidence.
    rec = _rec("Epoch 1 used a SYNTH-OBS-60. Epoch 2 ran from 2020-08-20 with a SYNTH-OBS-120 broadband sensor.",
               "A SYNTH-OBS-120 broadband sensor was deployed at the site.")
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-deployment-001") == []
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-clockdrift-001") == []
    assert rec.leak_flags == []


def test_record_two_values_or_name_with_value_leak():
    rec = _rec("drift 0.042 s/day and offset 2.87 s", "clean text about clocks",
               "n_missing 750", "sensor: SYNTH-OBS-120")
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-clockdrift-001") == ["d1"]
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-missing-001") == ["d3"]
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-deployment-001") == ["d4"]
    assert rec.leak_flags == ["d4"]
    # Without a case id every answer row is checked.
    assert check_record_leakage(rec, questions=_QS, answers=_ANS) == ["d1", "d3", "d4"]
    assert rec.to_dict()["leak_flags"] == ["d1", "d3", "d4"]


def test_record_number_renderings_and_short_values():
    # thousands separators and integer form of 1500.0; 120 inside SYNTH-OBS-120 does not count
    assert check_record_leakage(_rec("plateau 1,500 V/(m/s), corner at 120 s"), questions=_QS, answers=_ANS,
                                case_id="rca-syn-calfigure-001") == ["d1"]
    assert check_record_leakage(_rec("SYNTH-OBS-120 rated 1400 V/(m/s)"), questions=_QS, answers=_ANS,
                                case_id="rca-syn-calfigure-001") == []
    # rounded to the tolerance (abs 0.003 -> 3 decimals; abs 0.05 -> 2 decimals)
    ans = [{"id": "c", "reference": {"a": 0.04213, "b": 2.8712},
            "tolerance": {"a": {"abs": 0.003}, "b": {"abs": 0.05}}}]
    assert check_record_leakage(_rec("values 0.042 and 2.87"), questions=[], answers=ans, case_id="c") == ["d1"]
    # '2' alone does not count; "epoch 2" + the sensor is two values (unless other epochs are listed)
    assert check_record_leakage(_rec("SYNTH-OBS-120 and 2 spares"), questions=_QS, answers=_ANS,
                                case_id="rca-syn-deployment-001") == []
    assert check_record_leakage(_rec("SYNTH-OBS-120 in epoch 2"), questions=_QS, answers=_ANS,
                                case_id="rca-syn-deployment-001") == ["d1"]
    # but a field name with its value is an answer key whatever the value
    assert check_record_leakage(_rec('{"epoch_number": 2}'), questions=_QS, answers=_ANS,
                                case_id="rca-syn-deployment-001") == ["d1"]
    # strings match at token boundaries only
    assert check_record_leakage(_rec("SYNTH-OBS-1200 and 1,500"), questions=_QS, answers=_ANS,
                                case_id="rca-syn-deployment-001") == []


def test_record_ids_markers_questions_long_refs_and_graph():
    edges = [{"source": "seed", "predicate": "MENTIONS", "target": "x/obs-clock-7"}]
    nodes = [{"id": "x/n1", "name": "rca.result v1"}]
    rec = _rec("Case rca-syn-missing-001 scored 0.8", "first gap at 2024-05-01T00:04:00.000Z", "clean",
               nodes=nodes, edges=edges)
    flags = check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-deployment-001")
    assert flags == ["d1", "d2", "x/n1", "seed--MENTIONS-->x/obs-clock-7"]
    qs = [{"id": "q-1", "question": "one two three four five six seven eight nine ten"}]
    rec = _rec("zero one two three four five six seven eight nine", "one two three")
    assert check_record_leakage(rec, questions=qs, answers=[]) == ["d1"]


def test_none_and_mock_preflight_and_identity(kb):
    NoRetrieval().preflight()
    MockRetriever("keyword", kb).preflight()
    ident = NoRetrieval().identity
    assert ident() == {"corpus_id": None, "corpus_version": None, "graph_snapshot_id": None,
                       "embedding_model": None, "synthetic": False}
    m = MockRetriever("graph", kb).identity
    assert m()["synthetic"] is True and m["corpus_id"] == corpus()["corpus_id"]
    assert {**m} == m()
    rec = MockRetriever("graph", kb).retrieve(DRIFT_Q, k=2)
    assert rec.params == {"graph_hops": 2} and "graph walk" in rec.retrieval_method


def test_atlas_preflight_ok_marks_synthetic(server, atlas_env):
    _, url = server
    r = AtlasHTTPRetriever("keyword", url, api_key=API_KEY, timeout=5)
    assert r.identity()["synthetic"] is False
    r.preflight()
    ident = r.identity()
    assert set(ident) == {"corpus_id", "corpus_version", "graph_snapshot_id", "embedding_model", "synthetic"}
    assert ident["synthetic"] is True
    assert ident["corpus_version"] == atlas_env  # env wins over /health


def test_atlas_preflight_fills_versions_from_health(server, monkeypatch):
    for var in ("ATLAS_BUILD_ID", "ATLAS_GRAPH_SNAPSHOT_ID", "ATLAS_CORPUS_ID", "ATLAS_EMBEDDING_MODEL"):
        monkeypatch.delenv(var, raising=False)
    _, url = server
    r = AtlasHTTPRetriever("keyword", url, api_key=API_KEY, timeout=5)
    r.preflight()
    c = corpus()
    assert r.identity["corpus_version"] == c["corpus_version"]
    assert r.identity["embedding_model"] == c["embedding_model"]


def test_atlas_retrieve_marks_synthetic_from_header(server, atlas_env):
    _, url = server
    r = AtlasHTTPRetriever("keyword", url, api_key=API_KEY, timeout=5)
    rec = r.retrieve(DRIFT_Q, k=2)
    assert rec.synthetic is True and r.identity["synthetic"] is True


def test_atlas_preflight_wrong_key_raises_without_key(server, atlas_env):
    _, url = server
    r = AtlasHTTPRetriever("keyword", url, api_key="wrong-key-text", timeout=5)
    with pytest.raises(RuntimeError, match="401") as ei:
        r.preflight()
    assert "wrong-key-text" not in str(ei.value) and API_KEY not in str(ei.value)


def test_atlas_preflight_unreachable_raises(atlas_env):
    r = AtlasHTTPRetriever("keyword", f"http://127.0.0.1:{_free_port()}", api_key=API_KEY, timeout=2)
    with pytest.raises(RuntimeError, match="unreachable"):
        r.preflight()


def test_atlas_expert_bare_ids_without_collection_is_error(server, atlas_env, monkeypatch):
    monkeypatch.delenv("ATLAS_EXPERT_COLLECTION", raising=False)
    _, url = server
    rec = AtlasHTTPRetriever("expert", url, api_key=API_KEY, timeout=5).retrieve(
        "q", expert_ids=["doc:obs-clock-primer", f"{mock_services.COLLECTION}/doc:syn01-timing-qc-2024"])
    assert rec.error is not None and "doc:obs-clock-primer" in rec.error
    assert "ATLAS_EXPERT_COLLECTION" in rec.error
    assert rec.ids == [f"{mock_services.COLLECTION}/doc:syn01-timing-qc-2024"]


def test_atlas_expert_bare_ids_mapped_by_env(server, atlas_env, monkeypatch):
    monkeypatch.setenv("ATLAS_EXPERT_COLLECTION", mock_services.COLLECTION)
    _, url = server
    rec = AtlasHTTPRetriever("expert", url, api_key=API_KEY, timeout=5).retrieve(
        "q", expert_ids=["doc:obs-clock-primer", "doc:syn01-timing-qc-2024"])
    assert rec.error is None, rec.error
    assert rec.ids == [f"{mock_services.COLLECTION}/doc:obs-clock-primer",
                       f"{mock_services.COLLECTION}/doc:syn01-timing-qc-2024"]
    assert rec.params["expert_collection"] == mock_services.COLLECTION


def test_atlas_expert_missing_chunk_is_error(server, atlas_env):
    _, url = server
    rec = AtlasHTTPRetriever("expert", url, api_key=API_KEY, timeout=5).retrieve(
        "q", expert_ids=[f"{mock_services.COLLECTION}/doc:obs-clock-primer",
                         f"{mock_services.COLLECTION}/doc:does-not-exist"])
    assert rec.error is not None and "doc:does-not-exist" in rec.error
    assert rec.ids == [f"{mock_services.COLLECTION}/doc:obs-clock-primer"]


def test_atlas_expert_batches_of_twelve(atlas_env):
    calls = []

    class _Resp:
        headers: dict = {}

        def __init__(self, body):
            self._b = json.dumps(body).encode()

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def transport(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        assert len(body["chunk_ids"]) <= 12
        return _Resp({"hits": [{"chunk_id": c, "collection_id": body["collection_id"], "text": ""}
                               for c in body["chunk_ids"]]})

    ids = [f"c1/x{i}" for i in range(15)] + ["c2/y0"]
    rec = AtlasHTTPRetriever("expert", "http://127.0.0.1:9", api_key="k", transport=transport).retrieve(
        "q", expert_ids=ids)
    assert rec.error is None and rec.ids == ids
    assert [(c["collection_id"], len(c["chunk_ids"])) for c in calls] == [("c1", 12), ("c1", 3), ("c2", 1)]


def test_atlas_graph_mode_records_method_weights_and_seed(atlas_env):
    sent = []

    class _Resp:
        headers: dict = {}

        def read(self):
            return json.dumps({"hits": [{"chunk_id": "a", "collection_id": "docs", "text": "t"}],
                               "neighbors": [{"collection_id": "n", "local_id": "1", "name": "N1", "depth": 1,
                                              "direction": "out", "predicate": "P"},
                                             {"collection_id": "n", "local_id": "2", "name": "N2", "depth": 1,
                                              "direction": "out", "predicate": "Q",
                                              "seed_collection_id": "docs", "seed_local_id": "a"}]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def transport(req, timeout):
        sent.append(json.loads(req.data))
        return _Resp()

    rec = AtlasHTTPRetriever("graph", "http://127.0.0.1:9", api_key="k", transport=transport,
                             graph_hops=1).retrieve("q", k=3)
    assert rec.retrieval_method == "atlas_context: hybrid seed hits + graph neighbours"
    assert rec.params["lexical_weight"] == 0.45 and rec.params["vector_weight"] == 0.55
    assert sent[0]["lexical_weight"] == 0.45 and sent[0]["graph_hops"] == 1
    assert [e["source"] for e in rec.graph_edges] == ["seed", "docs/a"]
    assert [n["id"] for n in rec.graph_nodes] == ["n/1", "n/2"]
    assert all(n["text"] is None for n in rec.graph_nodes)  # no invented text for neighbours
    assert rec.ids == ["docs/a"]
    assert rec.to_dict()["params"]["graph_hops"] == 1


def test_mock_server_chunks_limit(server):
    _, url = server
    body = json.dumps({"collection_id": "mock_docs", "chunk_ids": [f"x{i}" for i in range(13)]}).encode()
    req = urllib.request.Request(url + "/v1/chunks", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "X-API-Key": API_KEY})
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=5)
    assert ei.value.code == 422 and ei.value.headers["X-Repere-Synthetic"] == "1"


def test_mock_retrievals_of_fixture_cases_are_not_flagged(kb):
    """The runner checks every record per case: the synthetic corpus must pass in every mode."""
    qs, ans = _fixture_rows()
    for q, a in zip(qs, ans, strict=True):
        for mode in ("keyword", "vector", "graph", "expert"):
            rec = MockRetriever(mode, kb).retrieve(q["question"], k=4, expert_ids=a["expert_evidence_ids"])
            assert rec.error is None
            assert check_record_leakage(rec, questions=qs, answers=[a], case_id=q["id"]) == [], (q["id"], mode)


def test_type_prefixed_graph_ids_are_not_answer_keys():
    rec = _rec("clean", nodes=[{"id": "sensor:SYNTH-OBS-120", "type": "sensor"}],
               edges=[{"source": "epoch:SYN01-E2", "predicate": "USES_SENSOR", "target": "sensor:SYNTH-OBS-120"}])
    assert check_record_leakage(rec, questions=_QS, answers=_ANS, case_id="rca-syn-deployment-001") == []
    assert check_record_leakage(_rec('sensor = "SYNTH-OBS-120"'), questions=_QS, answers=_ANS,
                                case_id="rca-syn-deployment-001") == ["d1"]
