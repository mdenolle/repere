"""Retrieval for the RCA experiments: none, keyword, vector, graph, expert evidence.

Two backends implement the same :class:`Retriever` interface:

``atlas``  :class:`AtlasHTTPRetriever`, the real Atlas Graph-RAG API
           (``coszo-hub/Atlas`` ``src/graphrag_runtime/app/main.py``):
           keyword = ``POST /v1/search`` with ``lexical_weight=1, vector_weight=0``
           (Postgres full-text, ``ts_rank_cd``); vector = the same with
           ``lexical_weight=0, vector_weight=1`` (pgvector cosine over
           ``BAAI/bge-small-en-v1.5``); graph = ``POST /v1/context`` with
           ``graph_hops`` (hybrid hits are the items; their graph
           neighbours are recorded as nodes/edges without text);
           expert = ``POST /v1/chunks`` for the ids an expert selected.
``mock``   :class:`MockRetriever` over ``mock_corpus`` (SYNTHETIC): BM25,
           hashed bag-of-words cosine (not a learned embedding), and a
           breadth-first graph walk from entities named in the query.
           Every record it produces carries ``synthetic: true``.

Each call returns a :class:`RetrievalRecord` with what the brief asks to log:
the original question, the search query, ranked source ids with scores,
graph nodes and relationships used, text and figure ids, latency, and the
corpus / embedding / graph versions.

:func:`assert_no_eval_leakage` refuses a corpus that contains evaluation
questions, reference answers, rubrics or earlier outputs;
:func:`check_record_leakage` applies the same rules to one retrieval record
(items, graph nodes and edges), for a backend not under the harness's control.

Every retriever has ``preflight()`` (fail before a run starts) and ``identity``
(corpus / graph / embedding versions and the synthetic label). A failure never
yields a silently empty record: it is described in ``RetrievalRecord.error``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

MODES = ("none", "keyword", "vector", "graph", "expert")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_STOP = set(
    "a an the of and or to in on at for by with from is are was were be been which what when where "
    "how that this these those it its as into than then does do did has have had your you give "
    "using use attached file".split()
)


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip(".-_")
        if t and t not in _STOP:
            out.append(t)
    return out


@dataclass
class RetrievedItem:
    id: str
    kind: str  # document | figure | node
    title: str
    text: str
    rank: int
    score: float | None
    scores: dict[str, float | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalRecord:
    mode: str
    backend: str
    question: str
    search_query: str | None
    items: list[RetrievedItem] = field(default_factory=list)
    graph_nodes: list[dict[str, Any]] = field(default_factory=list)
    graph_edges: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    corpus_id: str | None = None
    corpus_version: str | None = None
    embedding_model: str | None = None
    graph_snapshot_id: str | None = None
    synthetic: bool = False
    error: str | None = None  # set on every failure (HTTP, unreachable, missing/unmappable expert ids)
    k: int | None = None
    retrieval_method: str | None = None  # what the backend actually did, in words
    params: dict[str, Any] = field(default_factory=dict)  # request settings (weights, hops, ...)
    leak_flags: list[str] = field(default_factory=list)  # ids flagged by check_record_leakage

    @property
    def ids(self) -> list[str]:
        return [it.id for it in self.items]

    @property
    def text_ids(self) -> list[str]:
        return [it.id for it in self.items if it.kind != "figure"]

    @property
    def figure_ids(self) -> list[str]:
        return [it.id for it in self.items if it.kind == "figure"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["retrieved_ids"] = self.ids
        d["retrieved_text_ids"] = self.text_ids
        d["retrieved_figure_ids"] = self.figure_ids
        return d

    def evidence_block(self, *, max_chars_per_item: int = 1200) -> str:
        """The numbered evidence text a model is shown (ids are what it must cite)."""
        if not self.items:
            return ""
        lines = ["Evidence (cite by id in square brackets):"]
        for it in self.items:
            text = it.text if len(it.text) <= max_chars_per_item else it.text[:max_chars_per_item] + " [...]"
            lines.append(f"[{it.id}] {it.title}\n{text}")
        if self.graph_edges:
            lines.append("Knowledge-graph relationships:")
            for e in self.graph_edges[:30]:
                lines.append(f"  {e['source']} --{e['predicate']}--> {e['target']}")
        return "\n\n".join(lines)


IDENTITY_KEYS = ("corpus_id", "corpus_version", "graph_snapshot_id", "embedding_model", "synthetic")


class Identity(dict):
    """The knowledge-base identity of a retriever (keys :data:`IDENTITY_KEYS`).

    A plain dict that can also be called: ``retriever.identity["corpus_id"]``,
    ``{**retriever.identity}`` and ``retriever.identity()`` all work, so callers
    written either way read the same values.
    """

    def __call__(self) -> dict[str, Any]:
        return dict(self)


class Retriever(Protocol):
    mode: str
    backend: str

    @property
    def identity(self) -> Identity: ...

    def preflight(self) -> None: ...

    def retrieve(self, question: str, *, k: int = 5, expert_ids: list[str] | None = None) -> RetrievalRecord: ...


class NoRetrieval:
    mode = "none"
    backend = "none"

    @property
    def identity(self) -> Identity:
        return Identity({k: (False if k == "synthetic" else None) for k in IDENTITY_KEYS})

    def preflight(self) -> None:
        """Nothing to check: no knowledge base is used."""

    def retrieve(self, question: str, *, k: int = 5, expert_ids: list[str] | None = None) -> RetrievalRecord:
        return RetrievalRecord(mode="none", backend="none", question=question, search_query=None, k=0,
                               retrieval_method="none")


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------


class EvalLeakageError(ValueError):
    """The knowledge base contains evaluation questions, answers or outputs."""


_SHINGLE = 8
_LONG_REF = 24  # any reference string this long is checked on its own
_MIN_VALUE_CHARS = 3  # shorter values (e.g. epoch ``2``) count only after their field-name stem
_MARKERS = ("rca.result", "rca.bench")


def _shingles(text: str, n: int = _SHINGLE) -> set[str]:
    toks = tokenize(text)
    return {" ".join(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def _with_thousands(s: str) -> str | None:
    sign, body = ("-", s[1:]) if s.startswith("-") else ("", s)
    whole, dot, frac = body.partition(".")
    if not whole.isdigit() or len(whole) < 4:
        return None
    return f"{sign}{int(whole):,}{dot}{frac}"


def _number_renderings(v: float | int, tol: dict[str, Any] | None) -> set[str]:
    """How a reference number may be written: repr, integer form, rounded to the
    tolerance, and the same with thousands separators."""
    f = float(v)
    out = {repr(v)}
    if f.is_integer():
        out.add(str(int(f)))
    allowed = None
    tol = tol or {}
    if tol.get("abs"):
        allowed = float(tol["abs"])
    elif tol.get("rel") and f:
        allowed = abs(f) * float(tol["rel"])
    if allowed and allowed > 0:
        out.add(f"{f:.{max(0, -math.floor(math.log10(allowed)))}f}")
    out |= {t for t in (_with_thousands(s) for s in list(out)) if t}
    return out


def _value_chars(v: Any) -> int:
    s = repr(v) if isinstance(v, (int, float)) else str(v)
    return len(s.lstrip("-").removesuffix(".0"))


def _value_pattern(v: Any, tol: dict[str, Any] | None) -> str | None:
    """Regex for a reference value at token boundaries (``None``: not checkable)."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        alts = sorted(_number_renderings(v, tol), key=len, reverse=True)
        # Not inside a longer number or an identifier such as SYNTH-OBS-120.
        return r"(?<![A-Za-z0-9.\-])(?<!\d,)(?:" + "|".join(map(re.escape, alts)) + r")(?![0-9])(?![.,][0-9])"
    if isinstance(v, str) and v.strip():
        return r"(?<![A-Za-z0-9])" + re.escape(v.strip()) + r"(?![A-Za-z0-9])"
    return None


def _is_decisive_number(v: Any) -> bool:
    """A computed numeric answer (0.042, 2.87, 750, 1500.0): not a small integer.

    Such values do not occur by chance in evidence, so one occurrence is a leak.
    Small integers (an epoch number, a channel count) are not decisive alone."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    f = float(v)
    return math.isfinite(f) and (not f.is_integer() or abs(f) >= 100)


def _stem_value_patterns(name: str, value_pat: str) -> tuple[str, str]:
    """A short value after the field-name stem in prose (``epoch 2``, ``epoch #2`` for
    ``epoch_number``; the stem is the name before its last ``_``), and the same stem
    followed by any other number (``epoch 3``), which marks a list of candidates."""
    stem = name.rsplit("_", 1)[0] if "_" in name else name
    head = (r"(?<![A-Za-z0-9_])" + r"[\s_]".join(map(re.escape, stem.split("_")))
            + r"\s*(?:#|no\.?|number)?\s*[:=]?\s*")
    return head + value_pat, head + r"(?!" + value_pat + r")\d"


@dataclass(frozen=True)
class _RefField:
    """How one reference field of a case is recognised in retrieved text."""

    name: str
    alone: re.Pattern[str]  # the value (short values: after the field-name stem)
    named: re.Pattern[str]  # the field name with its value, as in an answer key
    decisive: bool  # one occurrence of the value alone is a leak (computed number)
    rival: re.Pattern[str] | None = None  # short values: the stem with another value

    def seen_in(self, text: str) -> bool:
        """The value occurs, and (short values) the text does not list rival values,
        as a deployment log listing epochs 1, 2 and 3 legitimately does."""
        return bool(self.alone.search(text)) and not (self.rival and self.rival.search(text))


def _name_value_pattern(name: str, value_pat: str) -> str:
    """A field name followed by its value, as in an answer key (``n_missing: 750``).

    A colon must be followed by a space or a quote, so graph ids of the form
    ``sensor:SYNTH-OBS-120`` (type prefix, not an answer key) do not match."""
    sep_strict = r"""["']?\s*(?::\s+|:\s*["']|=)\s*["']?"""
    alts = [re.escape(name) + sep_strict]
    if "_" in name:  # machine keys are not prose: any short separator counts
        alts.append(re.escape(name) + r"""[\s"':=]{1,4}""")
        alts.append(re.escape(name.replace("_", " ")) + sep_strict)
    return r"(?<![A-Za-z0-9_])(?:" + "|".join(alts) + ")" + value_pat


@dataclass
class LeakageIndex:
    """Evaluation material compiled once, then matched against retrieved text.

    A text leaks when it (i) shares an 8-token shingle with an evaluation
    question, (ii) names an evaluation case or observation id, (iii) carries
    an ``rca.result``/``rca.bench`` marker, (iv) for a case's answer row,
    shows a reference field name together with its value, one computed
    numeric reference value (not a small integer: 0.042, 2.87, 750), or two
    or more distinct reference values of that case, or (v) contains any
    reference string of 24 characters or more. A short value such as epoch
    ``2`` counts toward the two only after its field-name stem (``epoch 2``),
    and not when the text also lists the stem with other values (``epoch 3``).
    One string value alone, or one small integer alone, is not a leak: an
    evidence document may legitimately name the sensor that was installed.
    """

    question_shingles: set[str]
    eval_ids: set[str]
    long_refs: list[str]
    per_case: dict[str, list[_RefField]]

    @classmethod
    def build(cls, questions: list[dict[str, Any]], answers: list[dict[str, Any]] | None = None,
              *, shingle: int = _SHINGLE) -> LeakageIndex:
        qsh: set[str] = set()
        ids: set[str] = set()
        for row in [*questions, *(answers or [])]:
            for key in ("id", "observation_id", "parent_id"):
                if row.get(key):
                    ids.add(str(row[key]))
        for q in questions:
            qsh |= _shingles(q.get("question", ""), shingle)
        longs: list[str] = []
        per_case: dict[str, list[_RefField]] = {}
        for a in answers or []:
            ref, tol = a.get("reference") or {}, a.get("tolerance") or {}
            fields = []
            for name, v in ref.items():
                if isinstance(v, str) and len(v) >= _LONG_REF:
                    longs.append(v.lower())
                vp = _value_pattern(v, tol.get(name))
                if vp is None:
                    continue
                alone, rival = vp, None
                if _value_chars(v) < _MIN_VALUE_CHARS:
                    alone, rival = _stem_value_patterns(name, vp)
                fields.append(_RefField(name, re.compile(alone, re.I), re.compile(_name_value_pattern(name, vp), re.I),
                                        _is_decisive_number(v), re.compile(rival, re.I) if rival else None))
            per_case[str(a.get("id"))] = fields
        return cls(qsh, ids, longs, per_case)

    def reasons(self, text: str, *, case_id: str | None = None, shingle: int = _SHINGLE) -> list[str]:
        """Why ``text`` leaks (empty: it does not). ``case_id`` limits rule (iv) to that case."""
        low = text.lower()
        out = []
        if self.question_shingles & _shingles(text, shingle):
            out.append("shares text with an evaluation question")
        if any(s in low for s in self.long_refs):
            out.append("contains a reference answer")
        if any(i in text for i in self.eval_ids) or any(m in low for m in _MARKERS):
            out.append("contains an evaluation id or harness output")
        cases = [case_id] if case_id is not None else list(self.per_case)
        for cid in cases:
            fields = self.per_case.get(str(cid), [])
            named = [f.name for f in fields if f.named.search(text)]
            seen = {f.name for f in fields if f.seen_in(text)}
            decisive = [f.name for f in fields if f.decisive and f.name in seen]
            if named or decisive or len(seen) >= 2:
                what = (f"field {named[0]} with its value" if named
                        else f"computed value of {decisive[0]}" if decisive else f"values of {sorted(seen)}")
                out.append(f"contains a reference answer ({what}, case {cid})")
                break
        return out


def _item_texts(rec: RetrievalRecord) -> list[tuple[str, str]]:
    """(id, text) for every piece of a record the model is shown."""
    out = [(it.id, f"{it.title}\n{it.text}") for it in rec.items]
    for n in rec.graph_nodes:
        out.append((str(n.get("id")), " ".join(str(n.get(k) or "") for k in ("id", "name", "label"))))
    for e in rec.graph_edges:
        eid = f"{e.get('source')}--{e.get('predicate')}-->{e.get('target')}"
        out.append((eid, f"{e.get('source')} {e.get('predicate')} {e.get('target')} {e.get('text') or ''}"))
    return out


def check_record_leakage(rec: RetrievalRecord, *, questions: list[dict[str, Any]],
                         answers: list[dict[str, Any]], case_id: str | None = None,
                         index: LeakageIndex | None = None) -> list[str]:
    """Ids of the retrieved items, graph nodes and edges whose text leaks evaluation material.

    Edges are named ``source--PREDICATE-->target``. The result is also stored in
    ``rec.leak_flags``. Pass a prebuilt ``index`` to avoid recompiling per call.
    """
    idx = index or LeakageIndex.build(questions, answers)
    flags = []
    for iid, text in _item_texts(rec):
        if idx.reasons(text, case_id=case_id) and iid not in flags:
            flags.append(iid)
    rec.leak_flags = flags
    return flags


def assert_no_eval_leakage(
    documents: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]] | None = None,
    *,
    nodes: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    shingle: int = _SHINGLE,
) -> None:
    """Refuse a corpus that indexes evaluation material (rules: :class:`LeakageIndex`).

    Documents (title and text), graph node labels and edge text are scanned;
    rule (iv) is checked against every case's answer row.
    """
    idx = LeakageIndex.build(questions, answers, shingle=shingle)
    pieces = [(d.get("id"), f"{d.get('title', '')}\n{d.get('text', '')}") for d in documents]
    pieces += [(n.get("id"), " ".join(str(n.get(k) or "") for k in ("id", "name", "label"))) for n in nodes or []]
    pieces += [(f"{e.get('source')}--{e.get('predicate')}-->{e.get('target')}",
                f"{e.get('source')} {e.get('predicate')} {e.get('target')}") for e in edges or []]
    problems = [f"{pid}: {r}" for pid, text in pieces for r in idx.reasons(text, shingle=shingle)]
    if problems:
        raise EvalLeakageError("knowledge base leaks evaluation material:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Mock backend (synthetic)
# ---------------------------------------------------------------------------


class MockKnowledgeBase:
    """In-process index over the synthetic corpus: BM25, hashed vectors, typed graph."""

    DIM = 256

    def __init__(self, corpus: dict[str, Any] | None = None):
        if corpus is None:
            from .mock_corpus import corpus as _c

            corpus = _c()
        self.corpus = corpus
        self.docs = {d["id"]: d for d in corpus["documents"]}
        self.nodes = {n["id"]: n for n in corpus["nodes"]}
        self.edges = corpus["edges"]
        self._tok = {i: tokenize(f"{d['title']} {d['text']}") for i, d in self.docs.items()}
        self._df = Counter(t for toks in self._tok.values() for t in set(toks))
        self._avgdl = sum(len(t) for t in self._tok.values()) / max(1, len(self._tok))
        self._vec = {i: self._embed(f"{d['title']} {d['text']}") for i, d in self.docs.items()}
        self._adj: dict[str, list[tuple[str, str, str]]] = {}
        for e in self.edges:
            self._adj.setdefault(e["source"], []).append((e["predicate"], e["target"], "out"))
            self._adj.setdefault(e["target"], []).append((e["predicate"], e["source"], "in"))

    @property
    def identity(self) -> dict[str, Any]:
        c = self.corpus
        return {k: c.get(k) for k in ("corpus_id", "corpus_version", "embedding_model", "graph_snapshot_id")}

    def bm25(self, query: str, k: int, k1: float = 1.2, b: float = 0.75) -> list[tuple[str, float]]:
        q = tokenize(query)
        n = len(self.docs)
        scores = {}
        for i, toks in self._tok.items():
            tf = Counter(toks)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / self._avgdl))
            if s > 0:
                scores[i] = s
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        toks = tokenize(text)
        grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]
        for g in grams:
            h = int.from_bytes(hashlib.sha256(g.encode()).digest()[:4], "big")
            v[h % self.DIM] += 1.0 if (h >> 31) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def vector(self, query: str, k: int) -> list[tuple[str, float]]:
        q = self._embed(query)
        sims = {i: sum(a * b for a, b in zip(q, v, strict=True)) for i, v in self._vec.items()}
        return sorted(sims.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    def seeds(self, query: str) -> list[str]:
        """Graph nodes named in the query (station codes, sensor codes, concept labels)."""
        low = query.lower()
        out = []
        for nid, n in self.nodes.items():
            if n["type"] in ("document", "figure", "epoch"):
                continue
            label = n["label"].lower()
            short = label.split(".")[-1]
            if label in low or (n["type"] == "station" and re.search(rf"\b{re.escape(short)}\b", low)):
                out.append(nid)
        for word, concept in (("drift", "concept:clock-drift"), ("clock", "concept:clock-drift"),
                              ("missing", "concept:data-gap"), ("gap", "concept:data-gap"),
                              ("calibration", "concept:calibration"),
                              ("amplitude response", "concept:calibration")):
            if word in low and concept not in out:
                out.append(concept)
        return out

    def graph(self, query: str, k: int, hops: int = 2) -> tuple[list[tuple[str, float]], list, list]:
        seeds = self.seeds(query)
        depth = {s: 0 for s in seeds}
        edges_used = []
        dq = deque(seeds)
        while dq:
            u = dq.popleft()
            if depth[u] >= hops:
                continue
            for pred, v, direction in self._adj.get(u, []):
                src, dst = (u, v) if direction == "out" else (v, u)
                edges_used.append({"source": src, "predicate": pred, "target": dst})
                if v not in depth:
                    depth[v] = depth[u] + 1
                    dq.append(v)
        # The graph restricts the candidates to documents reachable from entities in
        # the query; within them, lexical relevance ranks, with a bonus for proximity.
        lex = dict(self.bm25(query, len(self.docs)))
        top = max(lex.values(), default=0.0) or 1.0
        docs = [(n, depth[n]) for n in depth if n in self.docs]
        scored = sorted(((d, lex.get(d, 0.0) / top + 0.5 / (1 + h)) for d, h in docs),
                        key=lambda x: (-x[1], x[0]))[:k]
        nodes = [{"id": n, "type": self.nodes.get(n, {}).get("type"), "depth": d} for n, d in depth.items()]
        uniq = {json.dumps(e, sort_keys=True): e for e in edges_used}
        return scored, nodes, list(uniq.values())


class MockRetriever:
    backend = "mock"

    def __init__(self, mode: str, kb: MockKnowledgeBase | None = None, *, graph_hops: int = 2):
        if mode not in MODES or mode == "none":
            raise ValueError(f"mock retriever mode must be one of {MODES[1:]}")
        self.mode = mode
        self.kb = kb or MockKnowledgeBase()
        self.graph_hops = graph_hops

    _METHOD = {"keyword": "mock BM25 (k1 1.2, b 0.75)", "vector": "mock hashed bag-of-words cosine",
               "graph": "mock graph walk from query entities; reachable documents ranked by BM25 + proximity",
               "expert": "expert-selected ids"}

    @property
    def identity(self) -> Identity:
        return Identity({**self.kb.identity, "synthetic": True})

    def preflight(self) -> None:
        """Nothing to check: the synthetic index is in process."""

    def _item(self, doc_id: str, rank: int, score: float | None, scores: dict[str, Any]) -> RetrievedItem:
        d = self.kb.docs[doc_id]
        return RetrievedItem(doc_id, d["kind"], d["title"], d["text"], rank, score, scores,
                             {"date": d.get("date"), "synthetic": True})

    def retrieve(self, question: str, *, k: int = 5, expert_ids: list[str] | None = None) -> RetrievalRecord:
        t0 = time.perf_counter()
        rec = RetrievalRecord(mode=self.mode, backend="mock", question=question, search_query=question,
                              k=k, retrieval_method=self._METHOD[self.mode], **self.identity)
        if self.mode == "graph":
            rec.params = {"graph_hops": self.graph_hops}
        if self.mode == "keyword":
            hits = self.kb.bm25(question, k)
            rec.items = [self._item(i, r, s, {"bm25": s}) for r, (i, s) in enumerate(hits, 1)]
        elif self.mode == "vector":
            hits = self.kb.vector(question, k)
            rec.items = [self._item(i, r, s, {"cosine": s}) for r, (i, s) in enumerate(hits, 1)]
        elif self.mode == "graph":
            hits, nodes, edges = self.kb.graph(question, k, self.graph_hops)
            rec.items = [self._item(i, r, s, {"graph": s}) for r, (i, s) in enumerate(hits, 1)]
            rec.graph_nodes, rec.graph_edges = nodes, edges
        elif self.mode == "expert":
            rec.search_query = None
            ids = [i for i in (expert_ids or []) if i in self.kb.docs]
            missing = [i for i in (expert_ids or []) if i not in self.kb.docs]
            rec.items = [self._item(i, r, None, {}) for r, i in enumerate(ids, 1)]
            if missing:
                rec.error = f"expert evidence ids not in corpus: {missing}"
        rec.latency_s = time.perf_counter() - t0
        return rec


# ---------------------------------------------------------------------------
# Atlas Graph-RAG HTTP backend
# ---------------------------------------------------------------------------


class AtlasHTTPRetriever:
    """Client for the Atlas Graph-RAG API. Auth header ``X-API-Key`` from ``ATLAS_API_KEY``.

    Versions: Atlas's ``/health`` returns only ``{"status": "ok"}`` and its
    ``build_id`` is not exposed over HTTP, so the corpus and graph versions come
    from ``ATLAS_BUILD_ID`` / ``ATLAS_GRAPH_SNAPSHOT_ID`` (the build id is in
    Atlas's ``graphrag.active_corpus`` / ``graphrag.corpus_builds`` tables, also
    returned by the SQL function ``graphrag_api.runtime_health()``). A run
    without them is recorded with ``corpus_version: null``, unless ``/health``
    (seen by :meth:`preflight`) reports versions, as the synthetic mock does.

    ``identity["synthetic"]`` becomes true once ``/health`` says ``synthetic:
    true`` or any response carries ``X-Repere-Synthetic: 1`` (the mock server).

    Expert mode needs ``<collection>/<chunk_id>`` ids. Bare ids are mapped to
    ``{ATLAS_EXPERT_COLLECTION}/{id}`` when that variable (or ``expert_collection=``)
    is set; otherwise they are reported in ``rec.error``. Ids are fetched per
    collection in batches of at most 12 (Atlas's ``/v1/chunks`` limit), and any
    id not returned is reported in ``rec.error``.

    Graph mode is ``POST /v1/context``: the items are the hybrid search hits
    (seeds) and the graph neighbours are recorded as ``graph_nodes`` /
    ``graph_edges`` without text, so its retrieval metrics measure the seed hits
    (see ``retrieval_method``). Atlas's ``Neighbor`` does not name its seed, so
    the edge source is ``"seed"`` unless the response names it.
    """

    backend = "atlas"
    GRAPH_LEXICAL_WEIGHT = 0.45  # Atlas's SearchRequest defaults, sent explicitly and recorded
    GRAPH_VECTOR_WEIGHT = 0.55
    CHUNKS_PER_REQUEST = 12
    GRAPH_METHOD = "atlas_context: hybrid seed hits + graph neighbours"

    def __init__(self, mode: str, base_url: str, *, api_key: str | None = None, timeout: float = 30.0,
                 graph_hops: int = 2, collection_ids: list[str] | None = None, transport=None,
                 expert_collection: str | None = None):
        if mode not in MODES or mode == "none":
            raise ValueError(f"atlas retriever mode must be one of {MODES[1:]}")
        self.mode = mode
        self.base_url = base_url.rstrip("/")
        self._key = api_key if api_key is not None else os.environ.get("ATLAS_API_KEY")
        self.timeout = timeout
        self.graph_hops = graph_hops
        self.collection_ids = collection_ids or []
        self.expert_collection = expert_collection or os.environ.get("ATLAS_EXPERT_COLLECTION") or None
        self._transport = transport or urllib.request.urlopen
        self._synthetic = False
        self._health: dict[str, Any] = {}

    @property
    def identity(self) -> Identity:
        h = self._health
        build = os.environ.get("ATLAS_BUILD_ID")
        return Identity({
            "corpus_id": os.environ.get("ATLAS_CORPUS_ID") or h.get("corpus_id") or "atlas-graphrag",
            "corpus_version": build or h.get("corpus_version") or h.get("build_id"),
            "graph_snapshot_id": os.environ.get("ATLAS_GRAPH_SNAPSHOT_ID") or build or h.get("graph_snapshot_id"),
            "embedding_model": os.environ.get("ATLAS_EMBEDDING_MODEL") or h.get("embedding_model")
            or "BAAI/bge-small-en-v1.5",
            "synthetic": self._synthetic,
        })

    def _note_synthetic(self, headers: Any, body: Any) -> None:
        if headers is not None and str(headers.get("X-Repere-Synthetic", "")).strip() in ("1", "true"):
            self._synthetic = True
        if isinstance(body, dict) and body.get("synthetic") is True:
            self._synthetic = True

    def _request(self, path: str, body: dict[str, Any] | None) -> Any:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if self._key and body is not None:
            headers["X-API-Key"] = self._key
        req = urllib.request.Request(self.base_url + path, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     method="POST" if body is not None else "GET")
        try:
            with self._transport(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
                self._note_synthetic(getattr(r, "headers", None), data)
                return data
        except urllib.error.HTTPError as exc:
            self._note_synthetic(getattr(exc, "headers", None), None)
            raise RuntimeError(f"Atlas {path}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"Atlas {path}: unreachable ({getattr(exc, 'reason', exc)})") from exc
        except ValueError as exc:
            raise RuntimeError(f"Atlas {path}: response is not JSON") from exc

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request(path, body)

    def preflight(self) -> None:
        """Fail before a run starts: ``GET /health``, then one authenticated tiny search.

        Raises ``RuntimeError`` (never echoing the key) when Atlas is unreachable,
        unhealthy, or refuses the key.
        """
        try:
            health = self._request("/health", None)
        except RuntimeError as exc:
            raise RuntimeError(f"Atlas preflight failed: {exc}") from None
        self._health = health if isinstance(health, dict) else {}
        try:
            self._post("/v1/search", {"query": "preflight check", "limit": 1})
        except RuntimeError as exc:
            hint = " (check ATLAS_API_KEY)" if "HTTP 401" in str(exc) or "HTTP 403" in str(exc) else ""
            raise RuntimeError(f"Atlas preflight failed: {exc}{hint}") from None

    @staticmethod
    def _hit_item(h: dict[str, Any], rank: int) -> RetrievedItem:
        coll = h.get("collection_id", "")
        kind = "figure" if "figure" in coll else "document"
        return RetrievedItem(
            id=f"{coll}/{h['chunk_id']}" if coll else h["chunk_id"],
            kind=kind,
            title=h.get("title", ""),
            text=h.get("text", ""),
            rank=rank,
            score=h.get("score"),
            scores={"hybrid": h.get("score"), "lexical": h.get("lexical_score"), "vector": h.get("vector_score")},
            metadata={"citations": h.get("citations"), **(h.get("metadata") or {})},
        )

    def _expert_hits(self, rec: RetrievalRecord, expert_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch the expert's ids in their order; record unmappable and missing ids in ``rec.error``."""
        problems: list[str] = []
        wanted: list[tuple[str, str]] = []
        unmappable = []
        for eid in expert_ids:
            coll, sep, chunk = eid.partition("/")
            if not sep and self.expert_collection:
                coll, chunk = self.expert_collection, eid
            elif not sep or not coll or not chunk:
                unmappable.append(eid)
                continue
            wanted.append((coll, chunk))
        if unmappable:
            problems.append(f"expert ids without a collection (set ATLAS_EXPERT_COLLECTION): {unmappable}")
        rec.params = {"expert_collection": self.expert_collection, "requested": [f"{c}/{i}" for c, i in wanted]}
        by_coll: dict[str, list[str]] = {}
        for coll, chunk in wanted:
            by_coll.setdefault(coll, []).append(chunk)
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for coll, chunks in by_coll.items():
            for i in range(0, len(chunks), self.CHUNKS_PER_REQUEST):
                batch = chunks[i : i + self.CHUNKS_PER_REQUEST]
                data = self._post("/v1/chunks", {"collection_id": coll, "chunk_ids": batch})
                for h in data.get("hits", []) if isinstance(data, dict) else data:
                    if h.get("chunk_id") in batch:
                        found.setdefault((coll, h["chunk_id"]), h)
        missing = [f"{c}/{i}" for c, i in wanted if (c, i) not in found]
        if missing:
            problems.append(f"expert ids not returned by /v1/chunks: {missing}")
        if problems:
            rec.error = "; ".join(problems)
        return [found[w] for w in wanted if w in found]

    def retrieve(self, question: str, *, k: int = 5, expert_ids: list[str] | None = None) -> RetrievalRecord:
        t0 = time.perf_counter()
        rec = RetrievalRecord(mode=self.mode, backend="atlas", question=question, search_query=question[:1000],
                              k=k, **self.identity)
        try:
            if self.mode in ("keyword", "vector"):
                lw, vw = (1.0, 0.0) if self.mode == "keyword" else (0.0, 1.0)
                rec.params = {"limit": k, "lexical_weight": lw, "vector_weight": vw,
                              "collection_ids": self.collection_ids}
                rec.retrieval_method = f"atlas_search: lexical_weight={lw}, vector_weight={vw}"
                data = self._post("/v1/search", {"query": question[:1000], **rec.params})
                rec.items = [self._hit_item(h, r) for r, h in enumerate(data.get("hits", []), 1)]
            elif self.mode == "graph":
                rec.params = {"limit": k, "lexical_weight": self.GRAPH_LEXICAL_WEIGHT,
                              "vector_weight": self.GRAPH_VECTOR_WEIGHT, "graph_hops": self.graph_hops,
                              "tool_limit": 0, "collection_ids": self.collection_ids}
                rec.retrieval_method = self.GRAPH_METHOD
                data = self._post("/v1/context", {"query": question[:1000], **rec.params})
                rec.items = [self._hit_item(h, r) for r, h in enumerate(data.get("hits", []), 1)]
                for nb in data.get("neighbors", []):
                    nid = f"{nb.get('collection_id')}/{nb.get('local_id')}"
                    seed = nb.get("seed_id") or (f"{nb['seed_collection_id']}/{nb['seed_local_id']}"
                                                 if nb.get("seed_collection_id") and nb.get("seed_local_id")
                                                 else "seed")
                    rec.graph_nodes.append({"id": nid, "name": nb.get("name"), "depth": nb.get("depth"),
                                            "role": "neighbor", "text": None})
                    rec.graph_edges.append({"source": seed, "predicate": nb.get("predicate"), "target": nid,
                                            "direction": nb.get("direction"), "depth": nb.get("depth")})
            elif self.mode == "expert":
                rec.search_query = None
                rec.retrieval_method = "atlas_chunks: expert-selected ids"
                rec.items = [self._hit_item(h, r) for r, h in enumerate(self._expert_hits(rec, expert_ids or []), 1)]
        except RuntimeError as exc:
            rec.error = f"{rec.error}; {exc}" if rec.error else str(exc)
            rec.items = []
        rec.synthetic = self._synthetic
        rec.latency_s = time.perf_counter() - t0
        return rec


def make_retriever(mode: str, *, backend: str = "mock", atlas_url: str | None = None, **kw: Any) -> Any:
    if mode == "none":
        return NoRetrieval()
    if backend == "mock":
        return MockRetriever(mode, **kw)
    if backend == "atlas":
        url = atlas_url or os.environ.get("ATLAS_API_URL")
        if not url:
            raise ValueError("backend=atlas needs ATLAS_API_URL (or atlas_url=)")
        return AtlasHTTPRetriever(mode, url, **kw)
    raise ValueError(f"unknown retrieval backend {backend!r}")


__all__ = [
    "AtlasHTTPRetriever",
    "EvalLeakageError",
    "IDENTITY_KEYS",
    "Identity",
    "LeakageIndex",
    "MODES",
    "MockKnowledgeBase",
    "MockRetriever",
    "NoRetrieval",
    "RetrievalRecord",
    "RetrievedItem",
    "assert_no_eval_leakage",
    "check_record_leakage",
    "make_retriever",
    "tokenize",
]
