"""Separated metrics for one RCA benchmark response.

The brief asks to keep these apart, because a condition can move one without
the others (retrieval can find the right document while the model misreads
it; a model can be right while citing nothing):

=========================  ===================================================  ==================
metric                     definition                                           undefined (None)
=========================  ===================================================  ==================
retrieval_recall           |gold ∩ retrieved| / |gold|                          E0; no gold ids
retrieval_precision        |gold ∩ retrieved| / |retrieved|                     E0; nothing retrieved
retrieval_mrr              1 / rank of the first gold item                      E0
answer_accuracy            mean over answer fields of within-tolerance          abstention cases
numerical_accuracy         the same, numeric/integer/datetime fields only       no numeric field
citation_validity          cited ids that were shown / cited ids                nothing cited
citation_support           cited ids that are gold evidence / cited ids         nothing cited
fabricated_citations       cited ids that were never shown (count)              —
abstention_correct         abstained iff the case requires it                   —
tool_selection             |expected ∩ called| / |expected|                     no tools offered or expected
tool_execution             calls without error / calls                          no calls
well_formed                a parseable final JSON answer (or abstention)        —
task_success               well formed and scientific_score == 1                —
scientific_score           abstention cases: abstention_correct;                —
                           otherwise answer_accuracy (0 when it abstained)
=========================  ===================================================  ==================

Ids are compared in a canonical 'collection/chunk' form: two ids match when
they are equal, or when one names no collection and the chunk ids are equal.

E4 shows the expert's own selection, so its retrieval metrics describe the
expert set, not a retriever; the runner reports them but the protocol does
not compare them with E1-E3.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

NUMERIC_TYPES = {"number", "integer", "datetime"}
_BRACKET_ID = re.compile(r"\[([A-Za-z0-9_.:/-]+)\]")
# Bracketed tokens that are ISO times, not ids: [2021-03-04T05:06:07Z], [2021-03-04T05:06:07-08:00], [00:04:00].
_TIME_LIKE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}[Tt_])?\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[Zz]|-\d{2}:?\d{2})?"
)
_UTC_SUFFIX = re.compile(r"\s*UTC$", re.IGNORECASE)
# Thousands separators between digit groups: "1,500", "1 500" (thin / narrow no-break space), "1_500".
_THOUSANDS = re.compile(r"(?<=\d)[,\u2009\u202f_](?=\d{3}(?!\d))")
_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
# A string reference token may not run on into a letter, digit, '-' or a decimal part ('.5').
_TOKEN_BEFORE = r"(?<![A-Za-z0-9-])"
_TOKEN_AFTER = r"(?![A-Za-z0-9-]|\.\d)"


def parse_answer(text: str) -> dict[str, Any] | None:
    """The last JSON object in the text that has an ``answer`` or ``abstain`` key.

    Decodes forward from every ``{`` with a real JSON decoder, so braces inside
    string values do not matter. After a qualifying object is decoded the scan
    resumes at its end, so an object nested inside it never replaces it.
    """
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    best: dict[str, Any] | None = None
    i = t.find("{")
    while i != -1:
        nxt = i + 1
        try:
            obj, end = dec.raw_decode(t, i)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and ("answer" in obj or "abstain" in obj):
            best = obj
            nxt = end
        i = t.find("{", nxt)
    return best


def _norm_id(x: str) -> str:
    """Canonical id: 'collection/chunk' when a collection is given, else the bare chunk id."""
    s = str(x).strip().strip("[]").strip()
    if "/" not in s:
        return s
    coll, chunk = s.rsplit("/", 1)
    coll = coll.strip("/")
    return f"{coll}/{chunk}" if coll else chunk


def _split_id(x: str) -> tuple[str | None, str]:
    n = _norm_id(x)
    if "/" in n:
        coll, chunk = n.rsplit("/", 1)
        return coll, chunk
    return None, n


def _id_match(a: str, b: str) -> bool:
    """Equal canonical ids, or equal chunk ids when one side names no collection."""
    (ca, ka), (cb, kb) = _split_id(a), _split_id(b)
    if ka != kb:
        return False
    return ca is None or cb is None or ca == cb


def _in_ids(x: str, ids: set[str]) -> bool:
    return x in ids or any(_id_match(x, y) for y in ids)


def _is_bracket_citation(token: str) -> bool:
    """A bracketed token is a citation only if it looks like an id ("doc:x", "coll/x"), not a time."""
    return (":" in token or "/" in token) and _TIME_LIKE.fullmatch(token) is None


def _to_time(v: Any) -> datetime | None:
    """An ISO-8601 time in UTC. A time without a zone (or with a 'UTC' suffix) is UTC, never host-local."""
    s = _UTC_SUFFIX.sub("", str(v).strip())
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _num(v: Any) -> float | None:
    """First number in the value; understands thousands separators, U+2212 minus and 4.2e-2."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = _THOUSANDS.sub("", str(v).replace("\u2212", "-"))
    m = _NUMBER.search(s)
    return float(m.group(0)) if m else None


def _has_token(token: Any, text: str) -> bool:
    pat = _TOKEN_BEFORE + re.escape(str(token).lower()) + _TOKEN_AFTER
    return re.search(pat, text) is not None


def compare_field(ftype: str, ref: Any, got: Any, tol: dict[str, Any]) -> dict[str, Any]:
    """One answer field against its reference: {ok, got, ref, error?}."""
    out: dict[str, Any] = {"ref": ref, "got": got, "type": ftype}
    if got is None or got == "":
        out["ok"] = False
        out["why"] = "missing"
        return out
    if ftype in ("number", "integer"):
        g = _num(got)
        if g is None:
            out.update(ok=False, why="not a number")
            return out
        err = abs(g - float(ref))
        allowed = max(float(tol.get("abs", 0.0)), float(tol.get("rel", 0.0)) * abs(float(ref)))
        out.update(ok=err <= allowed + 1e-12, abs_error=err,
                   rel_error=err / abs(float(ref)) if float(ref) else None, tolerance=allowed)
        return out
    if ftype == "datetime":
        g, r = _to_time(got), _to_time(ref)
        if g is None or r is None:
            out.update(ok=False, why="not an ISO-8601 time")
            return out
        err = abs((g - r).total_seconds())
        allowed = float(tol.get("abs_seconds", 0.0))
        out.update(ok=err <= allowed + 1e-9, abs_error=err, tolerance=allowed)
        return out
    # strings: the reference token must appear as a whole token (case-insensitive), and no
    # listed distractor (another candidate, e.g. a sensor code of the same station) may appear.
    text = str(got).lower()
    found = _has_token(ref, text)
    distractors = [d for d in (tol.get("distractors") or [])
                   if str(d).strip() and str(d).lower() != str(ref).lower()]
    hit = sorted({str(d) for d in distractors if _has_token(d, text)})
    out["ok"] = found and not hit
    if hit:
        out["distractors_found"] = hit
        out["why"] = "distractor named"
    return out


def retrieval_metrics(gold: list[str], retrieved: list[str]) -> dict[str, float | None]:
    """Recall, precision and MRR; ids match by collection/chunk (see ``_id_match``)."""
    g = {_norm_id(x) for x in gold}
    r = [_norm_id(x) for x in retrieved]
    if not g:
        return {"retrieval_recall": None, "retrieval_precision": None, "retrieval_mrr": None}
    hits = {x for x in r if _in_ids(x, g)}
    gold_found = [x for x in g if _in_ids(x, hits)]
    mrr = next((1.0 / i for i, x in enumerate(r, 1) if x in hits), 0.0)
    return {"retrieval_recall": len(gold_found) / len(g),
            "retrieval_precision": (len(hits) / len(r)) if r else None,
            "retrieval_mrr": mrr if r else 0.0}


def score_response(
    question: dict[str, Any],
    reference: dict[str, Any],
    completion: str,
    *,
    retrieved_ids: list[str] | None,
    condition_retrieval: str,
    tools_offered: bool,
    tool_calls: list[dict[str, Any]] | None = None,
    error: str | None = None,
    stop_reason: str | None = None,
    limit_type: str | None = None,
) -> dict[str, Any]:
    """All metrics for one response.

    ``limit_type`` names an Inspect limit that ended the sample (e.g. "message",
    "token"); the failure reason is then ``budget_exhausted:<limit_type>`` and the
    scorer's own reason is kept in ``scorer_failure_reason``.
    """
    parsed = parse_answer(completion)
    fields = (question.get("answer_format") or {}).get("fields") or {}
    should_abstain = bool(reference.get("should_abstain"))
    abstained = bool(parsed and (parsed.get("abstain") is True))
    answer = (parsed or {}).get("answer") or {}
    if not isinstance(answer, dict):
        answer = {}

    m: dict[str, Any] = {"parsed": parsed is not None, "abstained": abstained, "should_abstain": should_abstain}
    per_field: dict[str, Any] = {}
    if not should_abstain:
        for name, spec in fields.items():
            if name in (reference.get("reference") or {}):
                per_field[name] = compare_field(spec.get("type", "string"), reference["reference"][name],
                                                answer.get(name), _field_tolerance(reference, name))
    m["per_field"] = per_field
    m["answer_accuracy"] = (sum(f["ok"] for f in per_field.values()) / len(per_field)
                            if per_field and not should_abstain else None)
    numeric = [f for f in per_field.values() if f["type"] in NUMERIC_TYPES]
    m["numerical_accuracy"] = (sum(f["ok"] for f in numeric) / len(numeric)) if numeric else None
    m["abstention_correct"] = abstained == should_abstain
    m["false_abstention"] = abstained and not should_abstain
    m["missed_abstention"] = should_abstain and not abstained

    complete_fields = all(answer.get(k) not in (None, "") for k in fields)
    m["well_formed"] = bool(parsed) and (abstained or complete_fields) and not error
    if should_abstain:
        m["scientific_score"] = 1.0 if abstained else 0.0
    else:
        m["scientific_score"] = 0.0 if (abstained or not parsed) else (m["answer_accuracy"] or 0.0)
    m["task_success"] = bool(m["well_formed"] and m["scientific_score"] == 1.0)
    conf = (parsed or {}).get("confidence")
    m["confidence"] = float(conf) if isinstance(conf, (int, float)) and 0 <= conf <= 1 else None

    listed = (parsed or {}).get("citations")
    cited_raw = [c for c in listed if isinstance(c, str) and c.strip()] if isinstance(listed, list) else []
    # Bracketed mentions in prose count only when they look like ids ("doc:x", "coll/x"), not "[1]".
    cited_raw += [c for c in _BRACKET_ID.findall(completion or "") if _is_bracket_citation(c)]
    cited = sorted({_norm_id(c) for c in cited_raw})
    shown = {_norm_id(x) for x in (retrieved_ids or [])}
    gold = {_norm_id(x) for x in reference.get("gold_evidence_ids") or []}
    m["cited_ids"] = cited
    m["fabricated_citations"] = len([c for c in cited if not _in_ids(c, shown)])
    m["citation_validity"] = (sum(_in_ids(c, shown) for c in cited) / len(cited)) if cited else None
    m["citation_support"] = (sum(_in_ids(c, gold) for c in cited) / len(cited)) if cited else None

    if condition_retrieval == "none":
        m.update({"retrieval_recall": None, "retrieval_precision": None, "retrieval_mrr": None})
    else:
        m.update(retrieval_metrics(sorted(gold), list(retrieved_ids or [])))

    calls = tool_calls or []
    called = {c["function"] for c in calls}
    expected = set(reference.get("expected_tools") or [])
    m["n_tool_calls"] = len(calls)
    m["n_tool_errors"] = sum(1 for c in calls if c.get("error"))
    m["tool_selection"] = (len(expected & called) / len(expected)) if (tools_offered and expected) else None
    m["tool_execution"] = (1 - m["n_tool_errors"] / len(calls)) if calls else None
    m["stop_reason"] = stop_reason
    m["limit_type"] = limit_type
    m["scorer_failure_reason"] = failure_reason(m, error)
    m["failure_reason"] = failure_reason(m, error, limit_type=limit_type)
    return m


def _field_tolerance(reference: dict[str, Any], name: str) -> dict[str, Any]:
    """The field's tolerance, with distractors from a top-level ``distractors: {field: [...]}`` merged in."""
    tol = dict((reference.get("tolerance") or {}).get(name) or {})
    extra = (reference.get("distractors") or {}).get(name) or []
    if extra:
        tol["distractors"] = list(tol.get("distractors") or []) + list(extra)
    return tol


def failure_reason(m: dict[str, Any], error: str | None, *, limit_type: str | None = None) -> str | None:
    """Why the response failed, in priority order; None on success.

    An error comes first; then an exhausted budget (``limit_type`` set), which
    explains a missing or truncated final answer better than the format does.
    """
    if error:
        return f"error: {error[:200]}"
    if limit_type:
        return f"budget_exhausted:{limit_type}"
    if not m["parsed"]:
        # Ran out of output budget before the final JSON: a budget failure, not a format failure.
        return "truncated_max_tokens" if m.get("stop_reason") == "max_tokens" else "unparseable_answer"
    if m["missed_abstention"]:
        return "missed_abstention"
    if m["false_abstention"]:
        return "false_abstention"
    if not m["well_formed"]:
        return "missing_fields"
    wrong = [k for k, f in m["per_field"].items() if not f["ok"]]
    if wrong:
        return "wrong_value: " + ",".join(sorted(wrong))
    return None


__all__ = ["compare_field", "failure_reason", "parse_answer", "retrieval_metrics", "score_response"]
