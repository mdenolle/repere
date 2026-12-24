#!/usr/bin/env python3
"""Validate an RCA benchmark dataset directory. Standard library only.

    python validate.py [DATASET_DIR]        # default: the directory of this file

Checks: required files exist and every JSONL line parses; question ids and
answer ids are unique and match; no answer-side keys appear in
inputs/questions.jsonl; each answer's reference keys are declared in the
question's answer_format.fields; every asset sits under inputs/assets/, is not
a symlink and does not resolve elsewhere, exists and matches its sha256; no
symlink exists under inputs/, atlas/ or scorer/; every file under those areas
(except scorer/manifest.json and any FRESH_SEED) plus the root validate.py is
listed in scorer/manifest.json with the right sha256, and nothing else is.

Exit status 0 when valid, 1 otherwise. The same rules are implemented in
repere_suites.rca.bench.dataset.validate_dataset; keep them in step.
"""

import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath

FORBIDDEN = {"answer", "answers", "reference", "reference_answer", "gold", "gold_evidence_ids",
             "expert_evidence_ids", "tolerance", "should_abstain"}
KINDS = {".jsonl": "jsonl", ".csv": "csv", ".mseed": "mseed", ".miniseed": "mseed", ".ms": "mseed",
         ".xml": "stationxml", ".png": "png", ".txt": "text", ".md": "text", ".pdf": "pdf",
         ".npz": "npz"}
AREAS = ("inputs", "atlas", "scorer")


def manifest_path_ok(rel: str, areas: tuple[str, ...] = AREAS) -> bool:
    """A manifest entry must be validate.py or a plain relative path inside one of the covered areas:
    no absolute path, no "..", no backslash; anything else is never opened."""
    if rel in ROOT_FILES:  # the one covered file at the dataset root
        return True
    p = PurePosixPath(rel)
    return (bool(rel) and "\\" not in rel and not p.is_absolute() and ".." not in p.parts
            and len(p.parts) > 1 and p.parts[0] in areas)
ROOT_FILES = ("validate.py",)
UNMANIFESTED = {"FRESH_SEED"}


class Invalid(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(p):
    rows = []
    try:
        text = Path(p).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise Invalid(f"{p}: not UTF-8: {exc}") from exc
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Invalid(f"{p}:{i}: not JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise Invalid(f"{p}:{i}: not a JSON object")
            rows.append(row)
    return rows


def covered(root):
    """(set of covered relative paths, problems): symlinks and escapes are problems."""
    files, problems = set(), []
    for sub in AREAS:
        d = root / sub
        if d.is_symlink():
            problems.append(f"symlink not allowed: {sub}")
            continue
        if not d.is_dir():
            continue
        area = d.resolve()
        for dirpath, dirnames, filenames in os.walk(d, followlinks=False):
            for name in sorted(dirnames + filenames):
                p = Path(dirpath) / name
                rel = p.relative_to(root).as_posix()
                if p.is_symlink():
                    problems.append(f"symlink not allowed: {rel}")
                elif name in filenames and p.is_file():
                    if not p.resolve().is_relative_to(area):
                        problems.append(f"file resolves outside {sub}/: {rel}")
                    elif p.stat().st_nlink > 1:
                        problems.append(f"hard link not allowed: {rel}")
                    elif rel != "scorer/manifest.json" and name not in UNMANIFESTED:
                        files.add(rel)
    for rel in ROOT_FILES:
        if (root / rel).is_symlink():
            problems.append(f"symlink not allowed: {rel}")
        elif (root / rel).is_file():
            files.add(rel)
    return files, problems


def asset_escape(root, rel):
    p = cur = root / rel
    while cur != root:
        if cur.is_symlink():
            return f"symlink not allowed: {cur.relative_to(root).as_posix()}"
        cur = cur.parent
    if p.exists() and not p.resolve().is_relative_to(root.resolve() / "inputs" / "assets"):
        return f"asset resolves outside inputs/assets/: {rel}"
    if p.is_file() and p.stat().st_nlink > 1:
        return f"hard link not allowed: {rel}"
    return None


def field_names(q):
    fields = (q.get("answer_format") or {}).get("fields")
    if fields is None:
        return None
    if isinstance(fields, dict):
        return set(fields)
    return {f.get("name") if isinstance(f, dict) else f for f in fields}


def validate(root):
    root = Path(root)
    errs = []
    for rel in ("inputs/questions.jsonl", "scorer/answers.jsonl", "scorer/manifest.json"):
        if not (root / rel).is_file():
            errs.append(f"missing {rel}")
    if errs:
        return errs
    try:
        qs, ans = jsonl(root / "inputs/questions.jsonl"), jsonl(root / "scorer/answers.jsonl")
        man = json.loads((root / "scorer/manifest.json").read_text())
    except Invalid as exc:
        return [str(exc)]
    except json.JSONDecodeError as exc:
        return [f"scorer/manifest.json: not JSON: {exc}"]
    qids, aids = [q.get("id") for q in qs], [a.get("id") for a in ans]
    if None in qids or len(set(qids)) != len(qids):
        errs.append("questions need unique ids")
    if None in aids or len(set(aids)) != len(aids):
        errs.append("answers need unique ids")
    if set(qids) != set(aids):
        errs.append(f"id mismatch: {sorted(set(qids) ^ set(aids), key=str)}")
    for q in qs:
        bad = FORBIDDEN & set(q)
        if bad:
            errs.append(f"{q.get('id')}: answer-side keys in questions: {sorted(bad)}")
        for key in ("question", "task_type", "parent_id"):
            if not q.get(key):
                errs.append(f"{q.get('id')}: missing {key}")
        for a in q.get("assets") or []:
            rel = PurePosixPath(a.get("path", ""))
            if rel.is_absolute() or ".." in rel.parts or not str(rel).startswith("inputs/assets/"):
                errs.append(f"{q.get('id')}: bad asset path {rel}")
                continue
            if (a.get("kind") or KINDS.get(rel.suffix.lower())) not in set(KINDS.values()):
                errs.append(f"{q.get('id')}: unsupported asset kind for {rel}")
            escape = asset_escape(root, rel)
            if escape:
                errs.append(f"{q.get('id')}: {escape}")
                continue
            p = root / rel
            if not p.is_file():
                errs.append(f"{q.get('id')}: missing asset {rel}")
            elif a.get("sha256") and sha256(p) != a["sha256"]:
                errs.append(f"{q.get('id')}: sha256 mismatch {rel}")
    qmap = {q.get("id"): q for q in qs}
    for a in ans:
        q = qmap.get(a.get("id"))
        names = field_names(q) if q else None
        ref = a.get("reference")
        if names is not None and isinstance(ref, dict) and set(ref) - names:
            errs.append(f"{a.get('id')}: reference keys not in answer_format.fields: {sorted(set(ref) - names)}")
    present, problems = covered(root)
    errs += problems
    listed = {f["path"]: f["sha256"] for f in man.get("files", [])}
    for rel, sha in listed.items():
        if not manifest_path_ok(rel):
            errs.append(f"manifest lists a path outside inputs/, atlas/, scorer/: {rel}")
            continue
        if (root / rel).is_symlink():
            errs.append(f"manifest lists a symlink: {rel}")
        elif not (root / rel).is_file():
            errs.append(f"manifest lists missing {rel}")
        elif sha256(root / rel) != sha:
            errs.append(f"manifest sha256 mismatch {rel}")
    errs += [f"not in manifest: {rel}" for rel in sorted(present - set(listed))]
    if man.get("n_questions") not in (None, len(qs)):
        errs.append("manifest n_questions disagrees with questions.jsonl")
    return errs


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent
    problems = validate(root)
    for e in problems:
        print("ERROR:", e)
    print("valid" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)
