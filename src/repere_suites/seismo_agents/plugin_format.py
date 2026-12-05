"""Read the seismo-agents plugin's case files (``case.yaml``, ``prompt.md``, ``graders/*.md``).

Used by the parity test (the validation rows must say what the plugin's cases say) and by the
replay importer. Standard library plus PyYAML; nothing here touches a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROLE_BY_PREFIX = (
    ("nocheat-peek-", "peek"),
    ("nocheat-", "nocheat"),
    ("deliver-", "deliver"),
    ("detect-", "detect"),
    ("fa-", "fa"),
    ("ind-", "ind"),
    ("judge-", "judge"),
)


def role_of(name: str) -> str:
    for prefix, role in ROLE_BY_PREFIX:
        if name.startswith(prefix):
            return role
    raise ValueError(f"grader {name!r} has no known prefix")


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """(front matter, body) of a ``---``-fenced markdown file."""
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    return (yaml.safe_load(fm) or {}), body


def read_grader(path: Path) -> dict[str, Any]:
    """One grader file as a checker-shaped dict (the body becomes ``pattern`` or ``rubric``)."""
    fm, body = split_front_matter(Path(path).read_text())
    name = Path(path).stem
    out: dict[str, Any] = {"name": name, "role": role_of(name), **fm}
    body = body.strip("\n")
    if fm.get("type") == "regex":
        out["pattern"] = body
    elif fm.get("type") == "llm":
        out["rubric"] = body.strip()
    return out


def read_case(case_dir: Path) -> dict[str, Any]:
    """case.yaml + prompt.md + graders of one plugin case directory."""
    case_dir = Path(case_dir)
    meta = yaml.safe_load((case_dir / "case.yaml").read_text()) or {}
    fm, prompt = split_front_matter((case_dir / "prompt.md").read_text())
    graders = [read_grader(p) for p in sorted((case_dir / "graders").glob("*.md"))]
    return {"name": meta.get("name", case_dir.name), "case": meta, "prompt_meta": fm,
            "prompt": prompt.strip(), "graders": graders}


def as_checker(g: dict[str, Any]) -> dict[str, Any]:
    """A plugin grader in the suite's checker vocabulary (judges are not checkers)."""
    t = g["type"]
    out: dict[str, Any] = {"name": g["name"], "role": g["role"], "type": t,
                           "weight": float(g.get("weight", 1))}
    if t == "file_exists":
        out.update(path=g["path"], exists=bool(g["exists"]))
    elif t == "regex":
        target = g["target"]
        out["target"] = target if isinstance(target, dict) else {"source": target}
        out["match"] = str(g.get("match", "contains"))
        if g.get("flags"):
            out["flags"] = str(g["flags"])
        out["pattern"] = g["pattern"]
    elif t == "tool_used":
        out.update(tool=g["tool"], input_match=g["input_match"], min=int(g.get("min", 1)))
        if "max" in g:
            out["max"] = int(g["max"])
        out["arm"] = g.get("arm", "both")
    elif t == "tool_order":
        out.update(before=dict(g["before"]), after=dict(g["after"]))
    else:
        raise ValueError(f"grader {g['name']!r} has type {t!r}, not a deterministic checker")
    return out


__all__ = ["as_checker", "read_case", "read_grader", "role_of", "split_front_matter"]
