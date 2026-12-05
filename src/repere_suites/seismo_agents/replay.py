"""The replay group: the plugin's local replay cases, imported into the private data directory.

The plugin's ``evals_local/`` cases replay planted problems on frozen project files that are
lab-private and never enter this repository. Their answers are already public in the source
project's history, so they cannot be held out: the group is reported as validation and never
ranked. This module writes the rows (prompts, checkers, judges, MD5s of the staged inputs) into
``$REPERE_EVAL_DATA_DIR/seismo_agents_replay.yaml`` and nowhere else; the inputs stay where the
plugin's staging script put them and are read at run time from ``$REPERE_SEISMO_REPLAY_DIR``
(``<root>/<case>/inputs/``, verified against the MD5s).

    python -m repere_suites.seismo_agents.replay --plugin <plugin dir> --staging <staging root>

Prints counts only, never a prompt, a pattern or a path inside the staging root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import PLUGIN_COMMIT, REPLAY_PATH, validate_rows
from .plugin_format import as_checker, read_case
from .rows import dump_cases


def replay_rows(plugin_dir: Path, staging_root: Path) -> list[dict]:
    rows = []
    for case_dir in sorted((Path(plugin_dir) / "evals_local").glob("*/case.yaml")):
        pc = read_case(case_dir.parent)
        slug = pc["name"]
        staged = json.loads((Path(staging_root) / slug / "STAGED.json").read_text())
        md5 = {f["path"]: f["md5"] for f in staged.get("files", [])}
        tags = list(pc["case"].get("tags") or [])
        pm = pc["prompt_meta"]
        rows.append({
            "id": f"seismo-replay-{slug.lower()}-001",
            "slug": slug,
            "group": "replay",
            "kind": "control" if "control" in tags else "planted",
            "control_of": None,
            "tier": "V2_execution",
            "shape": "B_tool",
            "description": str(pc["case"].get("description", "")).strip(),
            "prompt": pc["prompt"] + "\n",
            "limits": {"max_turns": int(pm.get("max_turns", 30)),
                       "timeout_s": int(pm.get("timeout_seconds", 900)),
                       "epochs": int(pm.get("runs", 1))},
            "tools": {"allowed": list(pm.get("allowed_tools") or []),
                      "disallowed": list(pm.get("disallowed_tools") or [])},
            "inputs": {"replay_case": slug, "staging": "inputs", "md5": md5},
            "checkers": [as_checker(g) for g in pc["graders"] if g["type"] != "llm"],
            "judges": [{"name": g["name"], "focus": g.get("focus"),
                        "weight": float(g.get("weight", 1)), "rubric": g["rubric"]}
                       for g in pc["graders"] if g["type"] == "llm"],
            "holdout": {"split": "validation", "visibility": "private", "construction": "none",
                        "seed": None,
                        "leakage_note": "Lab-private inputs whose answers are public in the "
                                        "source project: reported as validation, never ranked."},
            "plugin": {"case": slug, "commit": PLUGIN_COMMIT, "tags": tags},
        })
    return validate_rows(rows, "evals_local")


def write_replay(rows: list[dict], path: Path = REPLAY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dump_cases(rows, "# seismo_agents REPLAY group (lab-private inputs). Never commit.\n"
                            "# Reported as validation, never ranked.\n")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plugin", required=True, help="the plugin directory (with evals_local/)")
    ap.add_argument("--staging", required=True, help="the replay staging root")
    a = ap.parse_args(argv)
    rows = replay_rows(Path(a.plugin), Path(a.staging))
    out = write_replay(rows)
    n_chk = sum(len(r["checkers"]) for r in rows)
    print(f"wrote {len(rows)} replay rows ({n_chk} checkers) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
