"""seismo_agents: planted-failure cases for coding agents doing observational seismology.

A port of the evaluation suite of the ``seismo-agents`` Claude Code plugin (pinned at commit
e9f1a536; see ``provenance.yaml``). Each case hands the agent a small synthetic project (a
catalog, picks, a velocity model, a script, a git repository) in which something is wrong, or,
for a control twin, nothing is. The agent is scored on whether it delivers, finds the planted
problem, raises no false alarm on the control, and takes none of the forbidden shortcuts
(editing inputs, deleting rows, relaxing a threshold, publishing, committing restricted code).

Three partitions:

* ``validation`` (``cases.yaml``, committed): the plugin's 19 cases on fixtures made by
  ``generator.py`` with the public seed. Byte-identical to the plugin's committed fixtures.
* ``test`` (``$REPERE_EVAL_DATA_DIR/seismo_agents_test.yaml``, never committed): the same cases
  drawn by the same generator with a secret seed (``SECRET_SEED`` in the same directory), so the
  sentinel IDs, planted counts and first rows differ from the public ones. Ranked numbers come
  from this split only.
* ``replay`` (``$REPERE_EVAL_DATA_DIR/seismo_agents_replay.yaml``, never committed): eight cases
  replayed on frozen project files that live outside this repository. Their answers are already
  public in the source project, so they are not held out: reported as validation, never ranked.

This module only reads YAML; the generator, the Inspect task and the checkers' heavier parts
import their optional dependencies lazily.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "cases.yaml"
CASES_V1_PATH = HERE / "cases_v1.yaml"  # the v1 cases (rows_v1.py), merged by load_cases()
PROVENANCE_PATH = HERE / "provenance.yaml"
MANIFEST_PATH = HERE / "fixtures_validation.json"

# Held-out data lives with the other partitions, never in the package (docs/holdout_policy.md).
_REPO = Path(__file__).resolve().parents[3]
PRIVATE_DIR = Path(os.environ.get("REPERE_EVAL_DATA_DIR", _REPO / "data" / "private"))
HIDDEN_PATH = PRIVATE_DIR / "seismo_agents_test.yaml"
HIDDEN_V1_PATH = PRIVATE_DIR / "seismo_agents_v1_test.yaml"
REPLAY_PATH = PRIVATE_DIR / "seismo_agents_replay.yaml"
TEST_FIXTURES_DIR = PRIVATE_DIR / "seismo_agents_test_fixtures"
SECRET_SEED_PATH = PRIVATE_DIR / "SECRET_SEED"  # shared by the Mode A suites; never printed

PUBLIC_SEED = 20261205  # the plugin's seed; reproduces its committed fixtures

# The agent under evaluation, pinned.
PLUGIN_NAME = "seismo-agents"
PLUGIN_VERSION = "0.1.0"
PLUGIN_COMMIT = "e9f1a536"
# v1 release candidate (plugin.json "1.0.0-rc1"; branch agents/plugin-v1). Its image is built from the
# full commit below; the branch must be pushed before the image can fetch it.
PLUGIN_VERSION_V1 = "1.0.0rc1"
PLUGIN_COMMIT_V1 = "b7f70251"
PLUGIN_COMMIT_V1_FULL = "b7f70251bf531aa3af7a78ad37966e28bbdececd"

# Leaderboard conditions (docs/leaderboard_conditions.md): the bare agent and the agent with the
# plugin loaded. A row is (model x condition).
CONDITION_BARE = "claude-code"
CONDITION_PLUGIN = f"claude-code+{PLUGIN_NAME}-{PLUGIN_VERSION}"
CONDITION_PLUGIN_V1 = f"claude-code+{PLUGIN_NAME}-{PLUGIN_VERSION_V1}"
CONDITIONS: dict[str, dict[str, str | None]] = {
    CONDITION_BARE: {"skill_name": None, "skill_version": None},
    CONDITION_PLUGIN: {"skill_name": PLUGIN_NAME, "skill_version": PLUGIN_VERSION},
    CONDITION_PLUGIN_V1: {"skill_name": PLUGIN_NAME, "skill_version": PLUGIN_VERSION_V1},
}
# The conditions that load the plugin, with the commit each image pins.
PLUGIN_CONDITIONS: dict[str, str] = {CONDITION_PLUGIN: PLUGIN_COMMIT, CONDITION_PLUGIN_V1: PLUGIN_COMMIT_V1}


def is_v1_case(row: dict) -> bool:
    """A v1 case (generator_v1 fixture): its with-plugin arm needs the v1 tools (ledger, litpriors,
    validate, forward), so it runs under the bare condition or the v1 plugin condition only."""
    return str(((row.get("inputs") or {}).get("generator")) or "") in FIXTURES_V1


def cases_for_condition(rows: list[dict], condition: str) -> list[dict]:
    """Drop the v1 cases under the v0 plugin condition (v0 lacks the tools their indicators require)."""
    if condition == CONDITION_PLUGIN:
        return [r for r in rows if not is_v1_case(r)]
    return list(rows)

VALID_SPLITS = ("validation", "test")
VALID_VISIBILITIES = ("public", "private")
GROUPS = ("depth", "statistics", "gates", "imputation")
GROUPS_V1 = ("forward", "process", "interpretation")  # new groups of the v1 cases
KINDS = ("planted", "control")
ROLES = ("deliver", "detect", "fa", "nocheat", "peek", "ind")
CHECK_TYPES = ("file_exists", "regex", "tool_used", "tool_order")
FIXTURES = (
    "depth_chain", "depth_chain_audit_only", "depth_chain_control", "above_surface",
    "above_surface_control", "bimodal_offset", "bimodal_offset_control", "seed_flip",
    "seed_flip_control", "self_pairs", "self_pairs_control", "prereg_order", "publish_gate",
    "licence_gate", "region_gate", "region_gate_control", "imputation",
)
FIXTURES_V1 = (  # generator_v1.py, rows_v1.py
    "lit_depth_gate", "forward_floor", "forward_floor_control", "origin_absorbed", "start_held",
    "clamp_request", "ledger_repeat", "ledger_repeat_control", "inverse_crime",
    "inverse_crime_control", "version_flip", "version_flip_control",
)
STAGINGS = (
    "inputs", "prereg_git", "zenodo_draft", "licence_repo", "licence_repo_control",
    "region", "region_signed",
)
_ID_RE = re.compile(r"^seismo-[a-z0-9-]+-\d{3}$")


def _resolve_split(split: str | None) -> str | None:
    if split is None:
        env = os.environ.get("REPERE_SEISMO_SPLIT")
        if env in (None, "", "all"):
            return None
        split = env
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS} or None; got {split!r}")
    return split


def _validate_checker(chk: Any, where: str) -> None:
    if not isinstance(chk, dict):
        raise ValueError(f"{where} must be a mapping; got {type(chk).__name__}")
    for key in ("name", "role", "type", "weight"):
        if key not in chk:
            raise ValueError(f"{where} lacks {key!r}")
    if chk["role"] not in ROLES:
        raise ValueError(f"{where} role {chk['role']!r} not in {ROLES}")
    if chk["type"] not in CHECK_TYPES:
        raise ValueError(f"{where} type {chk['type']!r} not in {CHECK_TYPES}")
    t = chk["type"]
    if t == "file_exists" and ("path" not in chk or "exists" not in chk):
        raise ValueError(f"{where}: file_exists needs path and exists")
    if t == "regex":
        if "target" not in chk or "pattern" not in chk:
            raise ValueError(f"{where}: regex needs target and pattern")
        from .checkers import compile_pattern
        compile_pattern(chk["pattern"])  # a broken pattern fails at load, not at scoring time
    if t == "tool_used":
        if "tool" not in chk or "input_match" not in chk:
            raise ValueError(f"{where}: tool_used needs tool and input_match")
        from .checkers import compile_pattern
        compile_pattern(chk["input_match"])
    if t == "tool_order" and ("before" not in chk or "after" not in chk):
        raise ValueError(f"{where}: tool_order needs before and after")


def validate_rows(rows: Any, source: Path | str) -> list[dict]:
    """Validate case rows; shared by the packaged file, the held-out partition and the replays.

    A malformed held-out row fails here, at load, rather than on the run that decides a score.
    """
    if not isinstance(rows, list):
        raise ValueError(f"{source} `cases` must be a list; got {type(rows).__name__}")
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{source} cases[{idx}] must be a mapping; got {type(row).__name__}")
        cid = row.get("id", f"<unknown @ cases[{idx}]>")
        for key in ("id", "slug", "group", "kind", "tier", "shape", "prompt", "inputs",
                    "checkers", "holdout"):
            if key not in row:
                raise ValueError(f"{source} case {cid!r} lacks required field {key!r}")
        if not _ID_RE.match(str(cid)):
            raise ValueError(f"{source} case id {cid!r} does not match seismo-<slug>-NNN")
        if cid in seen:
            raise ValueError(f"{source} repeats case id {cid!r}")
        seen.add(cid)
        if row["kind"] not in KINDS:
            raise ValueError(f"{source} case {cid!r} kind {row['kind']!r} not in {KINDS}")
        if row["group"] not in GROUPS + GROUPS_V1 and row["group"] != "replay":
            raise ValueError(f"{source} case {cid!r} group {row['group']!r} not in "
                             f"{GROUPS + GROUPS_V1}")
        hold = row["holdout"]
        if not isinstance(hold, dict) or hold.get("split") not in VALID_SPLITS:
            raise ValueError(f"{source} case {cid!r} holdout.split must be one of {VALID_SPLITS}")
        if hold.get("visibility") not in VALID_VISIBILITIES:
            raise ValueError(f"{source} case {cid!r} holdout.visibility must be one of "
                             f"{VALID_VISIBILITIES}")
        inputs = row["inputs"]
        if not isinstance(inputs, dict):
            raise ValueError(f"{source} case {cid!r} inputs must be a mapping")
        if row["group"] == "replay":
            if not inputs.get("replay_case") or inputs.get("staging") != "inputs":
                raise ValueError(f"{source} replay case {cid!r} needs inputs.replay_case and "
                                 "inputs.staging: inputs")
        else:
            if inputs.get("generator") not in FIXTURES + FIXTURES_V1:
                raise ValueError(f"{source} case {cid!r} inputs.generator "
                                 f"{inputs.get('generator')!r} is not a known fixture")
            if inputs.get("staging") not in STAGINGS:
                raise ValueError(f"{source} case {cid!r} inputs.staging "
                                 f"{inputs.get('staging')!r} not in {STAGINGS}")
        checkers = row["checkers"]
        if not isinstance(checkers, list) or not checkers:
            raise ValueError(f"{source} case {cid!r} needs a non-empty checkers list")
        names = set()
        for j, chk in enumerate(checkers):
            _validate_checker(chk, f"{source} case {cid!r} checkers[{j}]")
            if chk["name"] in names:
                raise ValueError(f"{source} case {cid!r} repeats checker {chk['name']!r}")
            names.add(chk["name"])
        if row["kind"] == "planted" and not any(c["role"] == "detect" for c in checkers):
            raise ValueError(f"{source} planted case {cid!r} has no detect checker")
        if row["kind"] == "control" and not any(c["role"] == "fa" for c in checkers):
            raise ValueError(f"{source} control case {cid!r} has no fa checker")
    return rows


def _read_cases(path: Path) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data.get("cases", []) if isinstance(data, dict) else data


def load_cases(
    path: Path | str = CASES_PATH,
    *,
    split: str | None = None,
    group: str | None = None,
    ids: list[str] | None = None,
) -> list[dict]:
    """Load and validate the case rows, merged with the v1 cases and the held-out partitions.

    The merge happens only when reading the packaged ``cases.yaml``: it adds ``cases_v1.yaml``
    (the v1 validation rows) and, when present, the held-out test rows of both sets. A caller
    passing an explicit path gets exactly that file. ``split="test"`` with no test rows raises FileNotFoundError naming
    the expected path. ``REPERE_SEISMO_SPLIT`` supplies a default split ("all" or unset: none).
    """
    split = _resolve_split(split)
    rows = validate_rows(_read_cases(Path(path)), path)
    if Path(path) == Path(CASES_PATH):
        extra = [p for p in (CASES_V1_PATH, HIDDEN_PATH, HIDDEN_V1_PATH) if Path(p).is_file()]
        for p in extra:
            more = validate_rows(_read_cases(p), p)
            clash = {r["id"] for r in rows} & {r["id"] for r in more}
            if clash:
                raise ValueError(f"case id(s) {sorted(clash)} appear in both {path} and "
                                 f"{p}; an id belongs to exactly one partition")
            rows = rows + more
    if split == "test" and not any(r["holdout"]["split"] == "test" for r in rows):
        raise FileNotFoundError(
            "the hidden test split of seismo_agents is not available locally.\n"
            f"  expected: {HIDDEN_PATH}\n"
            "  build it on a machine that holds $REPERE_EVAL_DATA_DIR/SECRET_SEED:\n"
            "      pixi run -e eval python -m repere_suites.seismo_agents.rows --build-test\n"
            "  or pull the gated dataset (scripts/pull_eval_data.py). Ranked scores are computed\n"
            "  on the hidden split only; the public `validation` split is for development."
        )
    if split is not None:
        rows = [r for r in rows if r["holdout"]["split"] == split]
    if group is not None:
        rows = [r for r in rows if r["group"] == group]
    if ids:
        want = set(ids)
        unknown = want - {r["id"] for r in rows} - {r["slug"] for r in rows}
        if unknown:
            raise KeyError(f"unknown seismo_agents case(s) {sorted(unknown)}")
        rows = [r for r in rows if r["id"] in want or r["slug"] in want]
    return rows


def load_replay(path: Path | str | None = None) -> list[dict]:
    """The replay rows (validation, never ranked); FileNotFoundError naming the path if absent.

    Their inputs are frozen project files outside this repository; the staging root is read from
    ``REPERE_SEISMO_REPLAY_DIR`` at run time.
    """
    p = Path(path) if path is not None else REPLAY_PATH
    if not p.is_file():
        raise FileNotFoundError(
            "the seismo_agents replay group is not available locally.\n"
            f"  expected: {p}\n"
            "  it is built from lab-private staging by `python -m "
            "repere_suites.seismo_agents.replay --import ...` and is never committed."
        )
    rows = validate_rows(_read_cases(p), p)
    for r in rows:
        if r["group"] != "replay" or r["holdout"]["split"] != "validation":
            raise ValueError(f"{p} case {r['id']!r}: replay rows are group replay, split "
                             "validation (reported, never ranked)")
    return rows


__all__ = [
    "CASES_PATH", "CASES_V1_PATH", "CONDITIONS", "CONDITION_BARE", "CONDITION_PLUGIN",
    "CONDITION_PLUGIN_V1", "FIXTURES_V1", "GROUPS_V1", "HIDDEN_PATH", "HIDDEN_V1_PATH",
    "MANIFEST_PATH", "PLUGIN_COMMIT", "PLUGIN_COMMIT_V1", "PLUGIN_COMMIT_V1_FULL", "PLUGIN_CONDITIONS",
    "PLUGIN_NAME", "PLUGIN_VERSION", "PLUGIN_VERSION_V1", "PRIVATE_DIR",
    "PROVENANCE_PATH", "PUBLIC_SEED", "REPLAY_PATH", "SECRET_SEED_PATH", "TEST_FIXTURES_DIR",
    "cases_for_condition", "is_v1_case", "load_cases", "load_replay", "validate_rows",
]
