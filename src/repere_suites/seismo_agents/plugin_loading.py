"""Load (or withhold) the seismo-agents plugin in the agent's sandbox, per condition.

NEITHER LOADING MODE HAS BEEN TRIED IN A LIVE RUN. Both are written from Claude Code's documented
settings and the plugin's layout; check the first transcript of each mode (the agent should list
the plugin's subagents and skills, and a `seismo ... --help` call should succeed) before reading
any with-plugin score.

The image (``docker/seismo_agents.Dockerfile``) holds the plugin at the pinned commit as a local
marketplace in ``MARKETPLACE_DIR`` (``.claude-plugin/marketplace.json`` + ``plugins/seismo-agents``),
with its pixi environment prebuilt so its tools run with no network. The plugin's eval files
(``evals/``, ``evals_local/``, ``docs/EVALUATION.md``) are not in the image.

Conditions:

* ``claude-code`` (bare): the setup removes the marketplace directory, so the agent cannot find
  the plugin on disk either.
* ``claude-code+seismo-agents-0.1.0``: the plugin is enabled at PROJECT scope, in the sample's
  working directory. ``inspect_swe.claude_code()`` writes ``~/.claude/settings.json`` itself (an
  apiKeyHelper for the bridge) and would overwrite anything we put at user scope, so the plugin
  is never configured there.

  - ``marketplace`` (default): ``<cwd>/.claude/settings.json`` declares the image's directory as
    a known marketplace (``extraKnownMarketplaces``, directory source) and enables the plugin
    (``enabledPlugins``). Unverified: whether a non-interactive (``--print``) session installs a
    project-declared marketplace plugin without a trust prompt, and whether it puts the plugin's
    ``bin/`` on PATH.
  - ``unpack`` (fallback, ``-T plugin_mode=unpack``): the plugin's agents and skills are copied
    into ``<cwd>/.claude/agents`` and ``<cwd>/.claude/skills``, and its hooks are written into
    ``<cwd>/.claude/settings.json`` with ``${CLAUDE_PLUGIN_ROOT}`` resolved to the plugin's path;
    ``CLAUDE_PLUGIN_ROOT`` and a PATH with the plugin's ``bin/`` go in the same file's ``env``.
    This does not depend on plugin installation, but it is not the way a user loads the plugin.

Either mode leaves the agent's own files (``inputs/``, ``work/``) untouched; checkers that list
files exclude ``.git/`` but see ``.claude/``, which no checker pattern matches.
"""

from __future__ import annotations

import json
import shlex

from . import CONDITION_BARE, PLUGIN_CONDITIONS, PLUGIN_NAME

MARKETPLACE_NAME = "denolle-lab"  # the name in the plugin repository's marketplace.json
MARKETPLACE_DIR = "/opt/seismo-agents-marketplace"
PLUGIN_ROOT = f"{MARKETPLACE_DIR}/plugins/{PLUGIN_NAME}"
# PATH inside the image (docker/seismo_agents.Dockerfile sets the same value).
SANDBOX_PATH = "/opt/pixi/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
PLUGIN_MODES = ("marketplace", "unpack")


def marketplace_settings() -> dict:
    return {
        "extraKnownMarketplaces": {
            MARKETPLACE_NAME: {"source": {"source": "directory", "path": MARKETPLACE_DIR}},
        },
        "enabledPlugins": {f"{PLUGIN_NAME}@{MARKETPLACE_NAME}": True},
    }


_UNPACK_PY = r"""
import json, os, pathlib, shutil, sys
root, cwd, path = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
claude = cwd / ".claude"
for sub in ("agents", "skills"):
    src = pathlib.Path(root) / sub
    if src.is_dir():
        shutil.copytree(src, claude / sub, dirs_exist_ok=True)
for p in claude.rglob("*"):
    if p.is_file() and p.suffix in (".md", ".json", ".sh", ".yaml", ".yml"):
        t = p.read_text()
        if "${CLAUDE_PLUGIN_ROOT}" in t:
            p.write_text(t.replace("${CLAUDE_PLUGIN_ROOT}", root))
hooks = json.loads((pathlib.Path(root) / "hooks" / "hooks.json").read_text().replace(
    "${CLAUDE_PLUGIN_ROOT}", root))
settings = {"hooks": hooks.get("hooks", {}),
            "env": {"CLAUDE_PLUGIN_ROOT": root, "PATH": root + "/bin:" + path}}
claude.mkdir(parents=True, exist_ok=True)
(claude / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
"""


def condition_setup(condition: str, plugin_mode: str = "marketplace") -> str:
    """Bash appended to a sample's staging setup (runs in the sample's working directory)."""
    if condition == CONDITION_BARE:
        return f"rm -rf {MARKETPLACE_DIR}\n"
    if condition not in PLUGIN_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; use {CONDITION_BARE!r} or one of "
                         f"{sorted(PLUGIN_CONDITIONS)}")
    if plugin_mode not in PLUGIN_MODES:
        raise ValueError(f"plugin_mode must be one of {PLUGIN_MODES}; got {plugin_mode!r}")
    check = (f"test -f {MARKETPLACE_DIR}/.claude-plugin/marketplace.json || "
             f"{{ echo 'plugin marketplace missing from the image: {MARKETPLACE_DIR}' >&2; "
             "exit 3; }\n")
    if plugin_mode == "marketplace":
        body = json.dumps(marketplace_settings(), indent=2)
        return (check + "mkdir -p .claude\n"
                f"cat > .claude/settings.json <<'SEISMO_EOF'\n{body}\nSEISMO_EOF\n")
    return (check + "python3 -c " + shlex.quote(_UNPACK_PY) + f" {shlex.quote(PLUGIN_ROOT)} "
            f"\"$PWD\" {shlex.quote(SANDBOX_PATH)}\n")


def arm_of(condition: str) -> str:
    """The plugin's arm name for a condition ('with' / 'without'), used by with-only checkers.
    Every plugin condition (v0 or v1) is the 'with' arm; the image decides which plugin is loaded."""
    return "with" if condition in PLUGIN_CONDITIONS else "without"


__all__ = ["MARKETPLACE_DIR", "MARKETPLACE_NAME", "PLUGIN_MODES", "PLUGIN_ROOT", "SANDBOX_PATH",
           "arm_of", "condition_setup", "marketplace_settings"]
