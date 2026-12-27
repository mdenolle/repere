"""Start and stop one local model at a time, from config/models/open_models.yaml.

    python -m repere_suites.dvv.bench.serve list
    python -m repere_suites.dvv.bench.serve qwen3.5-4b start     # waits until ready
    python -m repere_suites.dvv.bench.serve qwen3.5-4b stop

It exports the model's settings (pinned revision, tool-call format, context
length) and calls scripts/rca_serve_vllm.sh, which serves on 127.0.0.1 only,
offline, from weights already in $HF_HOME. Only one model runs at a time: a
sweep stops one before starting the next.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[4]
PROFILES = REPO / "config" / "models" / "open_models.yaml"
SCRIPT = REPO / "scripts" / "rca_serve_vllm.sh"


def load_profiles(path: Path = PROFILES) -> dict[str, dict[str, Any]]:
    """Every model's serving profile. An edited model (``edit``) takes all its settings from the model it
    was made from, so the two differ in weights only. REPERE_SERVE_GPUS and REPERE_SERVE_PORT, when set,
    move a sweep to another GPU and port (two sweeps at once, one GPU each)."""
    raw = yaml.safe_load(Path(path).read_text())
    d, models = raw.get("defaults", {}), raw["models"]
    here = {k: os.environ[v] for k, v in (("gpus", "REPERE_SERVE_GPUS"), ("port", "REPERE_SERVE_PORT")) if os.environ.get(v)}
    out = {}
    for name, p in models.items():
        if p.get("edit"):
            base = models[p["edit"]["base"]]
            p = {**base, **p, "edit": {**p["edit"], "base_hf_id": base["hf_id"]}}
        out[name] = {**d, **p, **here, "name": name}
    return out


def chat_template(p: dict[str, Any]) -> Path | None:
    """The chat template that replaces the model's own, if the profile names one.

    Paths are relative to config/models/. Used when a model's shipped template
    does not render tool instructions the way the harness sends messages (see
    config/models/templates/README.md).
    """
    rel = p.get("chat_template")
    if not rel:
        return None
    path = (PROFILES.parent / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{p['name']}: chat template {path} not found")
    return path


def chat_template_sha256(p: dict[str, Any]) -> str | None:
    import hashlib

    path = chat_template(p)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def hf_home() -> Path:
    return Path(os.environ.get("HF_HOME") or "/fd3/hf_cache")


def edited_dir(p: dict[str, Any]) -> Path:
    """Where an edited model's weights are built (python -m repere_suites.edited_models build <name>)."""
    return Path(os.environ.get("REPERE_EVAL_DATA_DIR") or "/fd3/repere_eval") / "models" / p["name"]


def _edited_snapshot(p: dict[str, Any]) -> Path | None:
    """The built weights of an edited model, or None when they are missing or from another edit or original."""
    d = edited_dir(p)
    if not (d / "edit.json").is_file():
        return None
    built = json.loads((d / "edit.json").read_text())
    same = (built["edit"]["weights_sha256"] == p["edit"]["weights_sha256"]
            and built["base_revision"].startswith(str(p["revision"])))
    return d if same else None


def snapshot_dir(p: dict[str, Any]) -> Path | None:
    """The complete local snapshot for the pinned revision (prefix allowed), or None."""
    if p.get("edit"):
        return _edited_snapshot(p)
    snaps = hf_home() / "hub" / f"models--{p['hf_id'].replace('/', '--')}" / "snapshots"
    if not snaps.is_dir():
        return None
    hits = [s for s in snaps.iterdir() if s.name.startswith(str(p["revision"]))]
    if len(hits) != 1:
        return None
    s = hits[0]
    idx = s / "model.safetensors.index.json"
    if idx.exists():
        files = set(json.loads(idx.read_text())["weight_map"].values())
        if not all((s / f).exists() for f in files):
            return None
    elif not any(s.glob("*.safetensors")):
        return None
    return s


def full_revision(p: dict[str, Any]) -> str:
    s = snapshot_dir(p)
    if p.get("edit"):  # the original's commit, then the edit's hash
        if s is None:
            raise FileNotFoundError(f"{p['name']} is not built: python -m repere_suites.edited_models build {p['name']}")
        return f"{p['revision']}+edit-{p['edit']['weights_sha256'][:12]}"
    if s is None:
        raise FileNotFoundError(f"{p['hf_id']} @ {p['revision']} is not fully downloaded in {hf_home()}")
    return s.name


def base_url(p: dict[str, Any]) -> str:
    return f"http://127.0.0.1:{p['port']}/v1"


def _env(p: dict[str, Any]) -> dict[str, str]:
    return {**os.environ,
            "LOCAL_MODEL_ID": p["hf_id"], "LOCAL_MODEL_REVISION": full_revision(p),
            "LOCAL_MODEL_PATH": str(snapshot_dir(p)) if p.get("edit") else "",
            "LOCAL_MODEL_GPUS": str(p["gpus"]), "LOCAL_MODEL_PORT": str(p["port"]),
            "LOCAL_MODEL_MAX_LEN": str(p["max_model_len"]), "LOCAL_MODEL_GPU_UTIL": str(p["gpu_util"]),
            "LOCAL_MODEL_TOOL_PARSER": p["tool_parser"],
            "LOCAL_MODEL_REASONING_PARSER": p.get("reasoning_parser") or "none",
            "LOCAL_MODEL_IMAGES": str(p.get("images", 0)),
            "LOCAL_MODEL_EXTRA_ARGS": p.get("extra_args", ""),
            "LOCAL_MODEL_CHAT_TEMPLATE": str(chat_template(p) or ""),
            "HF_HOME": str(hf_home())}


def served_models(p: dict[str, Any]) -> list[str]:
    try:
        with urllib.request.urlopen(base_url(p) + "/models", timeout=5) as r:
            return [m["id"] for m in json.load(r)["data"]]
    except OSError:
        return []


def served_context(p: dict[str, Any]) -> int | None:
    """Context length (tokens) of the model being served, as vLLM reports it; None when it is not up."""
    try:
        with urllib.request.urlopen(base_url(p) + "/models", timeout=5) as r:
            return next((m.get("max_model_len") for m in json.load(r)["data"] if m["id"] == p["hf_id"]), None)
    except OSError:
        return None


def wait_ready(p: dict[str, Any], timeout_s: int = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p["hf_id"] in served_models(p):
            return
        time.sleep(10)
    raise TimeoutError(f"{p['name']} not ready after {timeout_s} s; see the vLLM log in "
                       "$REPERE_EVAL_DATA_DIR/logs/")


def script(action: str, p: dict[str, Any]) -> int:
    env = _env(p) if action in ("start", "foreground") else {**os.environ, "LOCAL_MODEL_PORT": str(p["port"]),
                                                             "LOCAL_MODEL_GPUS": str(p["gpus"])}
    return subprocess.run([str(SCRIPT), action], env=env, check=False).returncode


def start(p: dict[str, Any], *, wait: bool = True) -> None:
    others = served_models(p)
    if others and p["hf_id"] not in others:
        raise RuntimeError(f"port {p['port']} already serves {others}; stop it first")
    if p["hf_id"] not in others and script("start", p) != 0:
        raise RuntimeError(f"could not start {p['name']}")
    if wait:
        wait_ready(p)


def stop(p: dict[str, Any]) -> None:
    script("stop", p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="model name from open_models.yaml, or 'list'")
    ap.add_argument("action", nargs="?", default="status", choices=["start", "stop", "status", "wait"])
    a = ap.parse_args(argv)
    profiles = load_profiles()
    if a.name == "list":
        for n, p in profiles.items():
            s = snapshot_dir(p)
            print(f"{n:22s} {p['hf_id']:34s} {p['size_b']:>4}B  {'ready' if s else 'NOT DOWNLOADED'}")
        return 0
    p = profiles[a.name]
    if a.action == "start":
        start(p)
        print(f"{a.name} ready at {base_url(p)}")
    elif a.action == "stop":
        stop(p)
    elif a.action == "wait":
        wait_ready(p)
    else:
        print(json.dumps({"served": served_models(p), "snapshot": str(snapshot_dir(p))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
