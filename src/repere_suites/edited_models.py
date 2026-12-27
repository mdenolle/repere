"""Rebuild the edited-weights models of config/models/open_models.yaml (docs/edited_models.md).

An edited model is an open model whose weights somebody changed for a task: a fine-tune, or a
direct edit such as RCA Atlas's. Its profile names the model it was made from (``edit.base``) and
the published file that holds the change, both pinned. This script fetches that file, applies it to
the pinned original and checks two hashes: the file's, and the one its authors give for the changed
matrices, so what is served is exactly what they scored. Everything else is copied byte for byte.

    pixi run -e rca python -m repere_suites.edited_models list
    pixi run -e rca python -m repere_suites.edited_models build qwen3.5-4b-rca-atlas

The result goes to $REPERE_EVAL_DATA_DIR/models/<name>/ (about the size of the original) with an
``edit.json`` that says what was built from what. No GPU and no torch needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from repere_suites.dvv.bench import serve

SCHEMA = "repere.edited_model.v0.1"


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """A safetensors file's header, and where its tensor data start."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 to bfloat16 bits, rounded to nearest, ties to even (as torch does)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def read_edit(path: Path) -> tuple[dict[tuple[str, int], tuple[np.ndarray, np.ndarray]], list[str]]:
    """The edit file: ``{(step, layer): (v, k)}`` and the order of the steps."""
    head, start = read_header(path)
    raw = path.read_bytes()[start:]
    order = head.pop("__metadata__")["order"].split(",")
    t = {}
    for name, h in head.items():
        if h["dtype"] != "F32":
            raise ValueError(f"{path.name}: {name} is {h['dtype']}, expected F32")
        a, b = h["data_offsets"]
        t[name] = np.frombuffer(raw[a:b], dtype="<f4")
    pairs = {tuple(n.rsplit(".", 1)[0].split(".")) for n in t}
    if {s for s, _ in pairs} != set(order) or len(t) != 2 * len(pairs):
        raise ValueError(f"{path.name}: steps or vectors do not match its order {order}")
    return {(s, int(i)): (t[f"{s}.{i}.v"], t[f"{s}.{i}.k"]) for s, i in pairs}, order


def apply_edit(base: Path, edit_file: Path, out: Path, *, tensor: str) -> dict[str, str]:
    """Copy ``base`` to ``out`` with ``v k^T`` added to each edited matrix, step by step, rounding to
    bfloat16 after each step as the authors did. Returns the SHA-256 of the changed matrices, taken
    together (their recipe: name then bytes, in name order) and one by one."""
    edit, order = read_edit(edit_file)
    where = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    names = {tensor.format(layer=i): i for i in sorted({i for _, i in edit})}
    changed: dict[str, bytes] = {}
    for f in base.iterdir():
        if f.is_file():
            shutil.copyfile(f, out / f.name)  # follows the Hub cache's links
    for file in sorted({where[n] for n in names}):
        head, start = read_header(out / file)
        with open(out / file, "r+b") as fh:
            for n in (n for n in names if where[n] == file):
                h, i = head[n], names[n]
                if h["dtype"] != "BF16":
                    raise ValueError(f"{n} is {h['dtype']}, expected BF16")
                a, b = h["data_offsets"]
                fh.seek(start + a)
                w = np.frombuffer(fh.read(b - a), dtype="<u2").reshape(h["shape"])
                for v, k in (edit[s, i] for s in order if (s, i) in edit):
                    w = to_bf16(from_bf16(w) + np.outer(v, k))
                changed[n] = w.astype("<u2").tobytes()
                fh.seek(start + a)
                fh.write(changed[n])
    whole = hashlib.sha256()
    for n in sorted(changed):
        whole.update(n.encode())
        whole.update(changed[n])
    return {"all": whole.hexdigest(), **{n: hashlib.sha256(d).hexdigest() for n, d in changed.items()}}


def fetch_edit(spec: dict[str, Any], to: Path) -> Path:
    """The published edit file at its pinned commit; refused when its hash differs."""
    url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{spec['path']}"
    path = to / Path(spec["path"]).name
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - fixed https host
        path.write_bytes(r.read())
    return path


def build(name: str, *, edit_file: Path | None = None) -> Path:
    p = serve.load_profiles()[name]
    spec = p.get("edit")
    if not spec:
        raise ValueError(f"{name} is not an edited model")
    base = serve.snapshot_dir(serve.load_profiles()[spec["base"]])
    if base is None:
        raise FileNotFoundError(f"download the original first: {spec['base']} at {p['revision']}")
    out = serve.edited_dir(p)
    if out.exists():
        raise FileExistsError(f"{out} is there already; remove it to rebuild")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{name}-") as tmp:
        src = edit_file or fetch_edit(spec, Path(tmp))
        got = hashlib.sha256(Path(src).read_bytes()).hexdigest()
        if got != spec["file_sha256"]:
            raise ValueError(f"{Path(src).name} is not the pinned file: SHA-256 {got}")
        work = Path(tmp) / "model"
        work.mkdir()
        sha = apply_edit(base, Path(src), work, tensor=spec["tensor"])
        if sha["all"] != spec["weights_sha256"]:
            raise ValueError(f"the changed matrices are not the ones that were scored: SHA-256 {sha['all']}")
        (work / "edit.json").write_text(json.dumps(
            {"schema": SCHEMA, "name": name, "base": spec["base"], "base_hf_id": spec["base_hf_id"],
             "base_revision": base.name, "edit": spec, "changed_tensors": {k: v for k, v in sha.items() if k != "all"}},
            indent=1) + "\n")
        work.rename(out)  # only a checked model gets its name
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "build"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--edit-file", type=Path, help="a local copy of the edit file (its hash is checked all the same)")
    a = ap.parse_args(argv)
    if a.action == "list":
        for n, p in serve.load_profiles().items():
            if p.get("edit"):
                print(f"{n:28s} from {p['edit']['base']:14s} {'ready' if serve.snapshot_dir(p) else 'NOT BUILT'}")
        return 0
    if not a.name:
        ap.error("build needs a model name")
    print(build(a.name, edit_file=a.edit_file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
