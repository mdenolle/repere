"""Expert-authored RCA evaluation datasets: layout, checksums, pinned downloads, assets.

Layout (``docs/rca_dataset_format.md``)::

    <root>/
      inputs/README.md
      inputs/questions.jsonl        what a model may see (never an answer)
      inputs/assets/...             MiniSEED, StationXML, CSV, JSONL, PNG, text, PDF
      scorer/answers.jsonl          reference answers, tolerances, gold evidence ids
      scorer/manifest.json          sha256 of every other file; dataset identity
      atlas/snapshot.example.json   (or snapshot.json) the knowledge-base state the
                                    cases were authored against
      validate.py                   stand-alone structural check (stdlib only)

The split between ``inputs/`` and ``scorer/`` is the isolation rule of the RCA
harness (``rca/inspect_tasks.public_view``) made physical: the solver side of
the runner opens ``inputs/`` only, and ``scorer/`` is read by the scorer.

Hosted copies live in a private Hugging Face dataset (expected:
``coszo-hub/rca-benchmark-private``). :func:`download_hf` refuses a moving
revision (a branch or tag) unless told otherwise, so every scored run names an
immutable commit. Nothing in this module uploads.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from . import SCHEMA_VERSION

QUESTIONS = "inputs/questions.jsonl"
ANSWERS = "scorer/answers.jsonl"
MANIFEST = "scorer/manifest.json"
ASSETS_DIR = "inputs/assets"
ATLAS_SNAPSHOTS = ("atlas/snapshot.json", "atlas/snapshot.example.json")

ASSET_KINDS = {
    "jsonl": {".jsonl"},
    "csv": {".csv"},
    "mseed": {".mseed", ".miniseed", ".ms"},
    "stationxml": {".xml"},
    "png": {".png"},
    "text": {".txt", ".md"},
    "pdf": {".pdf"},
    # numpy arrays (e.g. daily cross-correlation functions); loaded without pickle
    "npz": {".npz"},
}
IMAGE_KINDS = {"png"}

# Keys that would put a reference answer on the solver side of the wall.
FORBIDDEN_INPUT_KEYS = {
    "answer",
    "answers",
    "reference",
    "reference_answer",
    "gold",
    "gold_evidence_ids",
    "expert_evidence_ids",
    "tolerance",
    "should_abstain",
}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_HF_REPO = "coszo-hub/rca-benchmark-private"


class DatasetError(ValueError):
    """The dataset is malformed or does not match its manifest."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"{path}: not UTF-8: {exc}") from exc
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{i}: not JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise DatasetError(f"{path}:{i}: not a JSON object")
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def _safe_rel(rel: str) -> PurePosixPath:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts:
        raise DatasetError(f"asset path escapes the dataset: {rel!r}")
    return p


def asset_kind(path: str) -> str | None:
    suffix = PurePosixPath(path).suffix.lower()
    for kind, sfx in ASSET_KINDS.items():
        if suffix in sfx:
            return kind
    return None


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


MANIFEST_AREAS = ("inputs", "atlas", "scorer")
# Root-level files the manifest also covers when present (the bundled validator).
ROOT_MANIFEST_FILES = ("validate.py",)
# Never in the manifest, wherever they sit: a fresh-partition seed must be removable
# from a copy (the manifest's seed commitment lets its holder check a rebuild).
UNMANIFESTED_NAMES = {"FRESH_SEED"}



def _manifest_path_ok(rel: str, areas: tuple[str, ...]) -> bool:
    """A manifest entry must be validate.py or a plain relative path inside one of the covered areas:
    no absolute path, no "..", no backslash; anything else is never opened."""
    if rel in ROOT_MANIFEST_FILES:  # the one covered file at the dataset root
        return True
    p = PurePosixPath(rel)
    return (bool(rel) and "\\" not in rel and not p.is_absolute() and ".." not in p.parts
            and len(p.parts) > 1 and p.parts[0] in areas)


def _scan_covered(root: Path) -> tuple[list[Path], list[str]]:
    """Regular files the manifest covers, and the problems found on the way.

    Symlinks (files or directories, including the areas themselves) are never
    covered and are reported: a link can point a listed path at
    ``scorer/answers.jsonl`` or outside the dataset. Directory links are not
    followed. A regular file whose resolved path leaves its area is reported too.
    """
    root = Path(root)
    files: list[Path] = []
    problems: list[str] = []
    for sub in MANIFEST_AREAS:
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
                        # A hard link can alias scorer/answers.jsonl under inputs/.
                        problems.append(f"hard link not allowed: {rel}")
                    elif rel != MANIFEST and name not in UNMANIFESTED_NAMES:
                        files.append(p)
    for rel in ROOT_MANIFEST_FILES:
        p = root / rel
        if p.is_symlink():
            problems.append(f"symlink not allowed: {rel}")
        elif p.is_file():
            files.append(p)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix()), problems


def manifest_files(root: Path) -> list[Path]:
    """Every file the manifest covers.

    All regular files under inputs/, atlas/ and scorer/ plus the root-level
    ``validate.py``; never the manifest itself, a ``FRESH_SEED`` file, or a
    symlink (symlinks are skipped here and reported by :func:`validate_dataset`).
    """
    return _scan_covered(root)[0]


def _answer_field_names(question: dict[str, Any]) -> set[str] | None:
    """Field names declared in ``answer_format.fields`` (a name->type dict or a list)."""
    fields = (question.get("answer_format") or {}).get("fields")
    if fields is None:
        return None
    if isinstance(fields, dict):
        return set(fields)
    return {f.get("name") if isinstance(f, dict) else f for f in fields}


def _asset_escapes(root: Path, rel: PurePosixPath) -> str | None:
    """Why an asset path is unsafe on disk (a symlink on the way, or it resolves
    outside ``inputs/assets/``), or None. ``rel`` has already passed :func:`_safe_rel`."""
    p = root / rel
    cur = p
    while cur != root:
        if cur.is_symlink():
            return f"symlink not allowed: {cur.relative_to(root).as_posix()}"
        cur = cur.parent
    if p.exists() and not p.resolve().is_relative_to(root.resolve() / ASSETS_DIR):
        return f"asset resolves outside {ASSETS_DIR}/: {rel}"
    if p.is_file() and p.stat().st_nlink > 1:
        return f"hard link not allowed: {rel}"
    return None


def build_manifest(
    root: Path,
    *,
    dataset_id: str,
    version: str,
    synthetic: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``scorer/manifest.json`` with the sha256 of every covered file."""
    root = Path(root)
    questions = read_jsonl(root / QUESTIONS)
    files = [
        {"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in manifest_files(root)
    ]
    splits: dict[str, int] = {}
    for q in questions:
        splits[q.get("split", "dev")] = splits.get(q.get("split", "dev"), 0) + 1
    manifest = {
        "schema": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "version": version,
        "synthetic": synthetic,
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "n_questions": len(questions),
        "splits": splits,
        "files": files,
        **(extra or {}),
    }
    (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def content_digest(manifest: dict[str, Any]) -> str:
    """One sha256 over the (path, sha256) list: identifies the content, not the build time."""
    blob = "\n".join(f"{f['path']}\t{f['sha256']}" for f in sorted(manifest["files"], key=lambda f: f["path"]))
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_dataset(root: Path, *, check_hashes: bool = True) -> list[str]:
    """Structural and checksum problems, as a list of messages (empty = valid)."""
    root = Path(root)
    errs: list[str] = []
    for rel in (QUESTIONS, ANSWERS, MANIFEST):
        if not (root / rel).is_file():
            errs.append(f"missing {rel}")
    if errs:
        return errs
    try:
        questions = read_jsonl(root / QUESTIONS)
        answers = read_jsonl(root / ANSWERS)
        manifest = json.loads((root / MANIFEST).read_text())
    except (DatasetError, json.JSONDecodeError) as exc:
        return [str(exc)]

    qids = [q.get("id") for q in questions]
    aids = [a.get("id") for a in answers]
    if None in qids or len(set(qids)) != len(qids):
        errs.append("questions.jsonl: every row needs a unique id")
    if None in aids or len(set(aids)) != len(aids):
        errs.append("answers.jsonl: every row needs a unique id")
    if set(qids) != set(aids):
        errs.append(
            f"question and answer ids differ: only in questions {sorted(set(qids) - set(aids), key=str)}, "
            f"only in answers {sorted(set(aids) - set(qids), key=str)}"
        )
    for q in questions:
        leaked = FORBIDDEN_INPUT_KEYS & set(q)
        if leaked:
            errs.append(f"{q.get('id')}: answer-side keys in inputs/questions.jsonl: {sorted(leaked)}")
        for key in ("question", "task_type", "parent_id"):
            if not q.get(key):
                errs.append(f"{q.get('id')}: missing {key!r}")
        for a in q.get("assets") or []:
            try:
                rel = _safe_rel(a["path"])
            except (DatasetError, KeyError) as exc:
                errs.append(f"{q.get('id')}: {exc}")
                continue
            if not str(rel).startswith(ASSETS_DIR + "/"):
                errs.append(f"{q.get('id')}: asset outside {ASSETS_DIR}/: {rel}")
            kind = a.get("kind") or asset_kind(str(rel))
            if kind not in ASSET_KINDS:
                errs.append(f"{q.get('id')}: unsupported asset kind {kind!r} for {rel}")
            escape = _asset_escapes(root, rel)
            if escape:
                errs.append(f"{q.get('id')}: {escape}")
                continue
            p = root / rel
            if not p.is_file():
                errs.append(f"{q.get('id')}: asset not found: {rel}")
            elif check_hashes and a.get("sha256") and sha256_file(p) != a["sha256"]:
                errs.append(f"{q.get('id')}: sha256 mismatch for {rel}")

    qmap = {q.get("id"): q for q in questions}
    for a in answers:
        q = qmap.get(a.get("id"))
        names = _answer_field_names(q) if q else None
        ref = a.get("reference")
        if names is not None and isinstance(ref, dict):
            unknown = sorted(set(ref) - names)
            if unknown:
                errs.append(f"{a.get('id')}: reference keys not in answer_format.fields: {unknown}")

    covered, problems = _scan_covered(root)
    errs += problems
    if check_hashes:
        listed = {f["path"]: f["sha256"] for f in manifest.get("files", [])}
        present = {p.relative_to(root).as_posix() for p in covered}
        for rel, sha in listed.items():
            if not _manifest_path_ok(rel, MANIFEST_AREAS):
                errs.append(f"manifest lists a path outside {', '.join(f'{a}/' for a in MANIFEST_AREAS)}: {rel}")
                continue
            p = root / rel
            if p.is_symlink():
                errs.append(f"manifest lists a symlink: {rel}")
            elif not p.is_file():
                errs.append(f"manifest lists a missing file: {rel}")
            elif sha256_file(p) != sha:
                errs.append(f"manifest sha256 mismatch: {rel}")
        for rel in sorted(present - set(listed)):
            errs.append(f"file not in manifest: {rel}")
    if manifest.get("n_questions") not in (None, len(questions)):
        errs.append(f"manifest n_questions={manifest.get('n_questions')} but {len(questions)} rows")
    return errs


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class DatasetProvenance:
    dataset_id: str
    version: str
    source: str  # "local" | "hf"
    root: str
    synthetic: bool
    n_questions: int
    content_sha256: str
    manifest_sha256: str
    hf_repo: str | None = None
    hf_revision: str | None = None
    atlas_snapshot: dict[str, Any] | None = None
    loaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RCADataset:
    """The solver-side view of a dataset: questions and assets, never answers.

    Reference answers are reached only through :meth:`reference_answers`, which
    the scorer calls; nothing on the prompt path does.
    """

    def __init__(self, root: Path, *, provenance: DatasetProvenance, questions: list[dict[str, Any]]):
        self.root = Path(root)
        self.provenance = provenance
        self.questions = questions

    def __len__(self) -> int:
        return len(self.questions)

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {q["id"]: q for q in self.questions}

    def asset_path(self, asset: dict[str, Any]) -> Path:
        """The real path of an existing asset, which must resolve inside ``inputs/assets/``."""
        rel = _safe_rel(asset["path"])
        try:
            p = (self.root / rel).resolve(strict=True)
        except OSError as exc:
            raise DatasetError(f"asset not found: {rel}") from exc
        if not p.is_relative_to((self.root / ASSETS_DIR).resolve()):
            raise DatasetError(f"asset resolves outside {ASSETS_DIR}/: {rel}")
        if p.stat().st_nlink > 1:
            raise DatasetError(f"hard link not allowed: {rel}")
        return p

    def reference_answers(self) -> dict[str, dict[str, Any]]:
        """Scorer side only."""
        return {a["id"]: a for a in read_jsonl(self.root / ANSWERS)}

    def atlas_snapshot(self) -> dict[str, Any] | None:
        return self.provenance.atlas_snapshot

    def filter(self, *, ids: list[str] | None = None, split: str | None = None) -> RCADataset:
        qs = [
            q
            for q in self.questions
            if (not ids or q["id"] in ids) and (not split or q.get("split", "dev") == split)
        ]
        return RCADataset(self.root, provenance=self.provenance, questions=qs)


def load_local(root: Path | str, *, verify: bool = True, source: str = "local", **prov: Any) -> RCADataset:
    """Load a dataset directory; with ``verify`` every checksum is checked first."""
    root = Path(root).expanduser().resolve()
    if verify:
        errs = validate_dataset(root)
        if errs:
            raise DatasetError(f"{root} failed validation:\n  " + "\n  ".join(errs))
    manifest = json.loads((root / MANIFEST).read_text())
    snap = None
    for rel in ATLAS_SNAPSHOTS:
        if (root / rel).is_file():
            snap = json.loads((root / rel).read_text())
            snap["_path"] = rel
            break
    provenance = DatasetProvenance(
        dataset_id=manifest.get("dataset_id", root.name),
        version=manifest.get("version", "unversioned"),
        source=source,
        root=str(root),
        synthetic=bool(manifest.get("synthetic", False)),
        n_questions=int(manifest.get("n_questions", 0)),
        content_sha256=content_digest(manifest),
        manifest_sha256=sha256_file(root / MANIFEST),
        atlas_snapshot=snap,
        **prov,
    )
    return RCADataset(root, provenance=provenance, questions=read_jsonl(root / QUESTIONS))


def download_hf(
    repo_id: str = DEFAULT_HF_REPO,
    *,
    revision: str,
    local_dir: Path | str | None = None,
    allow_mutable_revision: bool = False,
    token: str | None = None,
) -> tuple[Path, str]:
    """Download a private dataset snapshot at an immutable revision; return (path, commit).

    ``revision`` must be a 40-hex commit SHA unless ``allow_mutable_revision``
    (then the resolved commit is returned and must be recorded). The token
    comes from ``token`` or ``HF_TOKEN``; it is never logged. The default
    destination is ``$REPERE_EVAL_DATA_DIR/hf/<repo>/<commit>``.
    """
    if not HEX40.match(revision or "") and not allow_mutable_revision:
        raise DatasetError(
            f"revision {revision!r} is not a commit SHA; pin an immutable revision "
            "(or pass allow_mutable_revision=True for exploration only)"
        )
    from huggingface_hub import HfApi, snapshot_download

    tok = token or os.environ.get("HF_TOKEN") or None
    info = HfApi().dataset_info(repo_id, revision=revision, token=tok)
    commit = info.sha
    base = Path(local_dir) if local_dir else _eval_data_dir() / "hf" / repo_id.replace("/", "--") / commit
    # A private snapshot holds reference answers: owner-only, like run directories.
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(base, 0o700)
    path = snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=commit, local_dir=str(base), token=tok
    )
    _restrict_tree(Path(path))
    return Path(path), commit


def _restrict_tree(top: Path) -> None:
    """chmod a downloaded tree to owner-only (dirs 0700, files 0600); links are left alone."""
    if top.is_symlink() or not top.is_dir():
        return
    os.chmod(top, 0o700)
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        for name in dirnames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                os.chmod(p, 0o700)
        for name in filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                os.chmod(p, 0o600)


def load_hf(repo_id: str = DEFAULT_HF_REPO, *, revision: str, **kw: Any) -> RCADataset:
    path, commit = download_hf(repo_id, revision=revision, **kw)
    return load_local(path, source="hf", hf_repo=repo_id, hf_revision=commit)


def _eval_data_dir() -> Path:
    v = os.environ.get("REPERE_EVAL_DATA_DIR")
    if v:
        return Path(v)
    return Path(__file__).resolve().parents[4] / "data" / "private"


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


@dataclass
class RenderedAsset:
    """An asset as it reaches the model: text, or an image the model may or may not accept."""

    path: str
    kind: str
    text: str | None = None
    image_data_uri: str | None = None
    note: str | None = None


def load_asset(path: Path, kind: str | None = None) -> Any:
    """Parse an asset into a Python object (Stream, Inventory, DataFrame, bytes, str, rows)."""
    path = Path(path)
    kind = kind or asset_kind(path.name)
    if kind == "jsonl":
        return read_jsonl(path)
    if kind == "csv":
        import pandas as pd

        return pd.read_csv(path, comment="#")
    if kind == "mseed":
        from obspy import read

        return read(str(path), format="MSEED")
    if kind == "stationxml":
        from obspy import read_inventory

        return read_inventory(str(path), format="STATIONXML")
    if kind == "png":
        return path.read_bytes()
    if kind == "text":
        return path.read_text(encoding="utf-8")
    if kind == "pdf":
        from pypdf import PdfReader

        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if kind == "npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    raise DatasetError(f"unsupported asset kind {kind!r} for {path}")


def render_asset(path: Path, rel: str, kind: str | None = None, *, max_chars: int = 6000) -> RenderedAsset:
    """The text (or image) a model receives for one asset.

    The text renderings are what a scientist would see on first inspection,
    no more: ``print(stream)`` for MiniSEED, a channel-epoch listing for
    StationXML, the file itself for CSV/JSONL/text, extracted text for PDF.
    No rendering computes an answer (no gap search, no fit).
    """
    kind = kind or asset_kind(rel)
    obj = load_asset(path, kind)
    if kind == "png":
        uri = "data:image/png;base64," + base64.b64encode(obj).decode()
        return RenderedAsset(rel, kind, image_data_uri=uri)
    if kind == "mseed":
        lines = [f"{len(obj)} trace segment(s):"]
        for tr in obj:
            s = tr.stats
            lines.append(
                f"{tr.id} | {s.starttime.isoformat()}Z - {s.endtime.isoformat()}Z | "
                f"{s.sampling_rate:g} Hz, {s.npts} samples"
            )
        text = "\n".join(lines)
    elif kind == "stationxml":
        lines = []
        for net in obj:
            for sta in net:
                for ch in sta:
                    sensor = ch.sensor.description if ch.sensor else None
                    end = ch.end_date.isoformat() if ch.end_date else "open"
                    lines.append(
                        f"{net.code}.{sta.code}.{ch.location_code}.{ch.code} "
                        f"{ch.start_date.isoformat()} -> {end} | {ch.sample_rate:g} Hz | sensor: {sensor}"
                    )
        text = "Channel epochs:\n" + "\n".join(lines)
    elif kind == "csv":
        text = Path(path).read_text(encoding="utf-8")
    elif kind == "jsonl":
        text = Path(path).read_text(encoding="utf-8")
    elif kind == "npz":
        # What `numpy.load` would show: array names, shapes, types, value ranges.
        import numpy as np

        lines = [f"numpy archive {Path(rel).name} with {len(obj)} array(s):"]
        for k, v in obj.items():
            if v.dtype.kind in "fiu" and v.size:
                finite = v[np.isfinite(v)] if v.dtype.kind == "f" else v
                rng = (f", min {finite.min():.4g}, max {finite.max():.4g}" if finite.size else ", all NaN")
                nan = f", {int(v.size - finite.size)} NaN" if v.dtype.kind == "f" else ""
                lines.append(f"  {k}: shape {v.shape}, {v.dtype}{rng}{nan}")
            else:
                lines.append(f"  {k}: shape {v.shape}, {v.dtype}, value {v.tolist() if v.size < 8 else '...'}")
        text = "\n".join(lines)
    else:
        text = str(obj)
    note = None
    if len(text) > max_chars:
        note = f"truncated from {len(text)} to {max_chars} characters"
        text = text[:max_chars] + "\n[... truncated ...]"
    return RenderedAsset(rel, kind, text=text, note=note)


__all__ = [
    "ANSWERS",
    "ASSET_KINDS",
    "DEFAULT_HF_REPO",
    "DatasetError",
    "DatasetProvenance",
    "MANIFEST",
    "QUESTIONS",
    "RCADataset",
    "RenderedAsset",
    "build_manifest",
    "manifest_files",
    "content_digest",
    "download_hf",
    "load_asset",
    "load_hf",
    "load_local",
    "read_jsonl",
    "render_asset",
    "sha256_file",
    "validate_dataset",
    "write_jsonl",
]
