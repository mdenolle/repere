"""RCA benchmark dataset layer: layout, manifest, validation, loading, assets.

Covers ``repere_suites.rca.bench.dataset``, ``repere_suites.rca.bench.fixture`` and
the stand-alone ``templates/validate.py``. Everything is built into ``tmp_path``;
nothing touches the network or a GPU. Tests that build the synthetic fixture
need obspy, numpy and matplotlib and skip cleanly when those are absent.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from repere_suites.rca.bench import dataset as ds

TEMPLATE_VALIDATE = (
    Path(ds.__file__).resolve().parent / "templates" / "validate.py"
)

EXPECTED_IDS = {
    "rca-syn-deployment-001",
    "rca-syn-clockdrift-001",
    "rca-syn-missing-001",
    "rca-syn-calfigure-001",
    "rca-syn-abstain-001",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _need_fixture_deps() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("obspy")
    pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def dev_fixture(tmp_path_factory) -> tuple[Path, dict]:
    """One dev build per module; tests copy it before mutating."""
    _need_fixture_deps()
    from repere_suites.rca.bench.fixture import build_dataset

    out = tmp_path_factory.mktemp("rca_dev") / "ds"
    manifest = build_dataset(out, partition="dev")
    return out, manifest


@pytest.fixture
def dev_copy(dev_fixture, tmp_path) -> Path:
    src, _ = dev_fixture
    dst = tmp_path / "copy"
    shutil.copytree(src, dst)
    return dst


def _run_template(root: Path) -> subprocess.CompletedProcess:
    """Run the dataset's own validate.py in isolated mode (no repo on sys.path)."""
    script = root / "validate.py"
    if not script.is_file():
        script = TEMPLATE_VALIDATE
    return subprocess.run(
        [sys.executable, "-I", str(script), str(root)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(root.parent),
    )


def _rewrite_questions(root: Path, mutate) -> None:
    rows = ds.read_jsonl(root / ds.QUESTIONS)
    mutate(rows)
    ds.write_jsonl(root / ds.QUESTIONS, rows)


def _tiny_dataset(root: Path) -> Path:
    """A one-question text-only dataset (no obspy needed)."""
    asset = root / ds.ASSETS_DIR / "q1" / "note.txt"
    asset.parent.mkdir(parents=True)
    asset.write_text("SYNTHETIC note\n")
    ds.write_jsonl(
        root / ds.QUESTIONS,
        [
            {
                "id": "q1",
                "parent_id": "q1",
                "task_type": "t",
                "question": "What?",
                "assets": [
                    {
                        "path": f"{ds.ASSETS_DIR}/q1/note.txt",
                        "kind": "text",
                        "sha256": ds.sha256_file(asset),
                    }
                ],
            }
        ],
    )
    ds.write_jsonl(root / ds.ANSWERS, [{"id": "q1", "reference": {"x": 1}}])
    ds.build_manifest(root, dataset_id="tiny", version="v0", synthetic=True)
    return root


# ---------------------------------------------------------------------------
# Building and validating the dev fixture
# ---------------------------------------------------------------------------


def test_dev_fixture_layout_and_validates(dev_fixture):
    root, manifest = dev_fixture
    for rel in (ds.QUESTIONS, ds.ANSWERS, ds.MANIFEST, "inputs/README.md",
                "atlas/snapshot.example.json", "validate.py"):
        assert (root / rel).is_file(), rel
    assert ds.validate_dataset(root) == []
    assert manifest["n_questions"] == 5
    assert manifest["synthetic"] is True
    assert manifest["splits"] == {"dev": 5}
    assert manifest["seed"]["public"] is True
    qs = ds.read_jsonl(root / ds.QUESTIONS)
    assert {q["id"] for q in qs} == EXPECTED_IDS
    # questions never carry answer-side keys; every asset hash is filled in
    for q in qs:
        assert not (ds.FORBIDDEN_INPUT_KEYS & set(q))
        for a in q["assets"]:
            assert a["sha256"] == ds.sha256_file(root / a["path"])
    # the manifest covers exactly the covered files
    listed = {f["path"] for f in manifest["files"]}
    assert listed == {p.relative_to(root).as_posix() for p in ds.manifest_files(root)}
    assert ds.MANIFEST not in listed
    # the bundled validator is checksummed too (#11)
    assert "validate.py" in listed


def test_dev_fixture_asset_kinds(dev_fixture):
    root, _ = dev_fixture
    kinds = {
        q["id"]: sorted(a["kind"] for a in q["assets"])
        for q in ds.read_jsonl(root / ds.QUESTIONS)
    }
    assert kinds == {
        "rca-syn-deployment-001": ["stationxml"],
        "rca-syn-clockdrift-001": ["csv"],
        "rca-syn-missing-001": ["mseed"],
        "rca-syn-calfigure-001": ["png"],
        "rca-syn-abstain-001": [],
    }


def test_build_refuses_nonempty_without_overwrite(dev_copy):
    from repere_suites.rca.bench.fixture import build_dataset

    with pytest.raises(FileExistsError):
        build_dataset(dev_copy, partition="dev")
    m = build_dataset(dev_copy, partition="dev", overwrite=True)
    assert m["n_questions"] == 5
    assert ds.validate_dataset(dev_copy) == []


def test_two_builds_are_byte_reproducible(dev_fixture, tmp_path):
    _need_fixture_deps()
    from repere_suites.rca.bench.fixture import build_dataset

    root1, m1 = dev_fixture
    m2 = build_dataset(tmp_path / "again", partition="dev")
    assert ds.content_digest(m1) == ds.content_digest(m2)
    f1 = {f["path"]: f["sha256"] for f in m1["files"]}
    f2 = {f["path"]: f["sha256"] for f in m2["files"]}
    assert f1 == f2


# ---------------------------------------------------------------------------
# Tampering: each fails both validators
# ---------------------------------------------------------------------------


def _tamper_asset(root: Path) -> None:
    p = next((root / ds.ASSETS_DIR).rglob("*.csv"))
    p.write_bytes(p.read_bytes() + b"2099-01-01T00:00:00.000Z,2099-01-01T00:00:01.000Z\n")


def _tamper_answers(root: Path) -> None:
    rows = ds.read_jsonl(root / ds.ANSWERS)
    rows[0]["reference"] = {"sensor": "WRONG"}
    ds.write_jsonl(root / ds.ANSWERS, rows)


def _add_unlisted(root: Path) -> None:
    (root / ds.ASSETS_DIR / "smuggled.txt").write_text("not in the manifest\n")


def _add_unlisted_scorer(root: Path) -> None:
    (root / "scorer" / "notes.txt").write_text("extra\n")


def _forbidden_key(root: Path) -> None:
    def m(rows):
        rows[0]["reference_answer"] = {"sensor": "SYNTH-OBS-120"}

    _rewrite_questions(root, m)


def _forbidden_gold(root: Path) -> None:
    def m(rows):
        rows[-1]["gold_evidence_ids"] = ["doc:x"]

    _rewrite_questions(root, m)


def _traversal(root: Path) -> None:
    def m(rows):
        q = next(r for r in rows if r["assets"])
        q["assets"][0]["path"] = "inputs/assets/../../scorer/answers.jsonl"
        q["assets"][0]["sha256"] = None

    _rewrite_questions(root, m)


def _absolute(root: Path) -> None:
    def m(rows):
        q = next(r for r in rows if r["assets"])
        q["assets"][0]["path"] = str((root / ds.ANSWERS).resolve())
        q["assets"][0]["sha256"] = None

    _rewrite_questions(root, m)


def _outside_assets(root: Path) -> None:
    def m(rows):
        q = next(r for r in rows if r["assets"])
        q["assets"][0]["path"] = "scorer/answers.jsonl"
        q["assets"][0]["sha256"] = None

    _rewrite_questions(root, m)


def _delete_answer_row(root: Path) -> None:
    rows = ds.read_jsonl(root / ds.ANSWERS)
    ds.write_jsonl(root / ds.ANSWERS, rows[1:])


def _delete_listed(root: Path) -> None:
    (root / "atlas" / "snapshot.example.json").unlink()


def _missing_answers_file(root: Path) -> None:
    (root / ds.ANSWERS).unlink()


TAMPERS = {
    "asset_bytes": _tamper_asset,
    "answers_file": _tamper_answers,
    "unlisted_input_file": _add_unlisted,
    "unlisted_scorer_file": _add_unlisted_scorer,
    "forbidden_key_reference_answer": _forbidden_key,
    "forbidden_key_gold": _forbidden_gold,
    "path_traversal": _traversal,
    "absolute_path": _absolute,
    "asset_outside_assets_dir": _outside_assets,
    "answer_row_missing": _delete_answer_row,
    "listed_file_deleted": _delete_listed,
    "answers_file_missing": _missing_answers_file,
}


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_tampering_fails_validate_dataset(dev_copy, name):
    TAMPERS[name](dev_copy)
    errs = ds.validate_dataset(dev_copy)
    assert errs, f"{name}: tampered dataset passed validation"
    with pytest.raises(ds.DatasetError):
        ds.load_local(dev_copy)


def test_tamper_messages_are_specific(dev_copy):
    _tamper_asset(dev_copy)
    errs = ds.validate_dataset(dev_copy)
    assert any(": sha256 mismatch for " in e and e.endswith(".csv") for e in errs)
    assert any(e.startswith("manifest sha256 mismatch") for e in errs)
    _add_unlisted(dev_copy)
    assert f"file not in manifest: {ds.ASSETS_DIR}/smuggled.txt" in ds.validate_dataset(dev_copy)


def test_path_traversal_message(dev_copy):
    _traversal(dev_copy)
    errs = ds.validate_dataset(dev_copy)
    assert any("escapes the dataset" in e for e in errs)


def test_check_hashes_false_skips_checksums_only(dev_copy):
    _tamper_answers(dev_copy)
    assert ds.validate_dataset(dev_copy, check_hashes=False) == []
    _forbidden_key(dev_copy)
    assert ds.validate_dataset(dev_copy, check_hashes=False)


# ---------------------------------------------------------------------------
# templates/validate.py agrees with validate_dataset
# ---------------------------------------------------------------------------


def test_template_is_copied_verbatim(dev_fixture):
    root, _ = dev_fixture
    assert (root / "validate.py").read_bytes() == TEMPLATE_VALIDATE.read_bytes()


def test_template_passes_good_dataset(dev_fixture):
    root, _ = dev_fixture
    r = _run_template(root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "valid" in r.stdout


def test_template_default_root_is_its_own_directory(dev_fixture):
    root, _ = dev_fixture
    r = subprocess.run([sys.executable, "-I", str(root / "validate.py")],
                       capture_output=True, text=True, timeout=120, cwd="/")
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_template_agrees_on_bad_datasets(dev_copy, name):
    TAMPERS[name](dev_copy)
    py_errs = ds.validate_dataset(dev_copy)
    r = _run_template(dev_copy)
    assert bool(py_errs) == (r.returncode != 0), (name, py_errs, r.stdout, r.stderr)
    assert r.returncode == 1


def test_template_agrees_on_tiny_dataset(tmp_path):
    root = _tiny_dataset(tmp_path / "tiny")
    assert ds.validate_dataset(root) == []
    assert _run_template(root).returncode == 0
    (root / ds.ASSETS_DIR / "q1" / "note.txt").write_text("changed\n")
    assert ds.validate_dataset(root)
    assert _run_template(root).returncode == 1


def test_template_rules_mirror_module_constants():
    """The template is stdlib-only, so it duplicates constants; keep them in step."""
    g: dict = {"__name__": "validate_template"}
    exec(compile(TEMPLATE_VALIDATE.read_text(), str(TEMPLATE_VALIDATE), "exec"), g)
    assert g["FORBIDDEN"] == ds.FORBIDDEN_INPUT_KEYS
    flat = {sfx: kind for kind, sfxs in ds.ASSET_KINDS.items() for sfx in sfxs}
    assert g["KINDS"] == flat


# ---------------------------------------------------------------------------
# load_local and the solver/scorer wall
# ---------------------------------------------------------------------------


def test_load_local_provenance(dev_fixture):
    root, manifest = dev_fixture
    d = ds.load_local(root)
    p = d.provenance
    assert p.dataset_id == "rca-dev-fixture-synthetic"
    assert p.version == "v0.1"
    assert p.source == "local"
    assert p.root == str(root.resolve())
    assert p.synthetic is True
    assert p.n_questions == 5 == len(d)
    assert p.content_sha256 == ds.content_digest(manifest)
    assert p.manifest_sha256 == ds.sha256_file(root / ds.MANIFEST)
    assert p.hf_repo is None and p.hf_revision is None
    assert p.atlas_snapshot is not None
    assert p.atlas_snapshot["_path"] == "atlas/snapshot.example.json"
    assert p.atlas_snapshot["synthetic"] is True
    assert "documents" not in p.atlas_snapshot
    assert d.atlas_snapshot() is p.atlas_snapshot
    assert p.loaded_at
    dd = p.to_dict()
    assert dd["content_sha256"] == p.content_sha256
    json.dumps(dd)  # serialisable


def test_load_local_extra_provenance(dev_fixture):
    root, _ = dev_fixture
    d = ds.load_local(root, source="hf", hf_repo="org/x", hf_revision="a" * 40)
    assert d.provenance.source == "hf"
    assert d.provenance.hf_repo == "org/x"
    assert d.provenance.hf_revision == "a" * 40


def test_reference_answers_only_via_method(dev_fixture):
    root, _ = dev_fixture
    d = ds.load_local(root)
    # the solver-side view carries no answer-side key anywhere
    for q in d.questions:
        assert not (ds.FORBIDDEN_INPUT_KEYS & set(q))
    blob = json.dumps(d.questions)
    assert "SYNTH-OBS-120" not in blob  # the deployment answer
    assert not any("answer" in k.lower() and k != "answer_instructions" and k != "answer_format"
                   for k in vars(d))
    refs = d.reference_answers()
    assert set(refs) == EXPECTED_IDS
    assert refs["rca-syn-deployment-001"]["reference"] == {
        "sensor": "SYNTH-OBS-120", "epoch_number": 2}
    assert refs["rca-syn-abstain-001"]["should_abstain"] is True
    assert refs["rca-syn-missing-001"]["reference"]["n_missing"] == 750


def test_filter_and_by_id(dev_fixture):
    root, _ = dev_fixture
    d = ds.load_local(root)
    assert set(d.by_id()) == EXPECTED_IDS
    sub = d.filter(ids=["rca-syn-missing-001"])
    assert [q["id"] for q in sub.questions] == ["rca-syn-missing-001"]
    assert sub.provenance is d.provenance
    assert len(d.filter(split="dev")) == 5
    assert len(d.filter(split="test")) == 0


def test_asset_path_rejects_traversal(dev_fixture):
    root, _ = dev_fixture
    d = ds.load_local(root)
    with pytest.raises(ds.DatasetError):
        d.asset_path({"path": "../outside.txt"})
    with pytest.raises(ds.DatasetError):
        d.asset_path({"path": "/etc/passwd"})


def test_load_local_verify_false_skips_validation(dev_copy):
    _tamper_answers(dev_copy)
    with pytest.raises(ds.DatasetError):
        ds.load_local(dev_copy)
    d = ds.load_local(dev_copy, verify=False)
    assert len(d) == 5


# ---------------------------------------------------------------------------
# render_asset, every kind
# ---------------------------------------------------------------------------


def _asset_of(root: Path, kind: str) -> tuple[Path, str]:
    for q in ds.read_jsonl(root / ds.QUESTIONS):
        for a in q["assets"]:
            if a["kind"] == kind:
                return root / a["path"], a["path"]
    raise AssertionError(f"no {kind} asset")


def test_render_mseed_two_segments(dev_fixture):
    root, _ = dev_fixture
    path, rel = _asset_of(root, "mseed")
    r = ds.render_asset(path, rel)
    assert r.kind == "mseed" and r.image_data_uri is None
    lines = r.text.splitlines()
    assert lines[0] == "2 trace segment(s):"
    assert len(lines) == 3
    assert all(line.startswith("XX.SYN01..HHZ | ") for line in lines[1:])
    assert all("50 Hz" in line for line in lines[1:])
    # the first segment holds the 12000 samples before the gap
    assert "12000 samples" in lines[1]
    assert "2024-05-01T00:00:00" in lines[1]


def test_render_stationxml_three_epochs(dev_fixture):
    root, _ = dev_fixture
    path, rel = _asset_of(root, "stationxml")
    r = ds.render_asset(path, rel)
    lines = r.text.splitlines()
    assert lines[0] == "Channel epochs:"
    assert len(lines) == 4
    assert all(line.startswith("XX.SYN01..HHZ ") for line in lines[1:])
    for sensor in ("SYNTH-OBS-60", "SYNTH-OBS-120", "SYNTH-SP-2"):
        assert sum(sensor + " " in line for line in lines) == 1
    assert "2020-08-20T00:00:00" in r.text
    assert "100 Hz" in r.text


def test_render_csv_is_file_text(dev_fixture):
    root, _ = dev_fixture
    path, rel = _asset_of(root, "csv")
    r = ds.render_asset(path, rel)
    assert r.kind == "csv"
    assert r.text == path.read_text(encoding="utf-8")
    assert "reference_time_utc,station_time_utc" in r.text
    assert r.note is None


def test_render_png_data_uri(dev_fixture):
    root, _ = dev_fixture
    path, rel = _asset_of(root, "png")
    r = ds.render_asset(path, rel)
    assert r.kind == "png" and r.text is None
    prefix = "data:image/png;base64,"
    assert r.image_data_uri.startswith(prefix)
    raw = base64.b64decode(r.image_data_uri[len(prefix):])
    assert raw == path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_text_and_jsonl(tmp_path):
    t = tmp_path / "notes.md"
    t.write_text("# SYNTHETIC\nline two\n")
    r = ds.render_asset(t, "inputs/assets/x/notes.md")
    assert r.kind == "text" and r.text == "# SYNTHETIC\nline two\n"

    j = tmp_path / "rows.jsonl"
    ds.write_jsonl(j, [{"a": 1}, {"b": "two"}])
    r = ds.render_asset(j, "inputs/assets/x/rows.jsonl")
    assert r.kind == "jsonl"
    assert r.text == j.read_text()
    assert ds.load_asset(j) == [{"a": 1}, {"b": "two"}]


def test_render_text_truncation(tmp_path):
    t = tmp_path / "long.txt"
    t.write_text("x" * 100)
    r = ds.render_asset(t, "inputs/assets/long.txt", max_chars=10)
    assert r.text.startswith("x" * 10) and "truncated" in r.text
    assert r.note == "truncated from 100 to 10 characters"


def test_render_pdf(tmp_path):
    pytest.importorskip("pypdf")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf = tmp_path / "report.pdf"
    with PdfPages(pdf) as pages:
        fig = plt.figure(figsize=(4, 3))
        fig.text(0.1, 0.5, "SYNTHETIC calibration sheet")
        pages.savefig(fig)
        plt.close(fig)
    r = ds.render_asset(pdf, "inputs/assets/x/report.pdf")
    assert r.kind == "pdf" and r.image_data_uri is None
    assert "SYNTHETIC" in r.text and "calibration" in r.text


def test_asset_kind_and_unsupported(tmp_path):
    assert ds.asset_kind("a/b.MSEED") == "mseed"
    assert ds.asset_kind("a/b.xml") == "stationxml"
    assert ds.asset_kind("a/b.bin") is None
    p = tmp_path / "x.bin"
    p.write_bytes(b"\0")
    with pytest.raises(ds.DatasetError):
        ds.load_asset(p)


# ---------------------------------------------------------------------------
# download_hf: pinned revisions only, never a network call in tests
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_hf(monkeypatch):
    calls: list = []

    class _Api:
        def dataset_info(self, *a, **k):
            calls.append(("dataset_info", a, k))
            return types.SimpleNamespace(sha="b" * 40)

    def _snapshot_download(**k):
        calls.append(("snapshot_download", (), k))
        return k["local_dir"]

    mod = types.ModuleType("huggingface_hub")
    mod.HfApi = _Api
    mod.snapshot_download = _snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return calls


@pytest.mark.parametrize("rev", ["main", "v1.0", "refs/pr/1", "", "a" * 39, "A" * 40, "g" * 40])
def test_download_hf_refuses_mutable_revision(fake_hf, rev):
    with pytest.raises(ds.DatasetError, match="not a commit SHA"):
        ds.download_hf("org/private", revision=rev)
    assert fake_hf == []


def test_download_hf_pinned_uses_resolved_commit(fake_hf, tmp_path, monkeypatch):
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    sha = "c" * 40
    path, commit = ds.download_hf("org/private", revision=sha)
    assert commit == "b" * 40  # the commit the hub resolved, recorded verbatim
    assert path == tmp_path / "hf" / "org--private" / commit
    names = [c[0] for c in fake_hf]
    assert names == ["dataset_info", "snapshot_download"]
    assert fake_hf[0][2]["revision"] == sha
    assert fake_hf[1][2]["revision"] == commit
    assert fake_hf[1][2]["repo_type"] == "dataset"


def test_download_hf_mutable_allowed_explicitly(fake_hf, tmp_path):
    path, commit = ds.download_hf("org/private", revision="main", local_dir=tmp_path / "d",
                                  allow_mutable_revision=True)
    assert commit == "b" * 40
    assert path == tmp_path / "d"


# ---------------------------------------------------------------------------
# Regressions for fixed source defects
# ---------------------------------------------------------------------------


def test_symlinked_asset_escaping_inputs_fails(dev_copy):
    link = dev_copy / ds.ASSETS_DIR / "leak.jsonl"
    link.symlink_to(Path("..") / ".." / ds.ANSWERS)

    def m(rows):
        rows[0]["assets"].append({"path": f"{ds.ASSETS_DIR}/leak.jsonl", "kind": "jsonl",
                                  "sha256": ds.sha256_file(link)})

    _rewrite_questions(dev_copy, m)
    ds.build_manifest(dev_copy, dataset_id="x", version="v", synthetic=True)
    errs = ds.validate_dataset(dev_copy)
    assert errs, "symlinked asset resolving into scorer/ was accepted"
    assert any("symlink not allowed" in e for e in errs)
    assert _run_template(dev_copy).returncode == 1
    with pytest.raises(ds.DatasetError):
        ds.load_local(dev_copy)


def test_duplicate_answer_ids_fail(dev_copy):
    rows = ds.read_jsonl(dev_copy / ds.ANSWERS)
    dup = dict(rows[0], reference={"sensor": "OTHER", "epoch_number": 9})
    ds.write_jsonl(dev_copy / ds.ANSWERS, rows + [dup])
    ds.build_manifest(dev_copy, dataset_id="x", version="v", synthetic=True)
    assert ds.validate_dataset(dev_copy)
    assert _run_template(dev_copy).returncode == 1


# --- #12: symlinks anywhere in the covered areas, and asset_path -------------


def _rebuild(root: Path) -> None:
    ds.build_manifest(root, dataset_id="x", version="v", synthetic=True)


def _symlinked_asset_inside_assets(root: Path) -> Path:
    """A listed asset that is a symlink to another (harmless) asset: still refused."""
    target = next((root / ds.ASSETS_DIR).rglob("*.csv"))
    link = root / ds.ASSETS_DIR / "alias.csv"
    link.symlink_to(target)

    def m(rows):
        rows[0]["assets"].append({"path": f"{ds.ASSETS_DIR}/alias.csv", "kind": "csv",
                                  "sha256": ds.sha256_file(link)})

    _rewrite_questions(root, m)
    return link


def test_symlink_inside_assets_is_rejected_by_both_validators(dev_copy):
    _symlinked_asset_inside_assets(dev_copy)
    _rebuild(dev_copy)
    errs = ds.validate_dataset(dev_copy)
    assert f"symlink not allowed: {ds.ASSETS_DIR}/alias.csv" in errs
    assert _run_template(dev_copy).returncode == 1


def test_unlisted_symlink_in_scorer_is_rejected(dev_copy):
    (dev_copy / "scorer" / "peek.txt").symlink_to(dev_copy / "inputs" / "README.md")
    _rebuild(dev_copy)
    assert "symlink not allowed: scorer/peek.txt" in ds.validate_dataset(dev_copy)
    assert _run_template(dev_copy).returncode == 1


def test_symlinked_directory_is_rejected_and_not_followed(dev_copy, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.txt").write_text("outside\n")
    (dev_copy / ds.ASSETS_DIR / "linkdir").symlink_to(outside, target_is_directory=True)
    _rebuild(dev_copy)
    files = {p.relative_to(dev_copy).as_posix() for p in ds.manifest_files(dev_copy)}
    assert not any(f.startswith(f"{ds.ASSETS_DIR}/linkdir") for f in files)
    assert f"symlink not allowed: {ds.ASSETS_DIR}/linkdir" in ds.validate_dataset(dev_copy)
    assert _run_template(dev_copy).returncode == 1


def test_manifest_files_skips_symlinks(dev_copy):
    link = _symlinked_asset_inside_assets(dev_copy)
    assert link not in ds.manifest_files(dev_copy)


def test_asset_path_refuses_symlink_escape_and_missing(dev_fixture, tmp_path):
    root, _ = dev_fixture
    copy = tmp_path / "c"
    shutil.copytree(root, copy)
    (copy / ds.ASSETS_DIR / "leak.jsonl").symlink_to(Path("..") / ".." / ds.ANSWERS)
    d = ds.load_local(copy, verify=False)
    with pytest.raises(ds.DatasetError, match="outside"):
        d.asset_path({"path": f"{ds.ASSETS_DIR}/leak.jsonl"})
    with pytest.raises(ds.DatasetError, match="not found"):
        d.asset_path({"path": f"{ds.ASSETS_DIR}/nope.csv"})
    q = next(q for q in d.questions if q["assets"])
    p = d.asset_path(q["assets"][0])
    assert p.is_file() and p.is_relative_to((copy / ds.ASSETS_DIR).resolve())


# --- #11: validate.py is in the manifest -------------------------------------


def test_tampered_validate_py_fails(dev_copy):
    script = dev_copy / "validate.py"
    script.write_text(script.read_text() + "\n# edited\n")
    assert "manifest sha256 mismatch: validate.py" in ds.validate_dataset(dev_copy)
    with pytest.raises(ds.DatasetError):
        ds.load_local(dev_copy)


# --- #16: FRESH_SEED is never in the manifest --------------------------------


def test_fresh_seed_excluded_from_manifest(dev_copy):
    (dev_copy / "scorer" / "FRESH_SEED").write_text("deadbeef\n")
    (dev_copy / ds.ASSETS_DIR / "FRESH_SEED").write_text("x\n")
    _rebuild(dev_copy)
    listed = {f["path"] for f in json.loads((dev_copy / ds.MANIFEST).read_text())["files"]}
    assert not any(p.endswith("FRESH_SEED") for p in listed)
    assert ds.validate_dataset(dev_copy) == []
    assert _run_template(dev_copy).returncode == 0
    # removing the seed from a copy keeps it valid
    (dev_copy / "scorer" / "FRESH_SEED").unlink()
    assert ds.validate_dataset(dev_copy) == []
    assert _run_template(dev_copy).returncode == 0


# --- reference keys must be declared answer fields --------------------------


def test_unknown_reference_key_is_reported(dev_copy):
    rows = ds.read_jsonl(dev_copy / ds.ANSWERS)
    rows[0]["reference"] = dict(rows[0]["reference"], sensr="typo")
    ds.write_jsonl(dev_copy / ds.ANSWERS, rows)
    _rebuild(dev_copy)
    errs = ds.validate_dataset(dev_copy)
    assert any("reference keys not in answer_format.fields: ['sensr']" in e for e in errs)
    r = _run_template(dev_copy)
    assert r.returncode == 1 and "sensr" in r.stdout


def test_dev_fixture_reference_keys_are_declared(dev_fixture):
    root, _ = dev_fixture
    qs = {q["id"]: q for q in ds.read_jsonl(root / ds.QUESTIONS)}
    for a in ds.read_jsonl(root / ds.ANSWERS):
        assert set(a["reference"]) <= set(qs[a["id"]]["answer_format"]["fields"])


# --- the stdlib validator reports bad JSON instead of crashing ---------------


@pytest.mark.parametrize("rel", [ds.QUESTIONS, ds.ANSWERS])
def test_non_json_line_is_a_validation_error(dev_copy, rel):
    p = dev_copy / rel
    lines = p.read_text().splitlines()
    lines.insert(1, "{not json")
    p.write_text("\n".join(lines) + "\n")
    errs = ds.validate_dataset(dev_copy)
    assert errs and ":2: not JSON" in errs[0]
    r = _run_template(dev_copy)
    assert r.returncode == 1
    assert "Traceback" not in r.stderr
    assert ":2: not JSON" in r.stdout


def test_template_reports_bad_manifest_json(dev_copy):
    (dev_copy / ds.MANIFEST).write_text("{oops")
    assert ds.validate_dataset(dev_copy)
    r = _run_template(dev_copy)
    assert r.returncode == 1 and "Traceback" not in r.stderr


# --- #15: download_hf leaves an owner-only snapshot --------------------------


def test_download_hf_snapshot_is_owner_only(monkeypatch, tmp_path):
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))

    class _Api:
        def dataset_info(self, *a, **k):
            return types.SimpleNamespace(sha="d" * 40)

    def _snapshot_download(**k):
        d = Path(k["local_dir"])
        (d / "scorer").mkdir(parents=True, exist_ok=True)
        (d / "scorer" / "answers.jsonl").write_text("{}\n")
        (d / "scorer" / "answers.jsonl").chmod(0o644)
        (d / "scorer").chmod(0o755)
        return str(d)

    mod = types.ModuleType("huggingface_hub")
    mod.HfApi = _Api
    mod.snapshot_download = _snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    path, _ = ds.download_hf("org/private", revision="e" * 40)
    assert path.stat().st_mode & 0o777 == 0o700
    assert (path / "scorer").stat().st_mode & 0o777 == 0o700
    assert (path / "scorer" / "answers.jsonl").stat().st_mode & 0o777 == 0o600


# --- hard links and malformed JSONL rows (residuals after the review fixes) ---


def test_hard_linked_asset_to_answers_is_refused(dev_copy):
    import os

    from repere_suites.rca.bench import tools

    qs = ds.read_jsonl(dev_copy / ds.QUESTIONS)
    q = next(q for q in qs if q.get("assets"))
    link = dev_copy / "inputs" / "assets" / q["id"] / "notes.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    os.link(dev_copy / ds.ANSWERS, link)
    rel = link.relative_to(dev_copy).as_posix()
    q["assets"].append({"path": rel, "kind": "jsonl"})
    ds.write_jsonl(dev_copy / ds.QUESTIONS, qs)
    manifest = json.loads((dev_copy / ds.MANIFEST).read_text())
    ds.build_manifest(
        dev_copy,
        dataset_id=manifest["dataset_id"],
        version=manifest["version"],
        synthetic=manifest.get("synthetic", True),
    )
    errs = ds.validate_dataset(dev_copy)
    assert any("hard link not allowed" in e for e in errs), errs
    assert _run_template(dev_copy).returncode == 1
    with pytest.raises(ds.DatasetError):
        ds.load_local(dev_copy).asset_path({"path": rel})
    with pytest.raises(tools.ToolPathError):
        tools._resolve(dev_copy, {rel}, rel)


@pytest.mark.parametrize("payload", [b"[1, 2]\n", b"\xff\xfe\n"])
def test_non_object_or_non_utf8_jsonl_is_a_validation_error(dev_copy, payload):
    with open(dev_copy / ds.QUESTIONS, "ab") as fh:
        fh.write(payload)
    errs = ds.validate_dataset(dev_copy)
    assert errs and any("not a JSON object" in e or "not UTF-8" in e for e in errs), errs
    proc = _run_template(dev_copy)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
