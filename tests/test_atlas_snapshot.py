"""The local Atlas copy: files are checked against the pins, image layers apply in order, and nothing
that this copy did not start is ever taken for it. No download and no server here."""
from __future__ import annotations

import hashlib
import io
import os
import tarfile

import pytest

from repere_suites.atlas import load_pins
from repere_suites.atlas import snapshot as S


def _layer(path, entries):
    """A tar of (name, content) pairs; None makes a folder, ("->", target) a link."""
    with tarfile.open(path, "w") as t:
        for name, content in entries:
            m = tarfile.TarInfo(name)
            if content is None:
                m.type, m.mode = tarfile.DIRTYPE, 0o755
                t.addfile(m)
            elif isinstance(content, tuple):
                m.type, m.linkname = tarfile.SYMTYPE, content[1]
                t.addfile(m)
            else:
                m.size = len(content)
                t.addfile(m, io.BytesIO(content))
    return path


def test_pin_names_a_release_and_its_build():
    pin = load_pins()["snapshot"]
    assert pin["repo"] == "coszo-hub/Atlas" and pin["tag"].startswith("atlas-snapshot-")
    assert len(pin["build_id"]) == len(pin["sums_sha256"]) == 64


def test_a_changed_file_or_list_is_refused(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"one")
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{hashlib.sha256(b'one').hexdigest()}  a.txt\n")
    pin = hashlib.sha256(sums.read_bytes()).hexdigest()
    assert S.verify(tmp_path, pin) == ["a.txt"]
    (tmp_path / "a.txt").write_bytes(b"two")
    with pytest.raises(S.SnapshotError, match="a.txt"):
        S.verify(tmp_path, pin)
    with pytest.raises(S.SnapshotError, match="pinned"):
        S.verify(tmp_path, "0" * 64)
    with pytest.raises(S.SnapshotError, match="fetch"):
        S.verify(tmp_path / "nowhere", pin)


def test_layers_replace_and_remove_what_came_before(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    S.apply_layer(_layer(tmp_path / "1.tar", [("etc", None), ("etc/keep", b"1"), ("etc/gone", b"1"), ("etc/new", b"1"),
                                             ("opt", None), ("opt/old", b"1"), ("lib", ("->", "etc"))]), root)
    S.apply_layer(_layer(tmp_path / "2.tar", [("etc/.wh.gone", b""), ("etc/new", b"2"), ("opt/.wh..wh..opq", b""),
                                             ("opt/fresh", b"2")]), root)
    assert sorted(p.name for p in (root / "etc").iterdir()) == ["keep", "new"]
    assert (root / "etc/new").read_bytes() == b"2" and [p.name for p in (root / "opt").iterdir()] == ["fresh"]
    assert (root / "lib").is_symlink()


def test_a_layer_cannot_touch_files_outside_the_image(tmp_path):
    root, mine = tmp_path / "root", tmp_path / "mine"
    root.mkdir()
    mine.mkdir()
    (mine / "file").write_text("keep")
    (root / "link").symlink_to(mine)
    for i, name in enumerate(("../mine/.wh.file", "../mine/.wh..wh..opq", "../mine/file", "link/file", "link/.wh.file")):
        with pytest.raises(S.SnapshotError, match="outside"):
            S.apply_layer(_layer(tmp_path / f"{i}.tar", [(name, b"theirs")]), root)
    assert (mine / "file").read_text() == "keep"


def test_an_old_process_number_is_not_taken_for_ours(tmp_path):
    """After a reboot the number may belong to another program, which stop() must leave alone."""
    run = tmp_path / "run"
    (run / "pgdata").mkdir(parents=True)
    (run / "pgdata/postmaster.pid").write_text(f"{os.getpid()}\n/pgdata\n")
    (run / "api.pid").write_text(str(os.getpid()))
    assert S._db_pid(run) is None and S._api_pid(run) is None
    assert S.stop(tmp_path) == []


def test_the_harness_uses_the_running_copy_unless_told_otherwise(tmp_path, monkeypatch):
    for k in ("ATLAS_API_URL", "ATLAS_API_KEY", "ATLAS_BUILD_ID", "ATLAS_CORPUS_ID"):
        monkeypatch.setenv(k, "")
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    assert S.use_running() is False  # not running
    run = S.home() / "run"
    run.mkdir(parents=True)
    (run / "atlas.env").write_text("ATLAS_API_URL=http://127.0.0.1:18000\nATLAS_API_KEY=k\nATLAS_BUILD_ID=b\n")
    monkeypatch.setenv("ATLAS_API_URL", "http://127.0.0.1:19000")
    assert S.use_running() is False and os.environ["ATLAS_API_KEY"] == ""  # another service keeps its own settings
    monkeypatch.setenv("ATLAS_API_URL", "")
    assert S.use_running() is True
    assert os.environ["ATLAS_API_KEY"] == "k" and os.environ["ATLAS_BUILD_ID"] == "b"
    S.stop(S.home())
    assert S.use_running() is False  # stopping takes the settings away
