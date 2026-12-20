"""repere.bwrap_sandbox: the agent's sandbox isolates as documented (skipped where bubblewrap is absent)."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from repere.bwrap_sandbox import WORKDIR, BwrapConfig, BwrapSandboxEnvironment, _self_test

HAVE_BWRAP = shutil.which("bwrap") is not None or Path("/usr/bin/bwrap").exists()
HAVE_ENV = Path(BwrapConfig().python_env, "bin", "python").exists()
needs = pytest.mark.skipif(not (HAVE_BWRAP and HAVE_ENV),
                           reason="bubblewrap or the agent environment (pixi install -e agent) is missing")


def test_config_is_hashable_and_round_trips():
    cfg = BwrapConfig(env=(("A", "1"),), extra_ro=("/opt/x",))
    hash(cfg)
    assert BwrapSandboxEnvironment.config_deserialize(cfg.model_dump()) == cfg


def test_files_outside_work_are_refused(tmp_path):
    sb = BwrapSandboxEnvironment(BwrapConfig(python_env=str(tmp_path)))
    try:
        assert sb._resolve_file(f"{WORKDIR}/a.npy").startswith(str(sb.host_dir.resolve()))
        assert sb._resolve_file("sub/a.npy").startswith(str(sb.host_dir.resolve()))
        for bad in ("/etc/passwd", "/fd3/x", f"{WORKDIR}/../etc/passwd", "../outside"):
            with pytest.raises(PermissionError):
                sb._resolve_file(bad)
    finally:
        sb.directory.cleanup()


@needs
def test_self_test_isolation():
    r = asyncio.run(_self_test(BwrapConfig()))
    assert r["cwd"] == WORKDIR
    assert r["network"] == "blocked"
    assert r["private_data_visible"] is False
    assert r["home_visible"] == []
    assert r["file_round_trip"] is True
    assert not str(r["codameter"]).startswith(("ModuleNotFound", "ImportError"))


@needs
def test_memory_limit_is_enforced():
    sb = BwrapSandboxEnvironment(BwrapConfig(memory_mb=600))
    try:
        res = asyncio.run(sb.exec(["python", "-c", "b = bytearray(2_000_000_000); print('allocated')"],
                                  timeout=60))
        assert not res.success and "allocated" not in res.stdout
    finally:
        sb.directory.cleanup()
