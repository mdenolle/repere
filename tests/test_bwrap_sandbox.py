"""repere.bwrap_sandbox: the agent's sandbox isolates as documented (skipped where bubblewrap is absent)."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no Inspect")

from repere.bwrap_sandbox import WORKDIR, BwrapConfig, BwrapSandboxEnvironment, _self_test  # noqa: E402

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


@needs
def test_api_keys_never_reach_the_sandbox(monkeypatch):
    # The runner loads ANTHROPIC_API_KEY into its own environment for hosted models;
    # code the agent runs must not be able to read it.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("HF_TOKEN", "hf-test-not-a-real-token")
    sb = BwrapSandboxEnvironment(BwrapConfig())
    try:
        res = asyncio.run(sb.exec(["python", "-c", "import os; print(sorted(os.environ))"], timeout=60))
        assert res.success, res.stderr
        assert "ANTHROPIC_API_KEY" not in res.stdout and "HF_TOKEN" not in res.stdout
        res = asyncio.run(sb.exec(["bash", "-c", "cat /proc/1/environ /proc/self/environ 2>/dev/null | tr '\\0' '\\n'"],
                                  timeout=60))
        assert "sk-test" not in res.stdout and "hf-test" not in res.stdout
    finally:
        sb.directory.cleanup()


@needs
def test_benchmark_answers_are_not_importable_in_the_sandbox():
    # The private testbench (golden cases, true answers, scorer) is harness-side only.
    sb = BwrapSandboxEnvironment(BwrapConfig())
    try:
        res = asyncio.run(sb.exec(["python", "-c", "import codameter_testbench"], timeout=60))
        assert not res.success and "ModuleNotFoundError" in res.stderr
    finally:
        sb.directory.cleanup()
