"""Hidden-split generators: seed handling, reproducibility, gold, parity, leakage.

The seeds below are TEST seeds, chosen for these tests and public on purpose.
The real master seed lives in the maintainers' private S3 bucket and never
appears in this repository.

Three groups:
- core (stdlib only, runs in every env);
- synthetic_stalta (needs numpy + obspy: `pixi run -e full pytest`);
- codameter dv/v (needs codameter, which no pixi env of this repo carries yet;
  skipped cleanly when it is absent).
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from repere import hidden as H
from repere.hidden import __main__ as cli

REPO = Path(__file__).resolve().parents[1]
TEST_SEED = 918273645501  # a test seed; 12 digits so a substring hit is meaningful
OTHER_SEED = 123456789012


@pytest.fixture
def no_seed_env(monkeypatch):
    for name in ("REPERE_SECRET_SEED", "REPERE_STALTA_TEST_SEED"):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def test_missing_seed_fails_loudly(no_seed_env):
    with pytest.raises(H.MissingSecretSeed, match="REPERE_SECRET_SEED"):
        H.resolve_secret_seed(None, ("REPERE_STALTA_TEST_SEED",))


def test_cli_without_seed_exits_nonzero_and_writes_nothing(no_seed_env, tmp_path, capsys):
    rc = cli.main(["synthetic_stalta", "--out", str(tmp_path)])
    assert rc == 2
    assert "no secret master seed" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_seed_precedence(no_seed_env, monkeypatch):
    monkeypatch.setenv("REPERE_SECRET_SEED", "11")
    assert H.resolve_secret_seed(None, ("REPERE_STALTA_TEST_SEED",)) == 11
    # The suite-specific variable the STA/LTA script always read still works,
    # and wins over the generic one.
    monkeypatch.setenv("REPERE_STALTA_TEST_SEED", "22")
    assert H.resolve_secret_seed(None, ("REPERE_STALTA_TEST_SEED",)) == 22
    assert H.resolve_secret_seed("33", ("REPERE_STALTA_TEST_SEED",)) == 33


def test_streams_are_keyed_by_suite_and_item():
    a = H.derive_seed(TEST_SEED, "synthetic_stalta", "2", "p3-additive-noise", 0, 0)
    assert a == H.derive_seed(TEST_SEED, "synthetic_stalta", "2", "p3-additive-noise", 0, 0)
    assert a != H.derive_seed(TEST_SEED, "codameter", "2", "p3-additive-noise", 0, 0)
    assert a != H.derive_seed(TEST_SEED, "synthetic_stalta", "2", "p3-additive-noise", 1, 0)
    assert a != H.derive_seed(OTHER_SEED, "synthetic_stalta", "2", "p3-additive-noise", 0, 0)
    assert str(TEST_SEED) not in str(a)


def test_tracked_output_is_refused(tmp_path):
    with pytest.raises(H.TrackedOutputError):
        H.ensure_untracked_output(REPO / "src" / "repere_suites" / "synthetic_stalta")
    with pytest.raises(H.TrackedOutputError):
        H.ensure_untracked_output(REPO / "docs")
    H.ensure_untracked_output(REPO / "data" / "private")  # gitignored
    H.ensure_untracked_output(tmp_path)  # outside the repository


def test_cli_refuses_tracked_out(no_seed_env, capsys):
    rc = cli.main(
        [
            "synthetic_stalta",
            "--secret-seed",
            str(TEST_SEED),
            "--out",
            str(REPO / "src" / "hidden_out"),
        ]
    )
    assert rc == 2
    assert "not gitignored" in capsys.readouterr().err
    assert not (REPO / "src" / "hidden_out").exists()


def test_rules_are_declared_without_backends(capsys):
    for name in ("synthetic_stalta", "dvv"):
        assert cli.main([name, "--rules"]) == 0
        out = yaml.safe_load(capsys.readouterr().out)
        assert out["rules"] and out["parity_tolerance"] > 0
        for rule in out["rules"]:
            assert rule["changes"] and rule["range"]


def test_unknown_suite(capsys):
    assert cli.main(["no_such_suite", "--secret-seed", "1"]) == 2


# --------------------------------------------------------------------------- #
# synthetic_stalta
# --------------------------------------------------------------------------- #
def _need_stalta():
    pytest.importorskip("numpy", reason="the STA/LTA generator needs numpy (pixi -e full)")
    pytest.importorskip("obspy", reason="the STA/LTA reference detector needs obspy (pixi -e full)")


@pytest.fixture
def stalta():
    _need_stalta()
    from repere_suites.synthetic_stalta.hidden import SyntheticStaltaGenerator

    gen = SyntheticStaltaGenerator()
    return gen, gen.public_items()


def _build(tmp_path: Path, seed: int, k: int = 2) -> Path:
    rc = cli.main(
        [
            "synthetic_stalta",
            "--n-variants",
            str(k),
            "--secret-seed",
            str(seed),
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    return tmp_path / "synthetic_stalta_test.yaml"


def test_stalta_same_seed_same_bytes(stalta, tmp_path, no_seed_env):
    a = _build(tmp_path / "a", TEST_SEED)
    b = _build(tmp_path / "b", TEST_SEED)
    assert a.read_bytes() == b.read_bytes()


def test_stalta_different_seed_different_variants(stalta, tmp_path, no_seed_env):
    a = yaml.safe_load(_build(tmp_path / "a", TEST_SEED).read_text())["cases"]
    b = yaml.safe_load(_build(tmp_path / "b", OTHER_SEED).read_text())["cases"]
    assert {c["id"] for c in a}.isdisjoint({c["id"] for c in b})
    assert sorted(map(str, (c["onsets_s"] for c in a))) != sorted(
        map(str, (c["onsets_s"] for c in b))
    )


def test_stalta_output_holds_no_seed_and_loads(stalta, tmp_path, no_seed_env, monkeypatch):
    path = _build(tmp_path, TEST_SEED, k=3)
    blob = path.read_bytes()
    assert str(TEST_SEED).encode() not in blob
    assert b"SECRET_SEED" not in blob

    from repere_suites.synthetic_stalta import items as it

    monkeypatch.setattr(it, "HIDDEN_CASES_PATH", path)
    rows = list(it.SyntheticSTALTASuite(split="test").export_rows())
    n_public = len(it.SyntheticSTALTASuite(split="validation")._cases())
    assert len(rows) == 3 * n_public
    assert all(r.split == "test" and r.visibility == "private" for r in rows)


def test_stalta_variant_streams_are_per_item(stalta):
    """Dropping public items does not change another item's variants."""
    gen, pub = stalta
    full = gen.generate(TEST_SEED, 2, pub)
    sub = [c for c in pub if c["id"] in ("p1-baseline", "p6-high-noise")]
    part = gen.generate(TEST_SEED, 2, sub)
    pick = {v.record["id"]: v.record for v in full if v.parent_id == "p6-high-noise"}
    assert pick == {v.record["id"]: v.record for v in part if v.parent_id == "p6-high-noise"}


def test_stalta_gold_is_recomputed_by_the_reference(stalta):
    gen, pub = stalta
    from repere_suites.synthetic_stalta.hidden import reference_picks

    # The reference onset t0 is the classic STA/LTA trigger on the clean trace;
    # it reproduces the public baseline's gold.
    p1 = next(c for c in pub if c["id"] == "p1-baseline")
    assert reference_picks(p1["waveform"], p1)[0] == pytest.approx(p1["onsets_s"][0], abs=0.05)

    for v in gen.generate(TEST_SEED, 3, pub):
        assert v.record["onsets_s"] == gen.recompute_gold(v)
        assert v.record["expected_detection"] == bool(v.record["onsets_s"])
        if v.params["kind"] == "single" and v.params["noise"] == 0:
            # On noise-free variants the reference detector finds the gold onset.
            assert reference_picks(v.record["waveform"], v.record)[0] == pytest.approx(
                v.record["onsets_s"][0], abs=v.record["onset_tolerance_s"]
            )


def test_stalta_variants_change_the_named_fields(stalta):
    import numpy as np

    from repere_suites.synthetic_stalta.hidden import PARENTS

    gen, pub = stalta
    by_id = {c["id"]: c for c in pub}
    variants = gen.generate(TEST_SEED, 3, pub)
    for v in variants:
        parent = by_id[v.parent_id]
        assert not np.allclose(v.record["waveform"], parent["waveform"])
        p, ref = v.params, PARENTS[v.parent_id]
        if p["kind"] == "single":
            assert p["shift"] != ref["shift"] and p["scale"] != ref["scale"]
            assert (p["noise"] == 0) == (ref["noise"] == 0)
        elif p["kind"] == "two":
            assert (p["shift"], p["gap"], p["second"]) != (ref["shift"], ref["gap"], ref["second"])
        elif p["kind"] == "noise":
            assert p["level"] != ref["level"] and v.record["onsets_s"] == []
    # The event moves: positive onsets are not a copy of the public ones.
    public_onsets = {tuple(c["onsets_s"]) for c in pub}
    moved = [
        v
        for v in variants
        if v.record["onsets_s"] and tuple(v.record["onsets_s"]) not in public_onsets
    ]
    assert len(moved) >= 0.9 * sum(1 for v in variants if v.record["onsets_s"])


def test_stalta_difficulty_parity(stalta):
    from repere.hidden.parity import difficulty_parity

    gen, pub = stalta
    res = difficulty_parity(gen, gen.generate(TEST_SEED, 4, pub), pub)
    assert res.n_public == len(pub) and res.n_variants == 4 * len(pub)
    assert res.ok, str(res)


def test_parity_check_catches_a_rule_that_changes_the_task(stalta):
    """Negative control: turn every variant into noise and parity must fail."""
    import numpy as np

    from repere.hidden.parity import difficulty_parity

    gen, pub = stalta
    variants = gen.generate(TEST_SEED, 2, pub)
    for v in variants:
        if v.record["onsets_s"]:
            v.record["waveform"] = list(np.random.default_rng(0).standard_normal(v.record["npts"]))
    assert not difficulty_parity(gen, variants, pub).ok


# Frozen copy of scripts/build_synthetic_stalta.py::_build_test_cases as of
# commit e5469c4, before it moved to repere_suites.synthetic_stalta.hidden.
def _frozen_legacy(seed, t0, master):
    import numpy as np

    SR, STA_S, LTA_S, THR_ON, THR_OFF = 10.0, 1.0, 10.0, 3.5, 1.5
    n = len(seed)
    amp = float(np.max(np.abs(seed)))
    rng = np.random.default_rng(master)

    def noise(scale):
        return scale * amp * np.random.default_rng(int(rng.integers(1 << 30))).standard_normal(n)

    cases = []
    for i in range(6):
        shift = float(rng.uniform(5.0, 55.0))
        scale = float(rng.uniform(0.2, 1.0))
        nz = float(rng.uniform(0.05, 0.30))
        pad = int(shift * SR)
        data = np.concatenate([noise(nz)[:pad], scale * seed])[:n] + noise(nz)
        cases.append(
            {
                "id": f"t-pos-{i + 1}",
                "transform": "hidden",
                "data": data,
                "onsets_s": [round(t0 + shift, 2)],
            }
        )
    gap = float(rng.uniform(35.0, 70.0))
    second = np.concatenate([np.zeros(int(gap * SR)), 0.7 * seed])[:n]
    two = seed.copy()
    two[: len(second)] += second[: len(two)]
    cases.append(
        {
            "id": "t-pos-two",
            "transform": "hidden",
            "data": two,
            "onsets_s": [round(t0, 2), round(t0 + gap, 2)],
        }
    )
    for i in range(3):
        cases.append(
            {
                "id": f"t-neg-{i + 1}",
                "transform": "hidden",
                "data": noise(float(rng.uniform(0.05, 0.35))),
                "onsets_s": [],
            }
        )
    out = []
    for c in cases:
        d = c["data"]
        out.append(
            {
                "id": c["id"],
                "transform": c["transform"],
                "expected_detection": len(c["onsets_s"]) > 0,
                "onsets_s": c["onsets_s"],
                "sampling_rate": SR,
                "npts": int(len(d)),
                "sta_s": STA_S,
                "lta_s": LTA_S,
                "thr_on": THR_ON,
                "thr_off": THR_OFF,
                "onset_tolerance_s": 1.5,
                "split": "test",
                "visibility": "private",
                "waveform": [round(float(v), 4) for v in d],
            }
        )
    return out


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "build_synthetic_stalta", REPO / "scripts" / "build_synthetic_stalta.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("master", [TEST_SEED, 7])
def test_stalta_script_output_is_unchanged(master, stalta, tmp_path, no_seed_env):
    """build_synthetic_stalta.py --split test writes what it wrote before the port."""
    script = _load_script()
    seed, meta = script._synthetic_seed()
    t0 = script._reference_onset(seed)
    assert script._build_test_cases(seed, t0, master) == _frozen_legacy(seed, t0, master)

    # And through the real CLI, byte for byte, with the seed from the old env var.
    env = {
        "PATH": "",
        "REPERE_EVAL_DATA_DIR": str(tmp_path),
        "REPERE_STALTA_TEST_SEED": str(master),
        "HOME": str(tmp_path),
    }
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "build_synthetic_stalta.py"),
            "--offline",
            "--split",
            "test",
        ],
        check=True,
        env=env,
        cwd=tmp_path,
        capture_output=True,
    )
    common = {
        **meta,
        "band_hz": list(script.BAND),
        "detector": {"sta_s": 1.0, "lta_s": 10.0, "thr_on": 3.5, "thr_off": 1.5},
    }
    expected = yaml.safe_dump(
        {"meta": common, "cases": _frozen_legacy(seed, t0, master)}, sort_keys=False, width=100
    )
    assert (tmp_path / "synthetic_stalta_test.yaml").read_text() == expected


def _git_status(repo):
    """Porcelain status, or None when git or a work tree is missing (sdist, tarball)."""
    if shutil.which("git") is None:
        return None
    r = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    return r.stdout if r.returncode == 0 else None


def test_build_leaves_the_worktree_clean(stalta, tmp_path, no_seed_env, monkeypatch):
    before = _git_status(REPO)
    if before is None:
        pytest.skip("needs git and a git work tree")
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REPERE_SECRET_SEED", str(TEST_SEED))
    assert cli.main(["synthetic_stalta", "--n-variants", "1"]) == 0
    assert (tmp_path / "synthetic_stalta_test.yaml").exists()
    assert _git_status(REPO) == before


# --------------------------------------------------------------------------- #
# codameter dv/v
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def dvv_build(tmp_path_factory):
    pytest.importorskip(
        "codameter",
        reason="dv/v generator needs codameter "
        "(requirements-dvv.txt); no pixi env of this repo has it yet",
    )
    from repere_suites.dvv.hidden import DVVGenerator

    gen = DVVGenerator()
    pub = gen.public_items()
    variants = gen.generate(TEST_SEED, 2, pub)
    out = tmp_path_factory.mktemp("dvv")
    files = gen.write(variants, pub, out)
    return gen, pub, variants, files


def test_dvv_same_seed_same_variants_other_seed_differs(dvv_build):
    gen, pub, variants, _ = dvv_build
    again = gen.generate(TEST_SEED, 2, pub)
    assert [v.record for v in again] == [v.record for v in variants]
    other = gen.generate(OTHER_SEED, 1, pub)
    assert {v.record["seed"] for v in other}.isdisjoint({v.record["seed"] for v in variants})


def test_dvv_variants_change_the_named_fields(dvv_build):
    gen, pub, variants, _ = dvv_build
    from repere_suites.dvv._testbench import golden as _g

    golden = _g()

    by_id = {c["id"]: c for c in pub}
    for v in variants:
        parent = by_id[v.parent_id]
        base = golden.AMP[parent["use_case"]]
        for k in ("seasonal", "drop", "trend", "tau", "phase"):
            assert v.record["amp"][k] != base[k]
        assert v.record["amp"]["onset_frac"] != 0.5
        assert v.record["seed"] != parent["seed"]
        assert v.record["split"] == "test" and v.record["visibility"] == "private"
        # The imposed truth series differs from the parent's.
        assert v.gold["max_abs_truth"] != gen.reference(parent)["max_abs_truth"]


def test_dvv_gold_matches_codameter_reference(dvv_build, monkeypatch):
    """Point codameter at the written directory; its own oracle agrees."""
    import importlib

    from repere_suites.dvv._testbench import golden as _g

    golden = _g()

    gen, pub, variants, files = dvv_build
    monkeypatch.setenv("CODAMETER_GOLDEN_DIR", str(files[0].parent))
    try:
        g = importlib.reload(golden)
        assert {v.record["id"] for v in variants} <= set(g.CASES_BY_ID)
        for v in variants[:2]:
            got = g.compute_metrics(v.record["id"])
            assert got["rms"] == pytest.approx(v.gold["expected"]["rms"], rel=1e-9)
            assert g.expected_metrics(v.record["id"])["rms"] == pytest.approx(got["rms"])
        from repere_suites.dvv._testbench import frugalmind as _fm

        fm = _fm()

        fm = importlib.reload(fm)
        rows = fm.build_rows("dvv_series", split="test", visibility="private")
        assert {r["metadata"]["case_id"] for r in rows} == {v.record["id"] for v in variants}
    finally:
        monkeypatch.delenv("CODAMETER_GOLDEN_DIR")
        importlib.reload(golden)


def test_dvv_output_holds_no_seed(dvv_build):
    *_, files = dvv_build
    for f in files:
        assert str(TEST_SEED).encode() not in f.read_bytes()


def test_dvv_difficulty_parity(dvv_build):
    from repere.hidden.parity import difficulty_parity

    gen, pub, variants, _ = dvv_build
    res = difficulty_parity(gen, variants, pub)
    assert res.ok, str(res)
