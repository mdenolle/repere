"""Tests for ``repere_suites.rca.bench.transforms`` and the variants that
``fixture.build_dataset`` derives from them.

Offline, deterministic, no GPU. Tests that render assets need obspy (and
matplotlib for the calibration figure) and skip when those are missing.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from repere.hidden import MissingSecretSeed, TrackedOutputError  # noqa: E402
from repere_suites.rca.bench import transforms as T  # noqa: E402
from repere_suites.rca.bench.transforms import (  # noqa: E402
    DEV_SEED,
    MIN_SECRET_SEED,
    DeploymentEpoch,
    LinearClockDrift,
    MissingSamples,
    WeakSecretSeed,
    _parse,
    check_seed_commitment,
    partition_seed,
    seed_commitment,
)

REPO = Path(__file__).resolve().parents[1]
SECRET = 2**126 + 918273645546372819  # >= 2**63 (required) and easy to search for in written files
SEED_ENVS = ("REPERE_RCA_SECRET_SEED", "REPERE_SECRET_SEED")


def _base(family: str) -> dict:
    from repere_suites.rca.bench.fixture import base_params

    return next(p for p in base_params().values() if p["family"] == family)


CASES = [
    (LinearClockDrift(), "clock_drift", "rca-syn-clockdrift-001"),
    (MissingSamples(), "missing_samples", "rca-syn-missing-001"),
    (DeploymentEpoch(), "deployment", "rca-syn-deployment-001"),
]
IDS = [c[0].name for c in CASES]


@pytest.fixture
def no_seed_env(monkeypatch):
    for name in SEED_ENVS:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Single transforms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("tf", "family", "pid"), CASES, ids=IDS)
def test_same_inputs_same_output(tf, family, pid):
    p = _base(family)
    a = tf.apply(p, seed=DEV_SEED, parent_id=pid, index=3)
    b = tf.apply(p, seed=DEV_SEED, parent_id=pid, index=3)
    assert a.params == b.params
    assert a.record == b.record
    # A fresh instance of the class draws the same stream.
    c = type(tf)().apply(p, seed=DEV_SEED, parent_id=pid, index=3)
    assert c.params == a.params


@pytest.mark.parametrize(("tf", "family", "pid"), CASES, ids=IDS)
def test_other_index_seed_or_parent_differs(tf, family, pid):
    p = _base(family)
    ref = tf.apply(p, seed=DEV_SEED, parent_id=pid, index=0).record["params"]
    others = [
        tf.apply(p, seed=DEV_SEED, parent_id=pid, index=1).record["params"],
        tf.apply(p, seed=DEV_SEED + 1, parent_id=pid, index=0).record["params"],
        tf.apply(p, seed=DEV_SEED, parent_id=pid + "-x", index=0).record["params"],
    ]
    for o in others:
        assert o != ref
    # Across many indices the draws are not all the same.
    draws = {json.dumps(tf.apply(p, seed=DEV_SEED, parent_id=pid, index=k).record["params"],
                        sort_keys=True) for k in range(20)}
    assert len(draws) > 5


@pytest.mark.parametrize(("tf", "family", "pid"), CASES, ids=IDS)
def test_preserves_family_and_does_not_mutate_parent(tf, family, pid):
    p = _base(family)
    before = copy.deepcopy(p)
    out = tf.apply(p, seed=DEV_SEED, parent_id=pid, index=0)
    assert out.params["family"] == family
    assert p == before, "apply must not modify the parent parameters"
    # Keys of the parent survive (the builder still has everything it needs).
    assert set(before) <= set(out.params)


@pytest.mark.parametrize(("tf", "family", "pid"), CASES, ids=IDS)
def test_records_name_version_params(tf, family, pid):
    out = tf.apply(_base(family), seed=DEV_SEED, parent_id=pid, index=0)
    rec = out.record
    assert set(rec) == {"name", "version", "params"}
    assert rec["name"] == tf.name
    assert rec["version"] == tf.version
    assert isinstance(rec["params"], dict) and rec["params"]
    # Every recorded value is the value actually set in the new parameters.
    for k, v in rec["params"].items():
        assert out.params[k] == v
    json.dumps(rec)  # JSON-serialisable (no numpy scalars)
    assert T.TRANSFORMS[tf.name].family == family
    assert tf in T.for_family(family) or any(type(t) is type(tf) for t in T.for_family(family))
    assert all(set(r) >= {"name", "changes", "range"} for r in tf.describe())


@pytest.mark.parametrize(("tf", "family", "pid"), CASES, ids=IDS)
def test_wrong_family_rejected(tf, family, pid):
    other = "calibration_figure"
    with pytest.raises(ValueError):
        tf.apply(_base(other), seed=DEV_SEED, parent_id=pid, index=0)


def test_validate_rejects_invalid_params():
    cd = _base("clock_drift")
    LinearClockDrift().validate(cd)
    for bad in (0.0, 0.001, 1.0, -2.0):
        with pytest.raises(ValueError):
            LinearClockDrift().validate({**cd, "drift_s_per_day": bad})

    ms = _base("missing_samples")
    MissingSamples().validate(ms)
    n = int(ms["fs"] * ms["duration_s"])
    for upd in ({"gap_samples": 0}, {"gap_samples": -3},
                {"gap_start_index": n - 5, "gap_samples": 10},
                {"gap_start_index": 0, "gap_samples": n}):
        with pytest.raises(ValueError):
            MissingSamples().validate({**ms, **upd})

    dp = _base("deployment")
    DeploymentEpoch().validate(dp)
    for upd in ({"query_epoch": "E1", "query_date": "2021-06-15"},  # date belongs to E2
                {"query_epoch": "E2", "query_date": "2020-08-17"},  # in the gap between E1 and E2
                {"query_epoch": "E3", "query_date": "2026-01-01"}):  # after the last epoch
        with pytest.raises(ValueError):
            DeploymentEpoch().validate({**dp, **upd})


def test_clock_drift_physical_ranges_200_draws():
    p = _base("clock_drift")
    tf = LinearClockDrift()
    t0 = _parse(p["t0"])
    signs = set()
    for k in range(200):
        q = tf.apply(p, seed=DEV_SEED, parent_id="rca-syn-clockdrift-001", index=k).params
        assert 0.01 <= abs(q["drift_s_per_day"]) <= 0.20
        signs.add(q["drift_s_per_day"] > 0)
        assert -1.0 <= q["offset_s"] <= 1.0
        qday = (_parse(q["query_time"]) - t0) / timedelta(days=1)
        assert qday == int(qday)
        assert p["n_days"] + 5 <= qday <= p["n_days"] + 40  # an extrapolation
        assert q["n_days"] == p["n_days"] and q["t0"] == p["t0"]
    assert signs == {True, False}


def test_missing_samples_physical_ranges_200_draws():
    p = _base("missing_samples")
    tf = MissingSamples()
    n = int(p["fs"] * p["duration_s"])
    for k in range(200):
        q = tf.apply(p, seed=DEV_SEED, parent_id="rca-syn-missing-001", index=k).params
        a, g = q["gap_start_index"], q["gap_samples"]
        assert int(0.1 * n) <= a < int(0.8 * n)
        assert 5 <= g <= int(round(0.2 * n))
        assert a + g < n  # data remain after the gap
        assert q["fs"] == p["fs"] and q["duration_s"] == p["duration_s"]


def test_deployment_epoch_physical_ranges_200_draws():
    p = _base("deployment")
    tf = DeploymentEpoch()
    seen = set()
    for k in range(200):
        q = tf.apply(p, seed=DEV_SEED, parent_id="rca-syn-deployment-001", index=k).params
        assert q["query_epoch"] != p["query_epoch"]  # excludes the parent's epoch
        seen.add(q["query_epoch"])
        ep = next(e for e in q["epochs"] if e["id"] == q["query_epoch"])
        d = _parse(q["query_date"] + "T00:00:00Z")
        assert d - _parse(ep["start"]) >= timedelta(days=2)
        assert _parse(ep["end"]) - d >= timedelta(days=2)
        assert q["epochs"] == p["epochs"]
    assert seen == {e["id"] for e in p["epochs"]} - {p["query_epoch"]}


# ---------------------------------------------------------------------------
# Partition seeds
# ---------------------------------------------------------------------------


def test_partition_seed_dev_is_public():
    seed, rec = partition_seed("dev")
    assert seed == DEV_SEED
    assert rec == {"partition": "dev", "seed": DEV_SEED, "public": True}
    assert partition_seed("dev") == (seed, rec)


def test_partition_seed_frozen_requires_secret(no_seed_env):
    with pytest.raises(MissingSecretSeed):
        partition_seed("frozen")


@pytest.mark.parametrize("env", SEED_ENVS)
def test_partition_seed_frozen_from_env_records_commitment_only(no_seed_env, monkeypatch, env):
    monkeypatch.setenv(env, str(SECRET))
    seed, rec = partition_seed("frozen")
    assert seed == SECRET
    assert rec["partition"] == "frozen" and rec["public"] is False
    assert "seed" not in rec
    assert set(rec) == {"partition", "seed_sha256", "seed_salt", "public"}
    assert re.fullmatch(r"[0-9a-f]{32}", rec["seed_salt"])
    assert rec["seed_sha256"] == hashlib.sha256(f"rca.bench|{rec['seed_salt']}|{SECRET}".encode()).hexdigest()
    assert check_seed_commitment(SECRET, rec) and not check_seed_commitment(SECRET + 1, rec)
    assert str(SECRET) not in json.dumps(rec)


def test_partition_seed_rca_env_takes_precedence(no_seed_env, monkeypatch):
    monkeypatch.setenv("REPERE_RCA_SECRET_SEED", str(SECRET))
    monkeypatch.setenv("REPERE_SECRET_SEED", str(SECRET + 1))
    assert partition_seed("frozen")[0] == SECRET


def test_partition_seed_fresh_returns_commitment(no_seed_env):
    s1, r1 = partition_seed("fresh")
    s2, r2 = partition_seed("fresh")
    assert s1 != s2  # OS-random
    for s, r in ((s1, r1), (s2, r2)):
        assert r["partition"] == "fresh" and r["public"] is False
        assert "seed" not in r
        assert s >= MIN_SECRET_SEED
        assert r["seed_sha256"] == seed_commitment(s, r["seed_salt"])
        assert str(s) not in json.dumps(r)
    s3, r3 = partition_seed("fresh", secret=SECRET)
    assert s3 == SECRET and "seed" not in r3


@pytest.mark.parametrize("weak", ["12345", "20261219", str(2**63 - 1), "-5"])
@pytest.mark.parametrize("partition", ["frozen", "fresh"])
def test_partition_seed_refuses_low_entropy_seed(no_seed_env, monkeypatch, partition, weak):
    # Finding #17: a short private seed could be enumerated offline.
    assert issubclass(WeakSecretSeed, ValueError)
    with pytest.raises(WeakSecretSeed, match="2\\*\\*63"):
        partition_seed(partition, secret=weak)
    if partition == "frozen":
        monkeypatch.setenv("REPERE_RCA_SECRET_SEED", weak)
        with pytest.raises(WeakSecretSeed):
            partition_seed("frozen")
    assert partition_seed(partition, secret=MIN_SECRET_SEED)[0] == MIN_SECRET_SEED


def test_seed_commitment_is_salted(no_seed_env):
    # Finding #17: equal seeds give unrelated commitments; the unsalted form is never recorded.
    _, r1 = partition_seed("frozen", secret=SECRET)
    _, r2 = partition_seed("frozen", secret=SECRET)
    assert r1["seed_salt"] != r2["seed_salt"]
    assert r1["seed_sha256"] != r2["seed_sha256"]
    unsalted = hashlib.sha256(f"rca.bench|{SECRET}".encode()).hexdigest()
    assert unsalted not in (r1["seed_sha256"], r2["seed_sha256"])
    assert check_seed_commitment(SECRET, r1) and check_seed_commitment(SECRET, r2)


def test_partition_seed_unknown_partition():
    with pytest.raises(ValueError):
        partition_seed("public")


# ---------------------------------------------------------------------------
# Variants written by build_dataset
# ---------------------------------------------------------------------------


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _need_render_deps():
    pytest.importorskip("obspy")
    pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def dev_dataset(tmp_path_factory):
    _need_render_deps()
    from repere_suites.rca.bench.fixture import build_dataset

    out = tmp_path_factory.mktemp("rca_dev") / "ds"
    manifest = build_dataset(out, partition="dev", n_variants=2)
    q = {r["id"]: r for r in _read_jsonl(out / "inputs" / "questions.jsonl")}
    a = {r["id"]: r for r in _read_jsonl(out / "scorer" / "answers.jsonl")}
    return out, manifest, q, a


def _variants(q: dict, a: dict, family: str) -> list[tuple[dict, dict]]:
    return [(q[i], a[i]) for i in q if q[i]["family"] == family and q[i]["transform"]]


def test_variants_keep_parent_and_observation(dev_dataset):
    out, manifest, q, a = dev_dataset
    assert set(q) == set(a)
    # 5 base cases + 3 transformable families x 2 variants.
    assert len(q) == 5 + 3 * 2
    for qid, row in q.items():
        if row["transform"] is None:
            assert row["parent_id"] == row["observation_id"] == qid
            continue
        assert row["parent_id"] != qid
        assert row["parent_id"] in q and q[row["parent_id"]]["transform"] is None
        assert row["observation_id"] == row["parent_id"]
        assert row["family"] == q[row["parent_id"]]["family"]
    for fam in ("clock_drift", "missing_samples", "deployment"):
        vs = _variants(q, a, fam)
        assert len(vs) == 2
        assert vs[0][1]["transform"]["params"] != vs[1][1]["transform"]["params"]
    from repere_suites.rca.bench.dataset import validate_dataset

    assert validate_dataset(out) == []


def test_transform_params_only_on_scorer_side(dev_dataset):
    out, manifest, q, a = dev_dataset
    qtext = (out / "inputs" / "questions.jsonl").read_text()
    for qid, row in q.items():
        if row["transform"] is None:
            assert a[qid]["transform"] is None
            continue
        rec = a[qid]["transform"]
        assert set(row["transform"]) == {"name", "version"}
        assert row["transform"] == {"name": rec["name"], "version": rec["version"]}
        assert set(rec) == {"name", "version", "params"} and rec["params"]
    # No drawn parameter is named, and no answer-determining value appears, on the input side.
    # (answer field names such as "drift_s_per_day" legitimately appear in answer_format.)
    for key in ('"offset_s"', '"gap_start_index"', '"gap_samples"', '"query_epoch"', '"params"',
                '"reference"', '"noise_seed"', '"query_time"'):
        assert key not in qtext, key
    for fam, keys in (("clock_drift", ("drift_s_per_day", "offset_s")),
                      ("missing_samples", ("gap_start_index", "gap_samples"))):
        for qrow, arow in _variants(q, a, fam):
            for k in keys:
                v = arow["transform"]["params"][k]
                assert not re.search(rf"(?<![\d.]){re.escape(str(v))}(?![\d.])", qrow["question"]), (k, v)
    # Nothing scorer-only sits under inputs/.
    assert not any("answer" in p.name for p in (out / "inputs").rglob("*"))


def test_clock_drift_reference_recomputed(dev_dataset):
    out, manifest, q, a = dev_dataset
    for qrow, arow in _variants(q, a, "clock_drift"):
        tp = arow["transform"]["params"]
        ref = arow["reference"]
        assert ref["drift_s_per_day"] == tp["drift_s_per_day"]
        p0 = _base("clock_drift")
        days = (_parse(tp["query_time"]) - _parse(p0["t0"])) / timedelta(days=1)
        assert ref["offset_at_query_s"] == pytest.approx(tp["offset_s"] + tp["drift_s_per_day"] * days,
                                                         abs=1e-4)
        assert tp["query_time"] in qrow["question"]
        # The CSV asset reflects the drawn drift (least-squares fit within tolerance).
        import numpy as np

        csv = out / qrow["assets"][0]["path"]
        rows = [r.split(",") for r in csv.read_text().splitlines()[2:]]
        ref_t = np.array([_parse(r[0]).timestamp() for r in rows])
        sta_t = np.array([_parse(r[1]).timestamp() for r in rows])
        slope = np.polyfit((ref_t - ref_t[0]) / 86400, sta_t - ref_t, 1)[0]
        assert slope == pytest.approx(tp["drift_s_per_day"], abs=0.003)


def test_missing_samples_reference_and_mseed_gap(dev_dataset):
    obspy = pytest.importorskip("obspy")
    out, manifest, q, a = dev_dataset
    for qrow, arow in _variants(q, a, "missing_samples"):
        tp = arow["transform"]["params"]
        ref = arow["reference"]
        assert ref["n_missing"] == tp["gap_samples"]
        st = obspy.read(str(out / qrow["assets"][0]["path"]))
        gaps = st.get_gaps()
        assert len(gaps) == 1
        gap = gaps[0]
        assert gap[7] == tp["gap_samples"]  # nsamples
        p0 = _base("missing_samples")
        first_missing = obspy.UTCDateTime(p0["start"]) + tp["gap_start_index"] / p0["fs"]
        assert abs(obspy.UTCDateTime(ref["first_missing_utc"]) - first_missing) < 0.5 / p0["fs"]
        # The first trace ends one sample before the first missing sample.
        assert abs((gap[4] + 1 / p0["fs"]) - first_missing) < 0.5 / p0["fs"]
        assert sum(tr.stats.npts for tr in st) == int(p0["fs"] * p0["duration_s"]) - tp["gap_samples"]


def test_deployment_reference_is_epoch_containing_query_date(dev_dataset):
    obspy = pytest.importorskip("obspy")
    out, manifest, q, a = dev_dataset
    for qrow, arow in _variants(q, a, "deployment"):
        tp = arow["transform"]["params"]
        ref = arow["reference"]
        epochs = _base("deployment")["epochs"]
        d = _parse(tp["query_date"] + "T12:00:00Z")
        containing = [i for i, e in enumerate(epochs) if _parse(e["start"]) < d < _parse(e["end"])]
        assert len(containing) == 1
        i = containing[0]
        assert ref["sensor"] == epochs[i]["sensor"]
        assert ref["epoch_number"] == i + 1
        assert epochs[i]["id"] == tp["query_epoch"]
        assert tp["query_date"] in qrow["question"]
        # The StationXML agrees: the channel active on the query date carries that sensor.
        inv = obspy.read_inventory(str(out / qrow["assets"][0]["path"]))
        t = obspy.UTCDateTime(tp["query_date"] + "T12:00:00")
        active = [c for c in inv[0][0] if c.start_date <= t < c.end_date]
        assert len(active) == 1
        assert ref["sensor"] in active[0].sensor.description


def test_build_dataset_is_deterministic(dev_dataset, tmp_path):
    from repere_suites.rca.bench.fixture import build_dataset

    out, manifest, q, a = dev_dataset
    other = tmp_path / "again"
    build_dataset(other, partition="dev", n_variants=2)
    for rel in ("inputs/questions.jsonl", "scorer/answers.jsonl"):
        assert (other / rel).read_bytes() == (out / rel).read_bytes()


def test_frozen_refuses_tracked_path_inside_repo(monkeypatch):
    _need_render_deps()
    from repere_suites.rca.bench.fixture import build_dataset

    monkeypatch.setenv("REPERE_RCA_SECRET_SEED", str(SECRET))
    target = REPO / "src" / f"_rca_frozen_probe_{uuid.uuid4().hex[:8]}"
    assert not target.exists()
    try:
        with pytest.raises(TrackedOutputError):
            build_dataset(target, partition="frozen", n_variants=1)
        assert not target.exists(), "nothing may be written before the refusal"
    finally:
        if target.exists():
            shutil.rmtree(target)


def test_frozen_without_seed_refused(tmp_path, no_seed_env):
    _need_render_deps()
    from repere_suites.rca.bench.fixture import build_dataset

    with pytest.raises(MissingSecretSeed):
        build_dataset(tmp_path / "frozen", partition="frozen", n_variants=1)


def test_frozen_in_tmp_path_and_seed_never_written(tmp_path, no_seed_env, monkeypatch):
    _need_render_deps()
    from repere_suites.rca.bench.dataset import validate_dataset
    from repere_suites.rca.bench.fixture import build_dataset, fresh_seed_path

    monkeypatch.setenv("REPERE_RCA_SECRET_SEED", str(SECRET))
    out = tmp_path / "frozen"
    manifest = build_dataset(out, partition="frozen", n_variants=2)
    assert validate_dataset(out) == []
    qs = _read_jsonl(out / "inputs" / "questions.jsonl")
    assert len(qs) == 3 * 2  # no base cases in a private partition
    assert {r["partition"] for r in qs} == {"frozen"}
    assert {r["split"] for r in qs} == {"test"}
    assert set(manifest["seed"]) == {"partition", "public", "seed_sha256", "seed_salt"}
    assert manifest["seed"]["partition"] == "frozen" and manifest["seed"]["public"] is False
    assert check_seed_commitment(SECRET, manifest["seed"])
    assert not (out / "scorer" / "FRESH_SEED").exists()
    assert not fresh_seed_path(out).exists()
    needle = str(SECRET).encode()
    for f in out.rglob("*"):
        if f.is_file():
            assert needle not in f.read_bytes(), f"seed leaked into {f.relative_to(out)}"
    # Different from the dev variants (other seed), same with the same seed.
    dev_ids = {r["id"] for r in _read_jsonl(_dev_ids_dir(tmp_path))}
    assert not ({r["id"] for r in qs} & dev_ids)
    again = tmp_path / "frozen2"
    build_dataset(again, partition="frozen", n_variants=2)
    assert (again / "scorer" / "answers.jsonl").read_bytes() == (out / "scorer" / "answers.jsonl").read_bytes()


def _dev_ids_dir(tmp_path: Path) -> Path:
    from repere_suites.rca.bench.fixture import build_dataset

    out = tmp_path / "dev_for_ids"
    build_dataset(out, partition="dev", n_variants=2)
    return out / "inputs" / "questions.jsonl"


def test_fresh_partition_keeps_seed_private(tmp_path, no_seed_env):
    # Finding #16: the seed lives beside the dataset, outside it and its manifest.
    _need_render_deps()
    from repere_suites.rca.bench.dataset import validate_dataset
    from repere_suites.rca.bench.fixture import build_dataset, fresh_seed_path

    out = tmp_path / "fresh"
    manifest = build_dataset(out, partition="fresh", n_variants=1)
    seed_file = fresh_seed_path(out)
    assert seed_file == tmp_path / "fresh.FRESH_SEED"
    assert seed_file.is_file()
    assert seed_file.stat().st_mode & 0o777 == 0o600
    assert not (out / "scorer" / "FRESH_SEED").exists()
    assert not any(f.name == "FRESH_SEED" for f in out.rglob("*"))
    assert validate_dataset(out) == []
    seed = seed_file.read_text().strip()
    assert int(seed) >= MIN_SECRET_SEED
    assert "seed" not in manifest["seed"]
    assert check_seed_commitment(int(seed), manifest["seed"])
    for f in out.rglob("*"):
        if f.is_file():
            assert seed.encode() not in f.read_bytes(), f"fresh seed leaked into {f.relative_to(out)}"


def test_fresh_seed_file_not_clobbered_without_overwrite(tmp_path, no_seed_env):
    _need_render_deps()
    from repere_suites.rca.bench.fixture import build_dataset, fresh_seed_path

    out = tmp_path / "fresh"
    build_dataset(out, partition="fresh", n_variants=1)
    first = fresh_seed_path(out).read_text()
    shutil.rmtree(out)  # dataset gone, seed still there: a rebuild must not silently replace it
    with pytest.raises(FileExistsError):
        build_dataset(out, partition="fresh", n_variants=1)
    assert fresh_seed_path(out).read_text() == first
    m = build_dataset(out, partition="fresh", n_variants=1, overwrite=True)
    second = fresh_seed_path(out).read_text()
    assert second != first
    assert check_seed_commitment(int(second), m["seed"])
    assert fresh_seed_path(out).stat().st_mode & 0o777 == 0o600


def test_explicit_fresh_seed_writes_no_seed_file(tmp_path, no_seed_env):
    _need_render_deps()
    from repere_suites.rca.bench.fixture import build_dataset, fresh_seed_path

    out = tmp_path / "fresh"
    build_dataset(out, partition="fresh", n_variants=1, secret=SECRET)
    assert not fresh_seed_path(out).exists()


@pytest.mark.parametrize("partition", ["frozen", "fresh"])
def test_private_partitions_are_owner_only(tmp_path, no_seed_env, partition):
    # Finding #15: answers and variant assets must not be world- or group-readable.
    _need_render_deps()
    import os

    from repere_suites.rca.bench.fixture import build_dataset

    out = tmp_path / partition
    old = os.umask(0o022)
    try:
        build_dataset(out, partition=partition, n_variants=1, secret=SECRET)
        assert os.umask(0o022) == 0o022, "the build must restore the caller's umask"
    finally:
        os.umask(old)
    assert out.stat().st_mode & 0o777 == 0o700
    assert (out / "scorer").stat().st_mode & 0o777 == 0o700
    for f in out.rglob("*"):
        want = 0o700 if f.is_dir() else 0o600
        assert f.stat().st_mode & 0o777 == want, f.relative_to(out)


def test_dev_partition_writes_no_seed_file(dev_dataset):
    from repere_suites.rca.bench.fixture import fresh_seed_path

    out, manifest, q, a = dev_dataset
    assert not fresh_seed_path(out).exists()


# ---------------------------------------------------------------------------
# Variant ids (finding #8) and reproducible rendering (finding #3)
# ---------------------------------------------------------------------------


def test_variant_id_carries_transform_version(dev_dataset, monkeypatch, tmp_path):
    out, manifest, q, a = dev_dataset
    variants = [r for r in q.values() if r["transform"]]
    for r in variants:
        assert re.fullmatch(rf"{re.escape(r['parent_id'])}-[a-z]+-v{r['transform']['version']}-[0-9a-f]{{8}}",
                            r["id"]), r["id"]
    from repere_suites.rca.bench.fixture import build_dataset

    # Bumping a transform's version changes every id of that transform (draws change too).
    monkeypatch.setattr(LinearClockDrift, "version", "99")
    other = tmp_path / "bumped"
    build_dataset(other, partition="dev", n_variants=2)
    bumped = {r["id"] for r in _read_jsonl(other / "inputs" / "questions.jsonl") if r["transform"]}
    old_cd = {r["id"] for r in variants if r["family"] == "clock_drift"}
    new_cd = {i for i in bumped if i.startswith("rca-syn-clockdrift-001-")}
    assert old_cd and new_cd and not (old_cd & new_cd)
    assert all("-v99-" in i for i in new_cd)
    # Other transforms keep their ids.
    assert {r["id"] for r in variants if r["family"] != "clock_drift"} <= bumped


def test_stationxml_carries_no_obspy_version(dev_dataset):
    out, manifest, q, a = dev_dataset
    xml = (out / q["rca-syn-deployment-001"]["assets"][0]["path"]).read_bytes()
    assert b"<Module>repere_suites.rca.bench.fixture</Module>" in xml
    assert not re.search(rb"<Module>[^<]*ObsPy", xml)
    assert b"<Created>2025-01-01T00:00:00.000000Z</Created>" in xml


def test_png_has_no_software_or_time_chunks(dev_dataset):
    out, manifest, q, a = dev_dataset
    png = (out / q["rca-syn-calfigure-001"]["assets"][0]["path"]).read_bytes()
    assert png.startswith(b"\x89PNG")
    assert b"Software" not in png and b"tIME" not in png
    assert b"matplotlib" not in png.lower()


def test_png_ignores_user_matplotlib_rc(monkeypatch):
    # Finding #3: the user's rcParams (dpi, fonts, style) must not change the bytes.
    _need_render_deps()
    import matplotlib

    from repere_suites.rca.bench.fixture import base_params, build_case

    cid = "rca-syn-calfigure-001"
    params = base_params()[cid]

    def render() -> bytes:
        _, _, files = build_case(cid, params, parent_id=cid, observation_id=cid, split="dev", partition="dev")
        return next(iter(files.values()))

    ref = render()
    with matplotlib.rc_context({"savefig.dpi": 200, "figure.dpi": 72, "font.size": 14,
                                "lines.linewidth": 5, "axes.facecolor": "#ffeeee", "savefig.bbox": "tight"}):
        assert render() == ref
    import matplotlib.style

    with matplotlib.style.context("ggplot"):
        assert render() == ref


def test_manifest_records_generator_versions(dev_dataset):
    import platform

    out, manifest, q, a = dev_dataset
    gen = manifest["generator"]
    assert gen["name"] == "repere_suites.rca.bench.fixture"
    assert set(gen["versions"]) == {"python", "numpy", "obspy", "matplotlib"}
    assert gen["versions"]["python"] == platform.python_version()
    import matplotlib
    import numpy
    import obspy

    assert gen["versions"]["numpy"] == numpy.__version__
    assert gen["versions"]["matplotlib"] == matplotlib.__version__
    assert gen["versions"]["obspy"] == obspy.__version__
    on_disk = json.loads((out / "scorer" / "manifest.json").read_text())
    assert on_disk["generator"] == gen


def test_readme_names_only_stations_in_use(dev_dataset):
    out, manifest, q, a = dev_dataset
    readme = (out / "inputs" / "README.md").read_text()
    assert "SYN03" not in readme
    for st in ("SYN01", "SYN02"):
        assert st in readme
