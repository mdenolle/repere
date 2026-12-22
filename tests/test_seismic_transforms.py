"""repere.seismic_transforms: determinism, recorded parameters, ranges, no change to the truth."""
from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy", reason="needs the rca environment (pixi run -e rca ...); the default CI environment has no numpy")

from repere.seismic_transforms import TRANSFORMS, TimeShift, describe, stream_seed  # noqa: E402


def _data(n_pairs: int = 0, nd: int = 120, nl: int = 401, fs: float = 20.0) -> dict:
    rng = np.random.default_rng(0)
    t = (np.arange(nl) - nl // 2) / fs
    base = np.exp(-np.abs(t) / 3) * np.sin(2 * np.pi * 1.0 * t)
    ccfs = base[None] + 0.01 * rng.standard_normal((nd, nl))
    d = {"ccfs": ccfs, "t": t, "days": np.arange(nd, dtype=float), "fs": fs}
    if n_pairs:
        ch = np.stack([ccfs + 0.01 * rng.standard_normal((nd, nl)) for _ in range(n_pairs)])
        d["channels"], d["ccfs"] = ch, ch.mean(axis=0)
    return d


def test_stream_seed_is_stable_and_label_sensitive():
    assert stream_seed(1, "a", 2) == stream_seed(1, "a", 2)
    assert stream_seed(1, "a", 2) != stream_seed(1, "a", 3)
    assert stream_seed(1, "a", 2) != stream_seed(2, "a", 2)
    assert 0 <= stream_seed(5, "x") < 2**128


@pytest.mark.parametrize("name", sorted(TRANSFORMS))
@pytest.mark.parametrize("n_pairs", [0, 3])
def test_transform_is_deterministic_and_recorded(name, n_pairs):
    tr, d = TRANSFORMS[name](), _data(n_pairs)
    before = {k: np.array(v, copy=True) for k, v in d.items() if isinstance(v, np.ndarray)}
    a = tr(d, seed=7, parent_id="p", index=0)
    b = tr(d, seed=7, parent_id="p", index=0)
    c = tr(d, seed=7, parent_id="p", index=1)
    # same seed and labels -> identical arrays and record; another index -> other parameters
    np.testing.assert_array_equal(a.data["ccfs"], b.data["ccfs"])
    assert a.record == b.record
    assert a.record["params"] != c.record["params"]
    # the record is plain JSON, names the rule and its version, and never claims to change the truth
    json.dumps(a.record)
    assert a.record["name"] == name and a.record["version"] and a.record["changes_truth"] is False
    # the input is not modified; the output keeps the layout
    for k, v in before.items():
        np.testing.assert_array_equal(d[k], v)
    assert a.data["ccfs"].shape == d["ccfs"].shape
    if n_pairs:
        assert a.data["channels"].shape == d["channels"].shape
    # re-applying the recorded parameters reproduces the data without the seed
    np.testing.assert_array_equal(tr.apply(d, a.record["params"])["ccfs"], a.data["ccfs"])


@pytest.mark.parametrize("name", sorted(TRANSFORMS))
def test_only_gaps_make_missing_data(name):
    out = TRANSFORMS[name]()(_data(), seed=3, parent_id="p").data["ccfs"]
    assert np.isnan(out).any() == (name == "channel_gaps")


def test_gap_fraction_and_dead_pair_ranges():
    d = _data(n_pairs=3, nd=400)
    for i in range(20):
        r = TRANSFORMS["channel_gaps"]()(d, seed=11, parent_id="p", index=i)
        missing_days = np.isnan(r.data["ccfs"]).all(axis=1).mean()
        assert 0.0 < missing_days <= 0.20
        dp = r.record["params"]["dead_pair"]
        assert 0 <= dp["pair"] < 3 and 0.09 <= (dp["days"][1] - dp["days"][0]) / 400 <= 0.31


def test_noise_level_within_declared_range():
    d = _data()
    std = float(np.std(d["ccfs"]))
    for i in range(10):
        r = TRANSFORMS["white_noise"]()(d, seed=5, parent_id="p", index=i)
        added = float(np.std(r.data["ccfs"] - d["ccfs"]))
        assert 0.02 * std <= added <= 0.3 * std


def test_time_shift_moves_both_branches_the_same_way():
    """A clock error delays the whole correlation; dv/v would stretch the branches in opposite directions."""
    d = _data(nd=50)
    tr = TimeShift()
    p = tr(d, seed=2, parent_id="p").record["params"]
    shifts = TimeShift.shifts(d["days"], p)
    k = int(np.argmax(np.abs(shifts)))
    assert abs(shifts[k]) > 0
    out = tr.apply(d, p)["ccfs"][k]
    lag = np.argmax(np.correlate(out, d["ccfs"][k], mode="full")) - (len(out) - 1)
    assert np.sign(lag) == np.sign(shifts[k]) or abs(shifts[k]) * d["fs"] < 0.5


def test_describe_lists_every_rule():
    rows = describe()
    assert {r["name"] for r in rows} == set(TRANSFORMS)
    assert all(r["description"] for r in rows)
