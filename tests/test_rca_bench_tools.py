"""E5 tool helpers in ``repere_suites.rca.bench.tools``: path confinement and time parsing.

Plain-function tests only (no Inspect, no network). Tests of ``_resolve``'s
lexical rules live in ``test_rca_bench_config.py``; these cover the on-disk
rules (symlinks, existence) and naive-time handling.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from repere_suites.rca.bench import tools

REL = "inputs/assets/case-a/XX.SYN01_timing_pulses.csv"


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "ds"
    (r / "inputs" / "assets" / "case-a").mkdir(parents=True)
    (r / "scorer").mkdir()
    (r / "scorer" / "answers.jsonl").write_text('{"id": "x", "reference": {}}\n')
    (r / REL).write_text("reference_time_utc,station_time_utc\n")
    return r


# --- #12: _resolve follows links only to inside inputs/assets ---------------


def test_resolve_returns_real_path_of_listed_file(root):
    assert tools._resolve(root, {REL}, REL) == (root / REL).resolve()
    assert tools._resolve(root, {REL}, "XX.SYN01_timing_pulses.csv") == (root / REL).resolve()


def test_resolve_refuses_symlink_into_scorer(root):
    rel = "inputs/assets/case-a/notes.jsonl"
    (root / rel).symlink_to(Path("..") / ".." / ".." / "scorer" / "answers.jsonl")
    with pytest.raises(tools.ToolPathError):
        tools._resolve(root, {rel}, rel)
    with pytest.raises(tools.ToolPathError):
        tools._resolve(root, {rel}, "notes.jsonl")


def test_resolve_with_symlinked_assets_dir_stays_in_link_target(tmp_path):
    root = tmp_path / "ds"
    (root / "inputs").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere" / "case-a"
    elsewhere.mkdir(parents=True)
    (elsewhere / "f.csv").write_text("x\n")
    (root / "inputs" / "assets").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    # resolves inside (inputs/assets).resolve() by construction, so the listed
    # file is readable, but never anything outside the link target
    rel = "inputs/assets/case-a/f.csv"
    assert tools._resolve(root, {rel}, rel) == (elsewhere / "f.csv").resolve()


def test_resolve_refuses_missing_file_and_directory(root):
    with pytest.raises(tools.ToolPathError, match="does not exist"):
        tools._resolve(root, {"inputs/assets/case-a/gone.csv"}, "inputs/assets/case-a/gone.csv")
    with pytest.raises(tools.ToolPathError):
        tools._resolve(root, {"inputs/assets/case-a"}, "inputs/assets/case-a")


# --- #19: naive times are UTC, whatever the host zone -----------------------


@pytest.fixture
def los_angeles(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset unavailable")
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("s", [
    "2024-05-01T00:04:00",
    "2024-05-01 00:04:00",
    "2024-05-01T00:04:00Z",
    "2024-05-01T00:04:00+00:00",
    "2024-05-01T00:04:00 UTC",
    "2024-05-01 00:04:00UTC",
    " 2024-05-01T00:04:00.000Z ",
    "2024-05-01T02:04:00+02:00",
])
def test_parse_t_reads_naive_as_utc(los_angeles, s):
    assert os.environ["TZ"] == "America/Los_Angeles"
    assert tools._parse_t(s) == datetime(2024, 5, 1, 0, 4, tzinfo=timezone.utc)


def test_clock_drift_query_time_naive_equals_z(los_angeles, tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    csv = tmp_path / "pulses.csv"
    rows = ["reference_time_utc,station_time_utc"]
    for day in range(5):
        ref = datetime(2024, 4, 1 + day, tzinfo=timezone.utc)
        sta = ref.timestamp() + 0.1 * day + 1.0
        rows.append(f"{ref.strftime('%Y-%m-%dT%H:%M:%S')}Z,"
                    f"{datetime.fromtimestamp(sta, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')}Z")
    csv.write_text("\n".join(rows) + "\n")
    a = tools.clock_drift_fit(csv, "2024-04-21T00:00:00")
    b = tools.clock_drift_fit(csv, "2024-04-21T00:00:00Z")
    assert a["offset_at_query_s"] == pytest.approx(b["offset_at_query_s"])
    assert b["offset_at_query_s"] == pytest.approx(1.0 + 0.1 * 20, abs=1e-6)
