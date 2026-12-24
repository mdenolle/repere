"""Scientific tools for condition E5, as Inspect tools confined to one case's assets.

Each tool takes an asset path *relative to the dataset root* (as listed in
the question) and refuses any other path, so a tool call can read the case's
own files and nothing else: not ``scorer/``, not another case.

``list_case_files``         the assets attached to the question
``read_stationxml_epochs``  channel epochs and sensor descriptions (ObsPy)
``fit_clock_drift``         least-squares linear fit of station − reference time
``find_waveform_gaps``      gaps between MiniSEED segments (ObsPy ``get_gaps``)

These mirror what an RCA scientist would do with ObsPy; the clock fit uses the
chronfix sign convention (Δt > 0: station clock late).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_NAMES = ("list_case_files", "read_stationxml_epochs", "fit_clock_drift", "find_waveform_gaps")


class ToolPathError(ValueError):
    pass


def _resolve(root: Path, allowed: set[str], path: str) -> Path:
    """The real path of one of this case's assets, named by its listed path or bare file name.

    The file must exist and resolve (symlinks followed) inside ``<root>/inputs/assets``;
    anything else, including a link out to ``scorer/``, raises :class:`ToolPathError`.
    """
    rel = path.strip().lstrip("./")
    if rel not in allowed:
        # Accept the bare file name when it identifies one allowed asset.
        matches = [a for a in allowed if Path(a).name == Path(rel).name]
        if len(matches) != 1:
            raise ToolPathError(f"{path!r} is not one of this case's files: {sorted(allowed)}")
        rel = matches[0]
    try:
        p = (Path(root) / rel).resolve(strict=True)
    except OSError as exc:
        raise ToolPathError(f"{rel!r} does not exist") from exc
    if not p.is_relative_to((Path(root) / "inputs" / "assets").resolve()) or not p.is_file():
        raise ToolPathError(f"{rel!r} is not a file under inputs/assets/")
    if p.stat().st_nlink > 1:
        raise ToolPathError(f"{rel!r} is a hard link")
    return p


def _parse_t(s: str) -> datetime:
    """ISO-8601 time as aware UTC. A naive time is UTC (never the host's zone);
    a trailing ``Z`` or ``UTC`` is accepted."""
    t = s.strip()
    if t.upper().endswith("UTC"):
        t = t[:-3].rstrip()
    dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# Plain functions (testable without Inspect) -----------------------------------


def stationxml_epochs(p: Path) -> list[dict[str, Any]]:
    from obspy import read_inventory

    inv = read_inventory(str(p))
    out = []
    for net in inv:
        for sta in net:
            for ch in sta:
                out.append({"seed_id": f"{net.code}.{sta.code}.{ch.location_code}.{ch.code}",
                            "start": ch.start_date.isoformat() + "Z",
                            "end": ch.end_date.isoformat() + "Z" if ch.end_date else None,
                            "sample_rate_hz": ch.sample_rate,
                            "sensor": ch.sensor.description if ch.sensor else None})
    return sorted(out, key=lambda r: r["start"])


def clock_drift_fit(p: Path, query_time: str | None = None) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    df = pd.read_csv(p, comment="#")
    ref = [_parse_t(x) for x in df.iloc[:, 0]]
    sta = [_parse_t(x) for x in df.iloc[:, 1]]
    t0 = ref[0]
    x = np.array([(r - t0).total_seconds() / 86400 for r in ref])
    y = np.array([(s - r).total_seconds() for s, r in zip(sta, ref, strict=True)])
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    out = {"n_points": int(len(x)), "t0": t0.isoformat().replace("+00:00", "Z"),
           "drift_s_per_day": float(slope), "offset_at_t0_s": float(intercept),
           "residual_rms_s": float(np.sqrt(np.mean(resid**2))),
           "convention": "delta_t = station_time - reference_time; positive = station clock late"}
    if query_time:
        dq = (_parse_t(query_time) - t0).total_seconds() / 86400
        out["query_time"] = query_time
        out["offset_at_query_s"] = float(intercept + slope * dq)
    return out


def waveform_gaps(p: Path) -> dict[str, Any]:
    from obspy import read

    st = read(str(p))
    st.sort()
    gaps = []
    for g in st.get_gaps():
        net, sta, loc, cha, t_end, t_next, delta_s, nsamp = g
        fs = st.select(network=net, station=sta, location=loc, channel=cha)[0].stats.sampling_rate
        gaps.append({"seed_id": f"{net}.{sta}.{loc}.{cha}",
                     "last_sample_before_gap": t_end.isoformat() + "Z",
                     "first_sample_after_gap": t_next.isoformat() + "Z",
                     "first_missing_sample": (t_end + 1.0 / fs).isoformat() + "Z",
                     "n_missing_samples": int(round((t_next - t_end) * fs)) - 1,
                     "sampling_rate_hz": fs})
    return {"n_segments": len(st), "gaps": gaps}


# Inspect tool factories --------------------------------------------------------


def make_tools(dataset_root: Path, asset_paths: list[str]) -> list[Any]:
    from inspect_ai.tool import ToolError, tool

    root = Path(dataset_root)
    allowed = set(asset_paths)

    def guarded(fn, *args):
        try:
            return json.dumps(fn(*args), default=str)
        except ToolPathError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:  # report, do not crash the sample
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

    @tool
    def list_case_files():
        async def execute() -> str:
            """List the data files attached to this question.

            Returns:
                JSON list of the file paths (relative to the dataset root), sorted.
            """
            return json.dumps(sorted(allowed))

        return execute

    @tool
    def read_stationxml_epochs():
        async def execute(path: str) -> str:
            """Read a StationXML file and list every channel epoch with its sensor description.

            Args:
                path: Path of the StationXML file, as listed with the question.

            Returns:
                JSON list of epochs (seed_id, start, end, sample_rate_hz, sensor), sorted by start.
            """
            return await asyncio.to_thread(guarded, lambda q: stationxml_epochs(_resolve(root, allowed, q)), path)

        return execute

    @tool
    def fit_clock_drift():
        async def execute(path: str, query_time: str = "") -> str:
            """Fit a straight line to clock error (station time minus reference time) against time.

            Args:
                path: Path of the CSV of reference_time_utc, station_time_utc pairs.
                query_time: Optional ISO-8601 UTC time at which to evaluate the fitted clock error.

            Returns:
                JSON with drift_s_per_day, offset_at_t0_s, residual_rms_s and, if query_time is given,
                offset_at_query_s.
            """
            return await asyncio.to_thread(guarded, lambda q, t: clock_drift_fit(_resolve(root, allowed, q), t or None), path, query_time)

        return execute

    @tool
    def find_waveform_gaps():
        async def execute(path: str) -> str:
            """Find gaps between segments of a MiniSEED file.

            Args:
                path: Path of the MiniSEED file, as listed with the question.

            Returns:
                JSON with the number of segments and, per gap, the first missing sample time and the number
                of missing samples.
            """
            return await asyncio.to_thread(guarded, lambda q: waveform_gaps(_resolve(root, allowed, q)), path)

        return execute

    return [list_case_files(), read_stationxml_epochs(), fit_clock_drift(), find_waveform_gaps()]


__all__ = ["TOOL_NAMES", "clock_drift_fit", "make_tools", "stationxml_epochs", "waveform_gaps"]
