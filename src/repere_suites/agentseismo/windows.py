"""Private, time-shifted AgentSeismo cases from local SeisBench PNW records."""

import csv
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from repere.hidden import HiddenSplitGenerator, Rule, Variant
from repere.hidden.parity import ParityResult

from . import data


def station_key(row):
    return (row["source_event_id"], row["station_id"].replace(".--.", ".."))


def load_records(rows, root):
    import h5py

    needed = {station_key(row) for row in rows}
    index = {}
    with (root / "metadata.csv").open(newline="") as handle:
        for m in csv.DictReader(handle):
            sta = ".".join(
                m[k]
                for k in (
                    "station_network_code",
                    "station_code",
                    "station_location_code",
                    "station_channel_code",
                )
            )
            key = (m["event_id"], sta.replace(".--.", ".."))
            if key in needed:
                if key in index:
                    raise ValueError("Ambiguous PNW record")
                index[key] = m
    with h5py.File(root / "waveforms.hdf5", "r") as f:
        order = f["data_format"]["component_order"][()].decode()
        if sorted(order) != sorted("ZNE"):
            raise ValueError("Expected Z, N and E components")
        for row in rows:
            m = index.get(station_key(row))
            if m is None:
                raise ValueError(f"Missing PNW trace for {row['trace_id']}")
            fs = float(m["trace_sampling_rate_hz"])
            if fs != row["sampling_rate_hz"] or fs != 100:
                raise ValueError("Sampling rate mismatch")
            delta = datetime.fromisoformat(
                row["window_start_time"].replace("Z", "+00:00")
            ) - datetime.fromisoformat(m["trace_start_time"].replace("Z", "+00:00"))
            offset = delta.total_seconds() * fs
            start = round(offset)
            if abs(offset - start) > 0.01:
                raise ValueError("Window start is off the sample grid")
            for ph in "PS":
                analyst = float(m[f"trace_{ph}_arrival_sample"])
                expected = start + row[f"{ph.lower()}_arrival_sample"]
                if not np.isfinite(analyst) or abs(analyst - expected) > 1:
                    raise ValueError(f"Analyst pick mismatch for {row['trace_id']}")
            bucket, pos = m["trace_name"].split("$")
            raw = f["data"][bucket][int(pos.split(",")[0])]
            yield dict(
                row,
                id=row["trace_id"],
                start=start,
                raw=raw[[order.index(c) for c in "ZNE"]],
            )


def window(row):
    start, n = row["start"], row["window_length_samples"]
    x = row["raw"][:, start : start + n]
    if start < 0 or x.shape != (3, n) or not np.isfinite(x).all() or (np.ptp(x, axis=1) == 0).any():
        raise ValueError("Incomplete or invalid waveform")
    return x


class PickingWindows(HiddenSplitGenerator):
    suite = "agentseismo_windows"
    rules = (
        Rule(
            "window origin",
            "shift both labels and waveform",
            "51–200 samples either way",
        ),
    )
    parity_tolerance = 0.05

    def __init__(self, length=2000):
        self.length = length

    def public_items(self):
        _, rows = data.phase_picking()
        selected = [r for r in rows if r["window_length_samples"] == self.length]
        if not selected:
            raise ValueError("Unknown window length")
        directory = os.environ.get("PNW_DATASET_DIR")
        if not directory:
            raise ValueError("Set PNW_DATASET_DIR to the authorized SeisBench PNW archive")
        return list(load_records(selected, Path(directory)))

    def make_variant(self, item, rng):
        p, s = item["p_arrival_sample"], item["s_arrival_sample"]
        n, start = item["window_length_samples"], item["start"]
        # Leave half a second at both edges. Do not wrap or pad data.
        shifts = [
            d
            for d in range(-200, 201)
            if abs(d) > 50
            and 50 <= p - d < s - d < n - 50
            and 0 <= start + d <= item["raw"].shape[1] - n
        ]
        if not shifts:
            raise ValueError("No valid hidden window")
        d = int(rng.choice(shifts))
        return Variant("", 0, dict(item, start=start + d), {"shift": d, "parent": item})

    def recompute_gold(self, variant):
        a = variant.params
        return {k: a["parent"][k] - a["shift"] for k in ("p_arrival_sample", "s_arrival_sample")}

    def set_gold(self, variant, gold):
        variant.record.update(gold)

    def validate(self, variant):
        parent = variant.params["parent"]
        for key in ("p_arrival_sample", "s_arrival_sample"):
            if parent["start"] + parent[key] != variant.record["start"] + variant.record[key]:
                raise ValueError("Changed absolute arrival")
        if np.array_equal(window(variant.record), window(parent)):
            raise ValueError("Duplicate public waveform")

    def baseline(self, record):
        return onset_hit(record, "p")

    def write(self, variants, public_items, out_dir):
        raise NotImplementedError("Private windows stay in memory")


def onset_hit(record, phase):
    """Blind energy-ratio proxy on vertical (P) or combined horizontal (S) components."""
    samples = window(record)
    channels = samples[:1] if phase == "p" else samples[1:]
    power = np.sum(channels.astype(float) ** 2, axis=0)
    energy = np.convolve(power, np.ones(50), "valid")
    pick = 50 + int(np.argmax(energy[50:] / (energy[:-50] + 1e-12)))
    return float(abs(pick - record[f"{phase}_arrival_sample"]) <= 50)


def s_parity(comparison):
    """Check S separately so a P improvement cannot conceal an S regression."""
    rows = comparison.variants
    n = len(rows)
    result = ParityResult(
        suite="agentseismo_windows_s",
        n_public=n,
        n_variants=n,
        mean_public=sum(onset_hit(v.params["parent"], "s") for v in rows) / n,
        mean_variant=sum(onset_hit(v.record, "s") for v in rows) / n,
        tolerance=comparison.parity.tolerance,
    )
    if not result.ok:
        raise ValueError(f"S difficulty parity failed: {result}")
    return result
