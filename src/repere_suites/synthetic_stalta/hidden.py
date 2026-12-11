"""Hidden test split for the Ridgecrest synthetic STA/LTA suite.

Two plans share the synthesis code below.

``SyntheticStaltaGenerator`` (rules version 2, ``pixi run build-hidden
synthetic_stalta --n-variants K``) builds K variants of every public case in
``cases.yaml``. Each variant keeps its parent's difficulty class (clean, low
amplitude, noisy, two events, noise only) and redraws where the event sits and
how strong signal and noise are, from a per-item stream derived from the secret
master seed (``repere.hidden.derive_seed``).

``legacy_v02_variants`` is the plan ``scripts/build_synthetic_stalta.py --split
test`` has always used: ten cases from one sequential stream seeded directly
with the master seed. It is kept byte-for-byte so a hidden split already built
with the script can be rebuilt from the same seed.

Gold is never edited: an onset is the reference onset ``t0`` plus the delay the
variant applied, where ``t0`` is the classic STA/LTA trigger on the clean
Ridgecrest trace (the reference implementation, see
``scripts/build_synthetic_stalta.py::_reference_onset``) and is the gold of the
public ``p1-baseline`` case.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from repere.hidden import HiddenSplitGenerator, Rule, Variant

from .items import CASES_PATH
from .scorers import metric_pick_f1

OUTPUT_NAME = "synthetic_stalta_test.yaml"

# Parameters of each public case in cases.yaml, as built by
# scripts/build_synthetic_stalta.py::_build_cases. `kind` sets the rule family;
# shift (s), scale and noise (fraction of the clean trace's peak amplitude) are
# the parent values the variants are drawn around.
PARENTS: dict[str, dict[str, Any]] = {
    "p1-baseline": {"kind": "single", "shift": 0.0, "scale": 1.0, "noise": 0.0},
    "p2-low-amplitude": {"kind": "single", "shift": 0.0, "scale": 0.25, "noise": 0.0},
    "p3-additive-noise": {"kind": "single", "shift": 0.0, "scale": 1.0, "noise": 0.15},
    "p4-time-shift": {"kind": "single", "shift": 20.0, "scale": 1.0, "noise": 0.0},
    "p5-two-events": {"kind": "two", "shift": 0.0, "gap": 55.0, "second": 0.6},
    "p6-high-noise": {"kind": "single", "shift": 0.0, "scale": 1.0, "noise": 0.30},
    "p7-late-shift": {"kind": "single", "shift": 40.0, "scale": 1.0, "noise": 0.0},
    "p8-half-signal-plus-noise": {"kind": "single", "shift": 0.0, "scale": 0.5, "noise": 0.15},
    "n1-gaussian-noise": {"kind": "noise", "level": 0.15},
    "n3-low-noise": {"kind": "noise", "level": 0.045},
    "n2-real-preevent-noise": {"kind": "real_noise"},
}

# Ranges, derived from the public cases (see PARENTS): delays 0-40 s, amplitude
# 0.25-1, noise 0-0.30 of peak, one two-event case at a 55 s gap and 0.6x.
SHIFT_RANGE = (0.0, 45.0)  # s; onset stays in [t0, t0 + 45] of a 100 s record
JITTER = 1.25  # log-uniform factor in [1/1.25, 1.25] on amplitude and noise
PAD_NOISE = 0.15  # noise level before a delayed event, as in public p4/p7
TWO_FIRST_SHIFT = (0.0, 10.0)
TWO_GAP_MIN = 40.0  # s; second onset beyond the first event's coda triggers
TWO_LAST_ONSET = 85.0  # s; second onset at most here, so its arrival is recorded
TWO_SECOND_AMP = (0.5, 0.8)
EDGE_S = 10.0  # an onset must sit at least LTA from the start and 10 s from the end

RULES = (
    Rule(
        "event_delay",
        "onset of the single event: the clean trace is delayed and the gap "
        "filled with Gaussian noise at 0.15 of peak",
        f"uniform {SHIFT_RANGE[0]:g}-{SHIFT_RANGE[1]:g} s (public: 0, 20, 40 s)",
        "single-event cases p1-p4, p6-p8",
        "moves where the event sits, so a memorized onset is wrong",
    ),
    Rule(
        "amplitude",
        "signal amplitude relative to the parent",
        f"parent x log-uniform [1/{JITTER:g}, {JITTER:g}] (public: 0.25, 0.5, 1)",
        "single-event cases",
        "keeps the parent's SNR class",
    ),
    Rule(
        "noise_level",
        "additive Gaussian noise level (fraction of the clean peak), new realization",
        f"parent x log-uniform [1/{JITTER:g}, {JITTER:g}]; noise-free parents stay "
        "noise-free (public: 0, 0.15, 0.30)",
        "single-event cases and Gaussian-noise negatives n1, n3",
        "keeps the parent's SNR class",
    ),
    Rule(
        "two_event_timing",
        "first-event delay, gap to the second event, second-event amplitude",
        f"delay {TWO_FIRST_SHIFT[0]:g}-{TWO_FIRST_SHIFT[1]:g} s; gap {TWO_GAP_MIN:g} s "
        f"to second onset <= {TWO_LAST_ONSET:g} s; amplitude "
        f"{TWO_SECOND_AMP[0]:g}-{TWO_SECOND_AMP[1]:g}x (public: 0 s, 55 s, 0.6x)",
        "two-event case p5",
        "both onsets move",
    ),
    Rule(
        "real_noise_shift",
        "circular shift and polarity of the tiled real pre-event noise, level jitter",
        f"shift uniform over the record; polarity +-1; level x log-uniform "
        f"[1/{JITTER:g}, {JITTER:g}]",
        "real-noise negative n2",
        "a negative stays a negative; its samples change",
    ),
)


def _jitter(rng) -> float:
    import numpy as np

    return float(np.exp(rng.uniform(-np.log(JITTER), np.log(JITTER))))


def _record(
    case_id: str, waveform, onsets: list[float], template: dict, *, rnd: bool = True
) -> dict:
    """A row in the public cases.yaml shape, marked test/private."""
    data = [round(float(v), 4) for v in waveform] if rnd else list(waveform)
    return {
        "id": case_id,
        "transform": "hidden",
        "expected_detection": len(onsets) > 0,
        "onsets_s": onsets,
        "sampling_rate": template["sampling_rate"],
        "npts": int(len(data)),
        "sta_s": template["sta_s"],
        "lta_s": template["lta_s"],
        "thr_on": template["thr_on"],
        "thr_off": template["thr_off"],
        "onset_tolerance_s": template.get("onset_tolerance_s", 1.5),
        "split": "test",
        "visibility": "private",
        "waveform": data,
    }


def reference_picks(waveform, case: dict, min_separation_s: float = 30.0) -> list[float]:
    """Reference baseline detector: classic STA/LTA, coda triggers declustered.

    obspy ``classic_sta_lta`` + ``trigger_onset`` with the case's own STA, LTA
    and thresholds; a trigger within ``min_separation_s`` of the last kept onset
    is treated as coda of that event. Used only for the difficulty-parity check.
    """
    import numpy as np
    from obspy.signal.trigger import classic_sta_lta, trigger_onset

    sr = float(case["sampling_rate"])
    x = np.asarray(case["waveform"], float)
    cft = classic_sta_lta(x, int(case["sta_s"] * sr), int(case["lta_s"] * sr))
    kept: list[float] = []
    for on, _off in trigger_onset(cft, case["thr_on"], case["thr_off"]):
        t = float(on) / sr
        if not kept or t - kept[-1] > min_separation_s:
            kept.append(t)
    return kept


class SyntheticStaltaGenerator(HiddenSplitGenerator):
    """Rules version 2: K variants per public case, per-item streams."""

    suite = "synthetic_stalta"
    rules_version = "2"
    rules = RULES
    # Mean pick-F1 of `reference_picks` on the 11 public cases is 0.697; the
    # variant mean was 0.697 for 3 test seeds at K=4 and 0.694 at K=12
    # (docs/dataset_submission.md 5e). 0.05 is one item in twenty flipping class.
    parity_tolerance = 0.05
    seed_env_vars = ("REPERE_STALTA_TEST_SEED",)

    def __init__(self, cases_path: Path | None = None) -> None:
        self.cases_path = Path(cases_path) if cases_path else CASES_PATH
        self.signal = None
        self.t0: float | None = None
        self.meta: dict = {}

    # ---- inputs -------------------------------------------------------------
    def public_items(self) -> list[dict]:
        doc = yaml.safe_load(self.cases_path.read_text())
        self.meta = dict(doc.get("meta", {}))
        return [c for c in doc["cases"] if c.get("split") == "validation"]

    def prepare(self, public_items: list[dict]) -> None:
        import numpy as np

        unknown = [c["id"] for c in public_items if c["id"] not in PARENTS]
        if unknown:
            raise KeyError(
                f"no modification rule for public case(s) {unknown}; add them to "
                "repere_suites.synthetic_stalta.hidden.PARENTS"
            )
        base = next(c for c in public_items if c["id"] == "p1-baseline")
        self.signal = np.asarray(base["waveform"], float)
        self.t0 = float(base["onsets_s"][0])

    # ---- rules --------------------------------------------------------------
    def make_variant(self, item: dict, rng) -> Variant:
        import numpy as np

        s, sr = self.signal, float(item["sampling_rate"])
        n, amp = len(s), float(np.max(np.abs(s)))
        parent = PARENTS[item["id"]]
        kind = parent["kind"]
        params: dict[str, Any] = {"kind": kind}

        if kind == "single":
            pad = int(round(rng.uniform(*SHIFT_RANGE) * sr))
            scale = parent["scale"] * _jitter(rng)
            noise = parent["noise"] * _jitter(rng)
            x = np.concatenate([PAD_NOISE * amp * rng.standard_normal(pad), scale * s])[:n]
            if noise > 0:
                x = x + noise * amp * rng.standard_normal(n)
            params.update(shift=pad / sr, scale=scale, noise=noise)
        elif kind == "two":
            pad = int(round(rng.uniform(*TWO_FIRST_SHIFT) * sr))
            last = TWO_LAST_ONSET - self.t0 - pad / sr
            gap_n = int(round(rng.uniform(TWO_GAP_MIN, max(TWO_GAP_MIN, last)) * sr))
            second = float(rng.uniform(*TWO_SECOND_AMP))
            x = np.concatenate([PAD_NOISE * amp * rng.standard_normal(pad), s])[:n]
            late = np.concatenate([np.zeros(pad + gap_n), second * s])[:n]
            x[: len(late)] += late
            params.update(shift=pad / sr, gap=gap_n / sr, second=second)
        elif kind == "noise":
            level = parent["level"] * _jitter(rng)
            x = level * amp * rng.standard_normal(n)
            params.update(level=level)
        else:  # real_noise
            roll = int(rng.integers(n))
            sign = float(rng.choice([-1.0, 1.0]))
            factor = _jitter(rng)
            x = sign * factor * np.roll(np.asarray(item["waveform"], float), roll)
            params.update(roll=roll, sign=sign, factor=factor)

        rec = _record("pending", x, [], item)
        return Variant(parent_id=item["id"], index=0, record=rec, params=params)

    def recompute_gold(self, variant: Variant) -> list[float]:
        p, t0 = variant.params, self.t0
        if p["kind"] == "single":
            return [round(t0 + p["shift"], 2)]
        if p["kind"] == "two":
            return [round(t0 + p["shift"], 2), round(t0 + p["shift"] + p["gap"], 2)]
        return []

    def set_gold(self, variant: Variant, gold: list[float]) -> None:
        variant.record["onsets_s"] = gold
        variant.record["expected_detection"] = bool(gold)

    def validate(self, variant: Variant) -> None:
        import numpy as np

        r = variant.record
        x = np.asarray(r["waveform"], float)
        dur = r["npts"] / r["sampling_rate"]
        if not np.all(np.isfinite(x)) or float(np.std(x)) == 0.0:
            raise ValueError("waveform is not finite or is flat")
        for t in r["onsets_s"]:
            if not (r["lta_s"] <= t <= dur - EDGE_S):
                raise ValueError(f"onset {t} s outside [{r['lta_s']}, {dur - EDGE_S}] s")
        o = r["onsets_s"]
        if len(o) == 2 and o[1] - o[0] < TWO_GAP_MIN - 1e-6:
            raise ValueError("two-event gap below the rule minimum")

    def baseline(self, record: dict) -> float:
        picks = reference_picks(record["waveform"], record)
        return metric_pick_f1(
            picks, list(record["onsets_s"]), tolerance=record.get("onset_tolerance_s", 1.5)
        )

    # ---- output -------------------------------------------------------------
    def generate(self, master: int, n_variants: int, public_items=None) -> list[Variant]:
        variants = super().generate(master, n_variants, public_items)
        for v in variants:
            v.record["id"] = f"t-{self.id_token(master, v.parent_id, v.index)}"
        # Sort by the opaque id so file order does not reveal the parent.
        return sorted(variants, key=lambda v: v.record["id"])

    def write(self, variants: list[Variant], public_items: list[dict], out_dir: Path) -> list[Path]:
        meta = {
            **self.meta,
            "generator": {
                "suite": self.suite,
                "rules_version": self.rules_version,
                "n_variants_per_item": max(v.index for v in variants) + 1,
                "parity_tolerance": self.parity_tolerance,
            },
        }
        out = Path(out_dir) / OUTPUT_NAME
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = {"meta": meta, "cases": [v.record for v in variants]}
        out.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
        return [out]


# ---------------------------------------------------------------------------
# Rules version 1: the plan of scripts/build_synthetic_stalta.py --split test.
# One stream, np.random.default_rng(master), consumed in this exact order. Kept
# byte-identical to the pre-refactor script (tests/test_hidden_split.py).
# ---------------------------------------------------------------------------
LEGACY_RULES = (
    Rule("event_delay", "single-event onset delay", "uniform 5-55 s", "6 positives"),
    Rule("amplitude", "signal amplitude", "uniform 0.2-1.0 of the clean trace", "6 positives"),
    Rule(
        "noise_level", "noise before and over the event", "uniform 0.05-0.30 of peak", "6 positives"
    ),
    Rule("two_event_gap", "gap to a 0.7x second event", "uniform 35-70 s", "1 two-event case"),
    Rule("negative_noise", "Gaussian noise level", "uniform 0.05-0.35 of peak", "3 negatives"),
)


def legacy_v02_variants(seed, t0: float, master: int, detector: dict, sr: float) -> list[Variant]:
    """The ten hidden cases of ``build_synthetic_stalta.py --split test``.

    ``seed`` is the clean (unrounded) trace, ``detector`` holds sta_s, lta_s,
    thr_on, thr_off. Returns variants whose ``record`` is the exact row the
    script writes.
    """
    import numpy as np

    n = len(seed)
    amp = float(np.max(np.abs(seed)))
    rng = np.random.default_rng(master)
    tmpl = {"sampling_rate": sr, "onset_tolerance_s": 1.5, **detector}

    def noise(scale: float):
        return scale * amp * np.random.default_rng(int(rng.integers(1 << 30))).standard_normal(n)

    out: list[Variant] = []

    def add(case_id: str, data, onsets: list[float], params: dict) -> None:
        rec = _record(case_id, data, onsets, tmpl)
        out.append(Variant(parent_id="p1-baseline", index=len(out), record=rec, params=params))

    for i in range(6):
        shift = float(rng.uniform(5.0, 55.0))
        scale = float(rng.uniform(0.2, 1.0))
        nz = float(rng.uniform(0.05, 0.30))
        pad = int(shift * sr)
        data = np.concatenate([noise(nz)[:pad], scale * seed])[:n] + noise(nz)
        add(
            f"t-pos-{i + 1}",
            data,
            [round(t0 + shift, 2)],
            {"kind": "single", "shift": shift, "scale": scale, "noise": nz},
        )
    gap = float(rng.uniform(35.0, 70.0))
    second = np.concatenate([np.zeros(int(gap * sr)), 0.7 * seed])[:n]
    two = seed.copy()
    two[: len(second)] += second[: len(two)]
    add(
        "t-pos-two",
        two,
        [round(t0, 2), round(t0 + gap, 2)],
        {"kind": "two", "shift": 0.0, "gap": gap, "second": 0.7},
    )
    for i in range(3):
        level = float(rng.uniform(0.05, 0.35))
        add(f"t-neg-{i + 1}", noise(level), [], {"kind": "noise", "level": level})
    return out
