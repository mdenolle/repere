"""Hidden test split for the codameter dv/v suites (param_recommendation, dvv_series).

Public items are codameter's public golden sample (``golden.PUBLIC_SAMPLE_IDS``:
one easy, one medium, one hard recipe). A variant keeps its parent's grade
(motif, channel count, decorrelation, record length), application and, for the
hard grade, target depth. From a per-item stream derived from the secret master
seed it redraws:

- the imposed dv/v: amplitudes of the seasonal, drop and trend terms and the
  healing time (codameter's ``private_golden.secret_amp`` ranges), the seasonal
  phase and the event onset;
- the SNR around the parent's value (about +-20 %), and the noise and coda
  realization seed.

Two further rules are implemented and off by default, because each makes the
variants easier than their parents on the parity baseline (numbers in
``docs/dataset_submission.md`` section 5e): redrawing the application, and
redrawing the hard grade's target depth. Turn them on with
``DVVGenerator(vary_application=True, vary_target=True)``.

Gold is recomputed, never edited. The imposed dv/v(t) is a pure function of
the recipe (``golden._build``), and the expected RMS that sets each row's
scoring band is the recommended config run through ``golden.recover`` (the
reference implementation), as ``golden.regenerate_manifest`` does.

Output: ``<out>/codameter_golden/cases.json`` and ``manifest.json``, the layout
``CODAMETER_GOLDEN_DIR`` expects. ``repere_suites.dvv.suite`` points codameter
at it when present. The public recipes are included unchanged, so the
validation rows keep loading.

Needs codameter (``requirements-dvv.txt``, pinned 9c3259b). It is imported
lazily; without it ``--rules`` works and building raises ImportError.
"""

from __future__ import annotations

import json
from pathlib import Path

from repere.hidden import HiddenSplitGenerator, Rule, Variant

OUTPUT_DIR = "codameter_golden"

APPLICATIONS = (
    "volcano",
    "earthquake_fault",
    "landslide",
    "groundwater",
    "cryosphere",
    "geothermal",
)
# codameter.private_golden: log-uniform factor in [1/(1+J), 1+J] on these
# amplitudes and timescale, phase anywhere in the year, onset in the middle 30%.
AMP_JITTER = 0.35
JITTERED = ("seasonal", "drop", "trend", "tau")
PHASE_RANGE = (0.0, 365.25)
ONSET_FRAC_RANGE = (0.35, 0.65)
# SNR: parent x exp(U(-0.2, 0.2)), about +-20 %. Not clipped to the grade's
# range: the public easy item sits at its top (12), and clipping made every easy
# variant noisier than its parent.
SNR_JITTER = 0.2
# Realization seeds far from the public ones (100-329 in golden._SEED_BASE).
SEED_RANGE = (10_000, 2**31 - 1)

RULES = (
    Rule(
        "dvv_amplitude",
        "imposed dv/v: seasonal amplitude, coseismic drop, long-term trend, healing time tau",
        f"golden.AMP value for the parent's application x log-uniform "
        f"[1/{1 + AMP_JITTER:g}, {1 + AMP_JITTER:g}]; sign and order of magnitude kept",
        "all three public items",
        "the answer series changes; same range as codameter.private_golden",
    ),
    Rule(
        "dvv_timing",
        "seasonal phase and event onset",
        f"phase uniform {PHASE_RANGE[0]:g}-{PHASE_RANGE[1]:g} days; onset at "
        f"{ONSET_FRAC_RANGE[0]:g}-{ONSET_FRAC_RANGE[1]:g} of the record (public: 0.5)",
        "all (the onset matters for medium and hard)",
        "where the drop sits and when the seasonal peaks are unknown",
    ),
    Rule(
        "noise",
        "SNR of the daily CCFs; noise and coda realization seed",
        f"SNR = parent x exp(U(-{SNR_JITTER:g}, {SNR_JITTER:g})) (public: 12, 4.78, "
        f"3.33); seed uniform {SEED_RANGE[0]}-{SEED_RANGE[1]}",
        "all",
        "keeps the parent's SNR class",
    ),
)

# Implemented, off by default: each biases the parity baseline upward
# (3 test seeds, K=4: application +0.06 to +0.08, target +0.03 to +0.10).
OPTIONAL_RULES = (
    Rule(
        "application",
        "use case: scenario text, synthesis band, recommended config, eps_max",
        "uniform over the 6 codameter applications",
        "all (vary_application=True)",
        "changes the param_recommendation prompt; variants score higher than parents",
    ),
    Rule(
        "target_depth",
        "which layer the hard case asks for, and the matching band",
        "uniform over {shallow, deep}",
        "hard grade (vary_target=True)",
        "the public hard item targets deep (skill 0.49); shallow targets are easier",
    ),
)


def _cm():
    try:
        from codameter import use_cases as uc

        from ._testbench import golden as _golden

        golden = _golden()
    except ImportError as exc:
        raise ImportError(
            "the dv/v hidden-split generator needs codameter; install the pinned "
            "commit from requirements-dvv.txt"
        ) from exc
    return golden, uc


def _key(recipe: dict) -> str:
    """Cache key: the recipe without the fields that do not change the arrays."""
    drop = {"id", "split", "visibility", "note"}
    return json.dumps(
        {k: v for k, v in recipe.items() if k not in drop}, sort_keys=True, default=list
    )


class DVVGenerator(HiddenSplitGenerator):
    suite = "codameter"
    rules_version = "1"
    rules = RULES
    # Baseline: recovery skill 1 - rms/rms_null of codameter's recommended
    # config (rms_null = error of a no-change series), mean over items. Public
    # sample mean 0.700; variant means 0.656-0.687 over 4 test seeds
    # (docs/dataset_submission.md 5e). 0.10 is about twice the largest gap seen.
    parity_tolerance = 0.10

    def __init__(self, *, vary_application: bool = False, vary_target: bool = False) -> None:
        self.vary_application = vary_application
        self.vary_target = vary_target
        if vary_application or vary_target:
            # A switched-on rule is a different rule set: its own streams and label.
            self.rules_version = "1" + "+application" * vary_application + "+target" * vary_target
            self.rules = RULES + tuple(
                r
                for r, on in zip(OPTIONAL_RULES, (vary_application, vary_target), strict=True)
                if on
            )
        self._cache: dict[str, dict] = {}

    # ---- inputs -------------------------------------------------------------
    def public_items(self) -> list[dict]:
        golden, _ = _cm()
        sample = set(golden.PUBLIC_SAMPLE_IDS)
        return [
            json.loads(json.dumps(c, default=list))
            for c in golden._build_cases()
            if c["id"] in sample
        ]

    # ---- reference implementation -----------------------------------------
    def reference(self, recipe: dict) -> dict:
        """Recommended config on the recipe's synthetic: expected metrics + skill."""
        key = _key(recipe)
        if key in self._cache:
            return self._cache[key]
        import numpy as np

        golden, uc = _cm()
        d = golden._build(recipe)
        app = recipe["use_case"]
        cfg = uc.recommend(app, **recipe.get("config", {}))
        eps = uc.eps_max(app)
        dvv, valid = golden.recover(d, cfg, eps)
        expected = {
            "config": golden._jsonable(cfg),
            "eps_max": eps,
            "rms": golden._rms(dvv, d["truth"], d["days"], valid),
        }
        allv = np.ones(len(d["days"]), bool)
        if "truth_other" in d:
            expected["rms_wrong_layer"] = golden._rms(d["truth_other"], d["truth"], d["days"], allv)
        null = golden._rms(np.zeros_like(d["truth"]), d["truth"], d["days"], allv)
        out = {
            "expected": expected,
            "n_days": int(len(d["days"])),
            "rms_null": float(null),
            "max_abs_truth": float(np.max(np.abs(d["truth"]))),
        }
        self._cache[key] = out
        return out

    # ---- rules --------------------------------------------------------------
    def make_variant(self, item: dict, rng) -> Variant:
        import numpy as np

        golden, _ = _cm()
        # Both optional draws are always taken, so a switch changes nothing else.
        drawn_app = APPLICATIONS[int(rng.integers(len(APPLICATIONS)))]
        drawn_target = ("shallow", "deep")[int(rng.integers(2))]
        app = drawn_app if self.vary_application else item["use_case"]
        base = golden.AMP[app]
        lj = np.log1p(AMP_JITTER)
        amp = {k: float(base[k]) * float(np.exp(rng.uniform(-lj, lj))) for k in JITTERED}
        amp["phase"] = float(rng.uniform(*PHASE_RANGE))
        amp["onset_frac"] = float(rng.uniform(*ONSET_FRAC_RANGE))
        snr = round(float(item["snr"] * np.exp(rng.uniform(-SNR_JITTER, SNR_JITTER))), 2)
        seed = int(rng.integers(*SEED_RANGE))

        recipe = {k: v for k, v in item.items() if k not in ("note", "config", "target")}
        recipe.update(
            id="pending",
            use_case=app,
            snr=snr,
            seed=seed,
            amp=amp,
            split="test",
            visibility="private",
        )
        params = {"use_case": app, "snr": snr, "seed": seed, **amp}
        if item.get("two_layer"):
            target = drawn_target if self.vary_target else item["target"]
            shallow, deep = golden._depth_bands(app)
            recipe["target"] = target
            recipe["config"] = {"band": list(shallow if target == "shallow" else deep)}
            recipe["note"] = (
                "The medium is depth-dependent: a shallow near-surface layer "
                "(coseismic drop + hydrological seasonal) sits above a deep layer "
                "(long-term trend). "
                + (
                    "You must resolve the SHALLOW near-surface response."
                    if target == "shallow"
                    else "You must resolve the DEEP long-term trend."
                )
                + " The band selects the depth."
            )
            params["target"] = target
        return Variant(parent_id=item["id"], index=0, record=recipe, params=params)

    def recompute_gold(self, variant: Variant) -> dict:
        return self.reference(variant.record)

    def set_gold(self, variant: Variant, gold: dict) -> None:
        variant.gold = gold  # written to manifest.json, keyed by the recipe id

    def validate(self, variant: Variant) -> None:
        import numpy as np

        _, uc = _cm()
        g = variant.gold
        rms = g["expected"]["rms"]
        if not np.isfinite(rms):
            raise ValueError("reference recovery returned no valid epochs")
        eps = uc.eps_max(variant.record["use_case"])
        if g["max_abs_truth"] >= eps:
            raise ValueError(f"|dv/v| {g['max_abs_truth']:.4f} exceeds eps_max {eps}")
        if rms >= g["rms_null"]:
            raise ValueError("the recommended config does no better than a flat series")

    def baseline(self, record: dict) -> float:
        g = self.reference(record)
        skill = 1.0 - g["expected"]["rms"] / g["rms_null"]
        return float(min(1.0, max(0.0, skill)))

    # ---- output -------------------------------------------------------------
    def generate(self, master: int, n_variants: int, public_items=None) -> list[Variant]:
        variants = super().generate(master, n_variants, public_items)
        for v in variants:
            r = v.record
            r["id"] = f"{r['grade']}-{r['use_case']}-h{self.id_token(master, v.parent_id, v.index)}"
        return sorted(variants, key=lambda v: v.record["id"])

    def _manifest_entry(self, recipe: dict, gold: dict) -> dict:
        golden, _ = _cm()
        entry = {
            "id": recipe["id"],
            "grade": recipe["grade"],
            "use_case": recipe["use_case"],
            "motif": recipe["motif"],
            "split": golden.case_split(recipe),
            "visibility": golden.case_visibility(recipe),
            "years": recipe["years"],
            "snr": recipe["snr"],
            "seed": recipe["seed"],
            "channels": recipe["channels"],
            "decorr": recipe["decorr"],
            "rms_rel_tol": recipe["rms_rel_tol"],
            "n_days": gold["n_days"],
            "expected": gold["expected"],
        }
        if recipe.get("two_layer"):
            entry["two_layer"] = True
            entry["target"] = recipe["target"]
        return entry

    def write(self, variants: list[Variant], public_items: list[dict], out_dir: Path) -> list[Path]:
        golden, _ = _cm()
        cases = list(public_items) + [v.record for v in variants]
        entries = [self._manifest_entry(c, self.reference(c)) for c in public_items]
        entries += [self._manifest_entry(v.record, v.gold) for v in variants]
        target = Path(out_dir) / OUTPUT_DIR
        target.mkdir(parents=True, exist_ok=True)
        cases_path = target / golden.CASES_FILE
        cases_path.write_text(json.dumps({"cases": cases}, indent=2) + "\n")
        manifest = {
            "version": golden.MANIFEST_VERSION,
            "grades": list(golden.GRADES),
            "cases": entries,
        }
        man_path = target / "manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return [cases_path, man_path]
