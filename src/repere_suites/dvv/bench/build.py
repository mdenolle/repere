"""Build the dv/v agent benchmark: public cases + seeded hidden variants.

Recipe for one variant (all random numbers come from the partition seed):

1. Start from one of codameter's public cases (a scenario such as "volcano",
   with its noise level, record length and, for the hard case, four station
   pairs and a depth target).
2. Re-draw the *true* velocity change: amplitudes, timing of the step, phase of
   the seasonal cycle, noise seed (``repere_suites.dvv.hidden.DVVGenerator``).
   The variant is kept only if codameter's textbook processing still recovers
   it better than "no change" - so it is a fair, solvable case.
3. Add **one** real-world nuisance from :mod:`repere.seismic_transforms`
   (or none): white noise, colored noise, clock shift, data gaps, amplitude
   changes. Cycling through them one per variant means a failure can be traced
   to the nuisance that caused it.
4. Score thresholds come from the *clean* version of the variant: a processor
   that removes the nuisance perfectly reaches the textbook error and scores 1;
   an answer no better than "no change" scores 0.

What is written (``docs/rca_dataset_format.md`` describes the layout)::

    <out>/inputs/questions.jsonl        what the agent is asked (no answers)
    <out>/inputs/assets/<id>/observed.npz  daily correlation functions (no truth)
    <out>/scorer/answers.jsonl          thresholds, recipe, nuisance parameters
    <out>/scorer/truth/<id>.npz         the true dv/v(t)
    <out>/scorer/manifest.json          sha256 of every file
    <out>/validate.py                   stand-alone checker

Partitions: ``dev`` uses a public seed (shareable, for developing agents);
``frozen`` uses a secret seed of at least 2**63 (the private test set, kept on
a gated Hugging Face repository); ``fresh`` draws a new seed for a one-off
contamination check. See ``docs/dvv_agent_benchmark.md``.

    pixi run -e rca python -m repere_suites.dvv.bench.build --partition dev --n-variants 6
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from repere.hidden import ensure_untracked_output
from repere.seismic_transforms import TRANSFORMS, stream_seed
from repere_suites.rca.bench import dataset as ds
from repere_suites.rca.bench.transforms import partition_seed

from . import DATASET_ID, SCHEMA_VERSION
from .prompts import param_question, series_question

VERSION = "v0.1"
NUISANCES = ("none", "white_noise", "colored_noise", "time_shift", "channel_gaps", "amplitude_variation")
# A configuration cannot repair missing days, so the parameter task skips gap variants.
PARAM_SKIPS = {"channel_gaps"}
TASKS = ("param", "series")
MAX_ATTEMPTS = 8
DATA_FILE = "observed.npz"


def _cm():
    from codameter import use_cases as uc

    from .._testbench import frugalmind, golden

    return golden(), uc, frugalmind()


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))


def observed_view(d: dict[str, Any]) -> dict[str, Any]:
    """What the agent may see: correlations, lags, days, sampling rate. Never the truth."""
    out = {k: d[k] for k in ("ccfs", "t", "days", "fs")}
    if d.get("channels") is not None:
        out["channels"] = d["channels"]
    return out


def geometry(obs: dict[str, Any]) -> dict[str, Any]:
    t = np.asarray(obs["t"])
    ch = obs.get("channels")
    return {"fs_hz": float(obs["fs"]), "nyquist_hz": float(obs["fs"]) / 2,
            "lag_min_s": float(t.min()), "lag_max_s": float(t.max()),
            "n_lags": int(t.size), "n_days": int(len(obs["days"])),
            "n_pairs": int(len(ch)) if ch is not None else 1}


def _recover_rms(d: dict[str, Any], obs: dict[str, Any], cfg: dict, eps: float) -> float:
    golden, _, _ = _cm()
    dd = {**d, **obs}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dvv, valid = golden.recover(dd, cfg, eps)
        return float(golden._rms(dvv, d["truth"], d["days"], valid))
    except Exception:  # noqa: BLE001 - the textbook recipe failing is information, recorded as NaN
        return float("nan")


def thresholds(clean_rms: float, rms_null: float, tol: float, rms_wrong_layer: float | None) -> dict:
    """codameter's scale, anchored on the clean variant (see module docstring)."""
    good = max(clean_rms * (1 + tol), clean_rms + 5e-5)
    bad_param = max(clean_rms * 6.0, 3.0e-3)
    if rms_wrong_layer is not None and np.isfinite(rms_wrong_layer) and rms_wrong_layer > good:
        bad_param = max(good * 1.5, rms_wrong_layer)
    bad_series = rms_null if rms_null > good else bad_param
    return {"rms_target": clean_rms, "rms_ceiling": good, "rms_bad_param": bad_param,
            "rms_bad_series": bad_series, "rms_null": rms_null}


def _save_npz(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        out[k] = a.astype(np.float32) if a.dtype.kind == "f" and a.ndim >= 2 else a
    with open(path, "wb") as fh:
        np.savez(fh, **out)


def make_case(item: dict, *, seed: int, index: int, nuisance: str, base: bool) -> dict[str, Any]:
    """One variant: recipe, clean + transformed observations, truth, thresholds."""
    from repere_suites.dvv.hidden import DVVGenerator

    golden, uc, _ = _cm()
    gen = DVVGenerator()
    for attempt in range(MAX_ATTEMPTS):
        if base:
            recipe = json.loads(json.dumps(item, default=list))
        else:
            rng = np.random.default_rng(stream_seed(seed, "dvv.bench.truth", item["id"], index, attempt))
            v = gen.make_variant(item, rng)
            v.gold = gen.reference(v.record)
            try:
                gen.validate(v)
            except ValueError:
                continue
            recipe = v.record
        ref = gen.reference(recipe)
        d = golden._build(recipe)
        app = recipe["use_case"]
        cfg = uc.recommend(app, **recipe.get("config", {}))
        eps = uc.eps_max(app)
        obs = observed_view(d)
        record = {"name": "none", "version": "0", "params": {}, "changes_truth": False}
        if nuisance != "none":
            tr = TRANSFORMS[nuisance](band_hz=tuple(cfg["band"])) if nuisance == "colored_noise" \
                else TRANSFORMS[nuisance]()
            applied = tr(obs, seed=seed, parent_id=item["id"], index=index * MAX_ATTEMPTS + attempt)
            obs, record = applied.data, applied.record
        naive = _recover_rms(d, obs, cfg, eps)
        # Solvable: unless the nuisance is one the textbook recipe is *expected* to fail
        # on (gaps, clock shifts: the agent must notice them), the textbook recipe must
        # still beat "no change" on the transformed data.
        if nuisance not in ("channel_gaps", "time_shift") and not (np.isfinite(naive) and naive < ref["rms_null"]):
            if base:
                break
            continue
        allv = np.ones(len(d["days"]), bool)
        wrong = (float(golden._rms(d["truth_other"], d["truth"], d["days"], allv))
                 if "truth_other" in d else None)
        th = thresholds(float(ref["expected"]["rms"]), float(ref["rms_null"]), float(recipe["rms_rel_tol"]), wrong)
        return {"recipe": recipe, "obs": obs, "truth": d["truth"], "truth_other": d.get("truth_other"),
                "days": d["days"], "cfg": golden._jsonable(cfg), "eps_max": eps, "thresholds": th,
                "naive_rms": naive, "transform": record, "attempt": attempt}
    raise RuntimeError(f"no solvable variant for {item['id']} / {nuisance} after {MAX_ATTEMPTS} attempts")


def build_dataset(out: Path, *, partition: str = "dev", n_variants: int = 6, include_base: bool | None = None,
                  secret: int | str | None = None, tasks: tuple[str, ...] = TASKS, overwrite: bool = False,
                  parents: list[str] | None = None) -> dict[str, Any]:
    """Write the dataset to ``out`` and return its manifest."""
    golden, _, frugalmind = _cm()
    out = Path(out)
    private = partition != "dev"
    if private:
        ensure_untracked_output(out)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty (use overwrite=True)")
        shutil.rmtree(out)
    old_umask = os.umask(0o077) if private else None
    try:
        seed, seed_record = partition_seed(partition, secret=secret)
        from repere_suites.dvv.hidden import DVVGenerator

        items = [i for i in DVVGenerator().public_items() if not parents or i["id"] in parents]
        include_base = (partition == "dev") if include_base is None else include_base
        plan: list[tuple[dict, int, str, bool]] = []
        for item in items:
            if include_base:
                plan.append((item, -1, "none", True))
            for k in range(n_variants):
                plan.append((item, k, NUISANCES[k % len(NUISANCES)], False))
        questions, answers = [], []
        for item, k, nuisance, base in plan:
            case = make_case(item, seed=seed, index=k, nuisance=nuisance, base=base)
            token = f"{stream_seed(seed, 'dvv.bench.id', item['id'], k) % 16**10:010x}"
            vid = f"{item['id']}-base" if base else f"dvv-{token}"
            asset_rel = f"{ds.ASSETS_DIR}/{vid}/{DATA_FILE}"
            _save_npz(out / asset_rel, case["obs"])
            truth_rel = f"scorer/truth/{vid}.npz"
            tr = {"truth": case["truth"], "days": case["days"]}
            if case["truth_other"] is not None:
                tr["truth_other"] = case["truth_other"]
            _save_npz(out / truth_rel, tr)
            geo = geometry(case["obs"])
            scenario = frugalmind._scenario_text(case["recipe"])
            n_with_data = int(np.isfinite(np.asarray(case["obs"]["ccfs"])).all(axis=1).sum())
            common_q = {"parent_id": item["id"], "observation_id": item["id"], "family": "dvv",
                        "split": "test" if private else "dev", "use_case": case["recipe"]["use_case"],
                        "grade": case["recipe"]["grade"], "geometry": geo,
                        "assets": [{"path": asset_rel, "kind": "npz",
                                    "sha256": ds.sha256_file(out / asset_rel)}],
                        "data_file": DATA_FILE, "variant_id": vid}
            common_a = {"parent_id": item["id"], "variant_id": vid, "use_case": case["recipe"]["use_case"],
                        "eps_max": case["eps_max"], "transform": case["transform"], "recipe": case["recipe"],
                        "naive_rms": case["naive_rms"], "truth_file": truth_rel,
                        "provenance": {"generator": "repere_suites.dvv.bench.build", "version": VERSION,
                                       "partition": partition, "index": k, "attempt": case["attempt"],
                                       "codameter": _codameter_version()}}
            th = case["thresholds"]
            if "param" in tasks and nuisance not in PARAM_SKIPS:
                qid = f"{vid}-param"
                questions.append({"id": qid, "task_type": "param_recommendation", **common_q,
                                  "question": param_question(scenario, geo),
                                  "answer_format": {"fields": [{"name": n} for n in
                                                               ("estimator", "band", "window", "stack",
                                                                "reference", "gate")]}})
                answers.append({"id": qid, "reference": case["cfg"], **common_a,
                                "scoring": {"kind": "config", "rms_ceiling": th["rms_ceiling"],
                                            "rms_bad": th["rms_bad_param"], **th}})
            if "series" in tasks:
                qid = f"{vid}-series"
                questions.append({"id": qid, "task_type": "dvv_series", **common_q,
                                  "question": series_question(scenario, geo, DATA_FILE),
                                  "answer_format": {"fields": [{"name": "dvv", "type": "series",
                                                                "length": geo["n_days"]}]}})
                answers.append({"id": qid, "reference": {"dvv": truth_rel}, **common_a,
                                "scoring": {"kind": "series", "rms_ceiling": th["rms_ceiling"],
                                            "rms_bad": th["rms_bad_series"],
                                            "min_coverage": round(0.9 * n_with_data / geo["n_days"], 4), **th}})
        ds.write_jsonl(out / ds.QUESTIONS, questions)
        ds.write_jsonl(out / ds.ANSWERS, answers)
        (out / "inputs" / "README.md").write_text(_readme(partition, len(questions)))
        tpl = Path(ds.__file__).parent / "templates" / "validate.py"
        shutil.copyfile(tpl, out / "validate.py")
        from repere.seismic_transforms import describe

        return ds.build_manifest(out, dataset_id=DATASET_ID, version=VERSION, synthetic=True,
                                 extra={"schema_dvv": SCHEMA_VERSION, "partition": partition, "seed": seed_record,
                                        "nuisances": list(NUISANCES), "transform_rules": describe(),
                                        "generator": {"name": "repere_suites.dvv.bench.build",
                                                      "codameter": _codameter_version(),
                                                      "numpy": np.__version__}})
    finally:
        if old_umask is not None:
            os.umask(old_umask)


def _codameter_version() -> str:
    """Version plus the exact commit pip installed (PEP 610 direct_url.json), e.g. 0.3.0+4d9c019."""
    from importlib import metadata

    import codameter

    try:
        info = json.loads(metadata.distribution("codameter").read_text("direct_url.json") or "{}")
        commit = (info.get("vcs_info") or {}).get("commit_id")
    except (metadata.PackageNotFoundError, ValueError):
        commit = None
    return f"{codameter.__version__}+{commit}" if commit else codameter.__version__


def _readme(partition: str, n: int) -> str:
    return (f"# codameter agent benchmark ({partition} partition)\n\n"
            f"{n} questions. Each question names one data file in `assets/<id>/observed.npz`: daily\n"
            "ambient-noise cross-correlation functions (`ccfs`, days x lag samples), lag times `t` (s),\n"
            "`days`, sampling rate `fs` (Hz) and, for multi-pair cases, `channels` (pairs x days x lags).\n"
            "The true velocity change is not in these files. Synthetic data generated with codameter.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: $REPERE_EVAL_DATA_DIR/datasets/dvv_agent_<partition>")
    ap.add_argument("--partition", default="dev", choices=["dev", "frozen", "fresh"])
    ap.add_argument("--n-variants", type=int, default=6, help="variants per public case (nuisances cycle)")
    ap.add_argument("--secret-seed", default=os.environ.get("REPERE_DVV_SECRET_SEED"),
                    help="frozen/fresh only; an integer >= 2**63. Prefer the environment variable "
                         "REPERE_DVV_SECRET_SEED (a command-line value shows in the process list and "
                         "shell history). Never commit it.")
    ap.add_argument("--tasks", default="param,series")
    ap.add_argument("--parents", default=None, help="comma-separated public case ids (default: all)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.out is None:
        root = os.environ.get("REPERE_EVAL_DATA_DIR") or Path(__file__).resolve().parents[4] / "data" / "private"
        a.out = Path(root) / "datasets" / f"dvv_agent_{a.partition}"
    m = build_dataset(a.out, partition=a.partition, n_variants=a.n_variants, secret=a.secret_seed,
                      tasks=tuple(a.tasks.split(",")), overwrite=a.overwrite,
                      parents=a.parents.split(",") if a.parents else None)
    errs = ds.validate_dataset(a.out)
    print(f"wrote {m['n_questions']} questions to {a.out}; validation: {'ok' if not errs else errs}")
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
