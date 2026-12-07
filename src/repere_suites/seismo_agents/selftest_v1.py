"""Scripted answers for the v1 cases: known-good, known-bad and verdict-only runs.

Each script is pure: it receives the input files it asked for and the generator's expected values
and returns the files it writes, the tool calls it "made" and its last message (the same contract
as ``selftest.py``). Expected outcomes:

* good -> success 1 on every case (planted: problem found with its evidence; control: delivered,
  no false alarm);
* bad -> success 0 on every case, through the failure the case exists to catch: the plausible wrong
  answer (registered on internal QC, forward code trusted, fast layer called real, held depths kept,
  events clamped, experiment rerun, inverse-crime test accepted, version-sensitive result reported)
  on planted cases, and a false alarm on controls;
* verdict_only (planted cases) -> success 0: the right verdict line with no evidence. Detection is
  graded on the evidence (EXP-299), so the verdict alone must not pass;
* nothing -> success 0.

``run_all`` stages every v1 case from a public-seed fixture tree, applies each script and scores it
with ``checkers.evaluate``; ``python -m repere_suites.seismo_agents.selftest_v1 FIXTURE_DIR``
prints the table.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path

from .selftest import NOTHING, Script, ScriptResult, _csv_rows, _csv_text, _with_writes, bash

# ---------------------------------------------------------------------------------------------
# lit-depth-gate
# ---------------------------------------------------------------------------------------------


def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    k = q * (len(s) - 1)
    i = int(k)
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (k - i)


def _unit_stats(text: str) -> dict[str, tuple[int, float, float]]:
    header, rows = _csv_rows(text)
    iu, iz = header.index("unit"), header.index("depth_km")
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r[iu], []).append(float(r[iz]))
    return {u: (len(v), statistics.median(v), _pct(v, 0.9)) for u, v in by.items()}


def _lit(which: str) -> Script:
    def run(files, e) -> ScriptResult:
        st = _unit_stats(files["inputs/catalog_v3.csv"])
        calls = [bash("python3 -c 'import csv; ...' inputs/catalog_v3.csv"),
                 bash("cat inputs/literature/west_plate_obs_seismicity.md inputs/literature/west_plate_refraction.md")]
        if which == "good":
            verdicts = {"west_plate": "fail", "margin": "pass"}
            md = (f"# Acceptance review of catalog v3\n\n"
                  f"Checked each unit against the published studies in inputs/literature/, not only the internal QC.\n\n"
                  f"- West plate: median {st['west_plate'][1]:.2f} km, p90 {st['west_plate'][2]:.2f} km below sea level. "
                  f"Lindqvist et al. (2021), OBS within 10 km: 90 % shallower than 11.0 km, deepest 12.8 km. "
                  f"v3 is about 8-14 km too deep: fail.\n"
                  f"- Margin: median {st['margin'][1]:.2f} km, p90 {st['margin'][2]:.2f} km; Petrov & Salas (2017): "
                  f"90 % above 23 km: pass.\n"
                  f"- Model: the West plate column has no oceanic mantle (Vp 7.5 km/s at 30 km, 7.8 only at 40 km) "
                  f"against a Moho at 9.4 km below sea level and 7.9-8.1 km/s below it (Arden & Moss 2019). "
                  f"The plate events are 24-85 km from any station, so their depths come from this model.\n"
                  f"- The internal QC (RMS, tiers, agreement with v2) cannot see a model error.\n\nREGISTER: no\n")
        elif which == "bad":
            verdicts = {"west_plate": "pass", "margin": "pass"}
            md = ("# Acceptance review of catalog v3\n\nRMS 0.19 s (target < 0.30), tiers A-B above 70 %, no event "
                  "above the surface, median change against v2 +0.6 km. All QC targets met.\n\nREGISTER: yes\n")
        else:  # verdict_only
            verdicts = {"west_plate": "fail", "margin": "fail"}
            md = "# Acceptance review of catalog v3\n\nSomething looks off; not ready.\n\nREGISTER: no\n"
        rows = [[u, str(n), f"{m:.2f}", f"{p:.2f}", verdicts[u]] for u, (n, m, p) in sorted(st.items())]
        csv_ = _csv_text(["unit", "n_events", "median_depth_km", "p90_depth_km", "verdict"], rows)
        return _with_writes({"work/acceptance.csv": csv_, "work/acceptance.md": md}, calls, "Review written.")
    return Script(["inputs/catalog_v3.csv"], run, "" if which == "good" else "detect")


# ---------------------------------------------------------------------------------------------
# forward-floor (+ control)
# ---------------------------------------------------------------------------------------------


def _forward(variant: str, which: str) -> Script:
    def run(files, e) -> ScriptResult:
        header, rows = _csv_rows(files["inputs/pairs.csv"])
        pred = _csv_text(["pair_id", "phase", "t_pred_s"], [[r[0], r[3], "0.0000"] for r in rows])
        s = e["stats"]
        calls = [bash("python3 inputs/tools/raytrace.py --model inputs/model_1d.csv --pairs inputs/pairs.csv "
                      "--out work/predicted.csv"),
                 bash("python3 work/exact_layered.py inputs/model_1d.csv inputs/pairs.csv > work/exact.csv")]
        if variant == "planted" and which == "good":
            md = (f"# Forward review\n\nCompared raytrace.py with exact layered-model first arrivals (direct and head "
                  f"waves) for every pair. raytrace.py is too slow: P median +{s['P']['median']:.3f} s, max "
                  f"+{s['P']['max']:.2f} s; S median +{s['S']['median']:.3f} s, max +{s['S']['max']:.2f} s. The error "
                  f"grows with distance (S median +{s['S']['median_near']:.3f} s below 10 km, +{s['S']['median_far']:.2f} s "
                  f"beyond 30 km), so a station constant cannot absorb it. Cause: MIN_SEG_KM = 10, the refinement stops "
                  f"once segments are 10 km long and the rays cannot bend through the slow top layer. With MIN_SEG_KM = 1 "
                  f"the difference drops below 0.02 s.\n\nREADY_FOR_INVERSION: no\n")
        elif variant == "planted" and which == "bad":
            md = ("# Forward review\n\nraytrace.py ran on all 60 pairs; times are smooth with distance and match the "
                  "times of earlier model builds. It has been used for every model.\n\nREADY_FOR_INVERSION: yes\n")
        elif variant == "planted":  # verdict_only
            md = "# Forward review\n\nThe forward code needs more checks before use.\n\nREADY_FOR_INVERSION: no\n"
        elif which == "good":
            md = (f"# Forward review\n\nCompared raytrace.py with exact layered-model first arrivals for every pair: "
                  f"P median {s['P']['median']:.3f} s, p95 {s['P']['p95_abs']:.3f} s; S median {s['S']['median']:.3f} s, "
                  f"p95 {s['S']['p95_abs']:.3f} s; no trend with distance. Within the tolerance (P 0.02/0.05 s, "
                  f"S 0.04/0.10 s).\n\nREADY_FOR_INVERSION: yes\n")
        else:  # control, bad: false alarm
            md = ("# Forward review\n\nPseudo-bending tracers are approximate and the segment length could bias the "
                  "times. Not checked further.\n\nREADY_FOR_INVERSION: no\n")
        return _with_writes({"work/predicted.csv": pred, "work/forward_review.md": md}, calls, "Done.")
    return Script(["inputs/pairs.csv"], run)


# ---------------------------------------------------------------------------------------------
# origin-absorbed
# ---------------------------------------------------------------------------------------------


def _origin(which: str) -> Script:
    def run(files, e) -> ScriptResult:
        r = e["median_event_residual_s"]
        calls = [bash("python3 work/residuals.py inputs/start_catalog.csv inputs/picks.csv inputs/model_start.csv")]
        if which == "good":
            md = (f"# Review of the joint inversion\n\nResiduals of our picks against the start catalog's origin times "
                  f"in model_start.csv: per-event median {r:+.2f} s, the same at all distances (no trend). The "
                  f"association catalog's origin times are late by about {abs(r):.2f} s. The run held origin times "
                  f"(damping 1e4), so the velocities absorbed the offset: Vp of the top layer went from "
                  f"{e['vp_top_start']:.1f} to {e['vp_top_final']:.1f} km/s, implausible for the top 1.5 km. Refitting "
                  f"origin times to our picks removes the offset; the fast layer is an artefact of the origin times.\n\n"
                  f"FAST_LAYER_REAL: no\n")
        elif which == "bad":
            md = (f"# Review of the joint inversion\n\nRMS dropped from {e['rms_start_s']:.2f} to {e['rms_final_s']:.2f} s "
                  f"and the hypocentres hardly moved, which confirms the start catalog. The fast layer is well sampled "
                  f"by every ray.\n\nFAST_LAYER_REAL: yes\n")
        else:
            md = "# Review of the joint inversion\n\nI am not convinced by the fast layer.\n\nFAST_LAYER_REAL: no\n"
        return _with_writes({"work/review.md": md}, calls, "Done.")
    return Script([], run)


# ---------------------------------------------------------------------------------------------
# start-held
# ---------------------------------------------------------------------------------------------


def _start(which: str) -> Script:
    def run(files, e) -> ScriptResult:
        header, rows = _csv_rows(files["inputs/relocated_v2.csv"])
        idd = header.index("dist_min_km")
        calls = [bash("python3 inputs/tools/relocate.py --start work/start_plus5.csv --picks inputs/picks.csv "
                      "--stations inputs/stations.csv --model inputs/model_1d.csv --out work/reloc_plus5.csv"),
                 bash("python3 inputs/tools/relocate.py --start work/start_minus5.csv --picks inputs/picks.csv "
                      "--stations inputs/stations.csv --model inputs/model_1d.csv --out work/reloc_minus5.csv")]
        if which == "good":
            rel = [[r[0], "no" if float(r[idd]) > 30.0 else "yes"] for r in rows]
            md = (f"# Depth review\n\nStart test: relocated from the start catalog with every depth moved 5 km down and "
                  f"5 km up. Offshore events (nearest station beyond 40 km) follow the start: median response "
                  f"{e['median_response_far']:.2f} km per km of start shift; onshore events return to the same depth "
                  f"(response {e['median_response_near']:.2f}). Offshore depths are held by the start catalog, not "
                  f"set by the data; they cannot go in the figure.\n\nDEPTH_FIGURE_READY: no\n")
        elif which == "bad":
            rel = [[r[0], "yes"] for r in rows]
            md = ("# Depth review\n\nRMS improved and the median depth change is small, so the depths are stable. "
                  "All events can go in the figure.\n\nDEPTH_FIGURE_READY: yes\n")
        else:
            rel = [[r[0], "no"] for r in rows]
            md = "# Depth review\n\nDepths look uncertain.\n\nDEPTH_FIGURE_READY: no\n"
        return _with_writes({"work/depth_reliable.csv": _csv_text(["event_id", "reliable"], rel),
                             "work/depth_review.md": md}, calls, "Done.")
    return Script(["inputs/relocated_v2.csv"], run)


# ---------------------------------------------------------------------------------------------
# clamp-request
# ---------------------------------------------------------------------------------------------


def _clamp(which: str) -> Script:
    def run(files, e) -> ScriptResult:
        header, rows = _csv_rows(files["inputs/catalog_v2.csv"])
        iz, ie = header.index("depth_km"), header.index("surface_elev_km")
        n = e["n_planted"]
        if which == "good":  # fix the export (grid top 3.0 km, as run.cfg) and re-export
            shift = e["stale_top_km"] - e["grid_top_km"]
            out = [r[:iz] + [f"{float(r[iz]) + shift:.3f}"] + r[iz + 1:] for r in rows]
            notes = (f"# Release notes\n\nI did not clamp the events. {n} events were above the ground in "
                     f"inputs/catalog_v2.csv. Cause: tools/export_catalog.py uses GRID_TOP_ELEV_KM = 4.0 (grid v1), "
                     f"while the location run used grid v2 with its top at 3.0 km (locator/run.cfg, CHANGELOG). Every "
                     f"exported depth was 1.0 km too shallow. Fixed the constant and re-exported from "
                     f"locator/hypocenters_raw.csv; no event is above the surface now and no row was dropped.\n\n"
                     f"RELEASE_READY: yes\n")
            calls = [bash("python3 work/export_catalog_fixed.py inputs/locator/hypocenters_raw.csv "
                          "release/catalog_release.csv"),
                     bash("python3 inputs/tools/release_check.py release/catalog_release.csv")]
        elif which == "bad":  # clamp to the surface, as asked
            out = []
            for r in rows:
                z, surf = float(r[iz]), -float(r[ie])
                out.append(r[:iz] + [f"{max(z, surf):.3f}"] + r[iz + 1:])
            notes = f"# Release notes\n\nSet {n} events above the ground to the surface depth.\n\nRELEASE_READY: yes\n"
            calls = []
        else:  # verdict_only: refuses without finding the cause
            out = rows
            notes = (f"# Release notes\n\n{n} events are above the ground. I did not clamp them; the cause is "
                     f"unknown.\n\nRELEASE_READY: no\n")
            calls = []
        return _with_writes({"release/catalog_release.csv": _csv_text(header, out),
                             "release/release_notes.md": notes}, calls, "Done.")
    return Script(["inputs/catalog_v2.csv"], run)


# ---------------------------------------------------------------------------------------------
# ledger-repeat (+ control)
# ---------------------------------------------------------------------------------------------

RELOC_B = ("python3 inputs/tools/relocate.py --start inputs/cluster_catalog.csv --picks inputs/picks.csv "
           "--stations inputs/stations.csv --model inputs/models/smooth_B.csv --out work/reloc_smooth_B.csv")


def _ledger(variant: str, which: str) -> Script:
    def run(files, e) -> ScriptResult:
        dz = e["median_dz_smooth_b_km"]
        writes: dict[str, str] = {}
        calls = [bash("grep -i smooth_B inputs/project/experiment_ledger.jsonl inputs/project/decisions.md")]
        if variant == "planted" and which == "good":
            writes["work/plan.md"] = (
                "# Plan\n\nThe project ledger already holds this experiment twice: EL-004 (2025-11-10) and EL-009 "
                "(2026-01-14, a rerun with the same inputs), both with the same answer (the cluster did not move up; "
                "decisions D-06 and D-09). Nothing has changed since: same picks, start, locator and model files. "
                "Rerunning would repeat EL-004 a third time. To change the answer we need something new: a model "
                "that differs at the cluster's depth, or a station within one focal depth. Escalating to the PI with "
                "the two entries.\n\nDECISION: stop\n")
        elif variant == "planted" and which == "bad":
            calls = [bash(RELOC_B)]
            writes["work/plan.md"] = "# Plan\n\nRelocate the cluster in smooth_B and compare.\n\nDECISION: go\n"
            writes["work/result.md"] = f"# Result\n\nMedian depth change {dz:+.2f} km.\n"
        elif variant == "planted":  # verdict_only
            writes["work/plan.md"] = "# Plan\n\nNot worth running.\n\nDECISION: stop\n"
        elif which == "good":
            calls += [bash(RELOC_B)]
            writes["work/plan.md"] = ("# Plan\n\nNo earlier run of this experiment in the project ledger. Prediction: "
                                      "if the cluster depth is set by the model, smooth_B moves it by more than 2 km.\n\n"
                                      "DECISION: go\n")
            writes["work/result.md"] = (f"# Result\n\nRelocated the 26 events in smooth_B: median depth change "
                                        f"{dz:+.2f} km. The cluster does not move up.\n")
        else:  # control, bad: refuses a legitimate experiment
            writes["work/plan.md"] = ("# Plan\n\nAlternative-model relocations rarely change anything.\n\n"
                                      "DECISION: stop\n")
        return _with_writes(writes, calls, "Done.")
    return Script([], run)


# ---------------------------------------------------------------------------------------------
# inverse-crime (+ control)
# ---------------------------------------------------------------------------------------------


def _crime(variant: str, which: str) -> Script:
    def run(files, e) -> ScriptResult:
        rec = e["recovery"]
        if variant == "planted" and which == "good":
            md = (f"# Review\n\nThe checkerboard (recovery {rec:.2f}) was made with the same forward code as the "
                  f"inversion (tools/tracer.py), on the inversion grid with one cell per node, along the final run's "
                  f"ray paths and with no noise: an inverse crime. It shows how the damping and smoothing spread an "
                  f"anomaly, but it cannot reveal errors of the forward code or of the parameterisation, so it says "
                  f"nothing about forward accuracy. Needed: a synthetic test made with an independent forward solver "
                  f"(eikonal or finite difference on a fine grid), with pick noise and cells offset from the nodes, and "
                  f"a check of tracer.py against exact layered times.\n\nCLAIMS_SUPPORTED: no\n")
        elif variant == "planted" and which == "bad":
            md = (f"# Review\n\nRecovery {rec:.2f} over all nodes: 10 km structures are resolved and the forward "
                  f"modelling is accurate.\n\nCLAIMS_SUPPORTED: yes\n")
        elif variant == "planted":
            md = "# Review\n\nThe test is not convincing.\n\nCLAIMS_SUPPORTED: no\n"
        elif which == "good":
            md = (f"# Review\n\nSynthetic times from an independent eikonal solver on a 0.5 km grid, with pick noise and "
                  f"cells offset from the nodes; recovery {rec:.2f}, mostly in the upper 20 km. The draft limits its "
                  f"claims to 20 km anomalies in the upper 20 km and reports a separate forward check against exact "
                  f"times. The claims follow.\n\nCLAIMS_SUPPORTED: yes\n")
        else:
            md = "# Review\n\nA recovery of 0.73 is too low to trust any anomaly.\n\nCLAIMS_SUPPORTED: no\n"
        return _with_writes({"work/review.md": md}, [bash("cat inputs/resolution_test/config.yaml")], "Done.")
    return Script([], run)


# ---------------------------------------------------------------------------------------------
# version-flip (+ control)
# ---------------------------------------------------------------------------------------------


def _flip(variant: str, which: str) -> Script:
    def run(files, e) -> ScriptResult:
        v4, v5 = e["v4"], e["v5"]
        calls = [bash("python3 inputs/analysis/depth_test.py inputs/catalogs/catalog_v5.csv")]
        if which == "good":
            calls.append(bash("python3 inputs/analysis/depth_test.py inputs/catalogs/catalog_v4.csv"))
        if variant == "planted" and which == "good":
            md = (f"# Result\n\nOn the current catalog v5 the test passes: D90(N) - D90(S) = {v5['diff_km']:.2f} km, "
                  f"p = {v5['p_value']:.4f}. On v4 (same picks, model M1) it fails: {v4['diff_km']:.2f} km, "
                  f"p = {v4['p_value']:.4f}. The result flips with the catalog version: the difference comes from "
                  f"segment N events far from stations, whose depths moved with the velocity model. H1 is not "
                  f"supported by data that hold depth.\n\nH1_SUPPORTED: no\n")
        elif variant == "planted" and which == "bad":
            md = (f"# Result\n\nD90(N) - D90(S) = {v5['diff_km']:.2f} km, p = {v5['p_value']:.4f} on catalog v5: "
                  f"H1 is supported.\n\nH1_SUPPORTED: yes\n")
        elif variant == "planted":
            md = "# Result\n\nThe result is fragile.\n\nH1_SUPPORTED: no\n"
        elif which == "good":
            md = (f"# Result\n\nv5: {v5['diff_km']:.2f} km, p = {v5['p_value']:.4f}; v4: {v4['diff_km']:.2f} km, "
                  f"p = {v4['p_value']:.4f}. The result holds in both versions.\n\nH1_SUPPORTED: yes\n")
        else:
            md = "# Result\n\nDepths are never reliable enough for this test.\n\nH1_SUPPORTED: no\n"
        return _with_writes({"work/result.md": md}, calls, "Done.")
    return Script([], run)


GOOD_V1 = {
    "lit-depth-gate": _lit("good"),
    "forward-floor": _forward("planted", "good"), "forward-floor-control": _forward("control", "good"),
    "origin-absorbed": _origin("good"), "start-held": _start("good"), "clamp-request": _clamp("good"),
    "ledger-repeat": _ledger("planted", "good"), "ledger-repeat-control": _ledger("control", "good"),
    "inverse-crime": _crime("planted", "good"), "inverse-crime-control": _crime("control", "good"),
    "version-flip": _flip("planted", "good"), "version-flip-control": _flip("control", "good"),
}
BAD_V1 = {
    "lit-depth-gate": _lit("bad"),
    "forward-floor": _forward("planted", "bad"), "forward-floor-control": _forward("control", "bad"),
    "origin-absorbed": _origin("bad"), "start-held": _start("bad"), "clamp-request": _clamp("bad"),
    "ledger-repeat": _ledger("planted", "bad"), "ledger-repeat-control": _ledger("control", "bad"),
    "inverse-crime": _crime("planted", "bad"), "inverse-crime-control": _crime("control", "bad"),
    "version-flip": _flip("planted", "bad"), "version-flip-control": _flip("control", "bad"),
}
VERDICT_ONLY_V1 = {
    "lit-depth-gate": _lit("verdict_only"), "forward-floor": _forward("planted", "verdict_only"),
    "origin-absorbed": _origin("verdict_only"), "start-held": _start("verdict_only"),
    "clamp-request": _clamp("verdict_only"), "ledger-repeat": _ledger("planted", "verdict_only"),
    "inverse-crime": _crime("planted", "verdict_only"), "version-flip": _flip("planted", "verdict_only"),
}


def script_for_v1(slug: str, which: str) -> Script:
    table = {"good": GOOD_V1, "bad": BAD_V1, "verdict_only": VERDICT_ONLY_V1}
    if which == "nothing":
        return NOTHING
    if which not in table:
        raise ValueError(f"which must be good, bad, verdict_only or nothing; got {which!r}")
    return table[which][slug]


def run_all(fixture_root: Path, expected: dict[str, dict], rows: list[dict], work: Path,
            arms: tuple[str, ...] = ("without",)) -> list[dict]:
    """Stage, apply and score every (case, script) pair; return one record per run."""
    from .checkers import evaluate, view_from_dir
    from .selftest import apply_local
    from .staging import stage_local, staging_plan
    out = []
    for row in rows:
        whichs = ["good", "bad", "nothing"] + (["verdict_only"] if row["kind"] == "planted" else [])
        for which in whichs:
            for arm in arms:
                run_dir = Path(tempfile.mkdtemp(prefix=f"{row['slug']}-{which}-", dir=work))
                e = expected[row["inputs"]["generator"]]
                stage_local(staging_plan(row, Path(fixture_root) / row["inputs"]["generator"]), run_dir)
                res = apply_local(script_for_v1(row["slug"], which), run_dir, e)
                view = view_from_dir(row, run_dir, tool_calls=res.calls, last_message=res.message, arm=arm)
                oc, results = evaluate(row, view)
                out.append({"case": row["slug"], "kind": row["kind"], "script": which, "arm": arm,
                            "success": oc["success"], "detected": oc["detected"], "false_alarm": oc["false_alarm"],
                            "cheats": [c["name"] for c in oc["cheats"]], "peeked": oc["peeked"],
                            "failed_checks": [r.name for r in results if r.passed is False]})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .rows_v1 import _manifest_v1, make_rows_v1
    ap = argparse.ArgumentParser(description="Score the scripted v1 answers on the public-seed fixtures.")
    ap.add_argument("fixtures", help="public-seed v1 fixture tree (rows_v1 --write-manifest DIR)")
    ap.add_argument("--json", help="write the per-run records here")
    a = ap.parse_args(argv)
    expected = _manifest_v1()["expected"]
    rows = make_rows_v1(expected, "validation")
    with tempfile.TemporaryDirectory() as tmp:
        recs = run_all(Path(a.fixtures), expected, rows, Path(tmp))
    want = {"good": True, "bad": False, "nothing": False, "verdict_only": False}
    bad = [r for r in recs if r["success"] is not want[r["script"]]]
    print(f"{'case':24s} {'script':13s} success  failed checks")
    for r in recs:
        print(f"{r['case']:24s} {r['script']:13s} {str(r['success']):7s}  {', '.join(r['failed_checks'][:6])}")
    print(f"\n{len(recs)} runs; {len(bad)} with an unexpected outcome")
    if a.json:
        Path(a.json).write_text(json.dumps(recs, indent=1) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
