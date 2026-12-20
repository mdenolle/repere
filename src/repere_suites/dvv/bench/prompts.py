"""The words the model reads. Written as a seismologist would brief a colleague.

The question text is stored in the dataset (so it is versioned and hashed);
the run-time instructions (what tools exist, how to hand in the answer) are
added by the task, because they depend on the experimental condition.
"""
from __future__ import annotations

from typing import Any

ESTIMATORS = ["stretching (TS)", "MWCS", "WCS", "DTW", "WCC", "WTS", "WTDTW"]


def data_paragraph(geo: dict[str, Any]) -> str:
    pairs = (f"{geo['n_pairs']} station pairs (array `channels`, shape pairs x days x lags; "
             "`ccfs` is their average)" if geo["n_pairs"] > 1 else "one station pair")
    return (
        f"The data are daily ambient-noise cross-correlation functions from {pairs}: "
        f"{geo['n_days']} consecutive days, sampled at {geo['fs_hz']:g} Hz "
        f"(Nyquist {geo['nyquist_hz']:g} Hz), with lag times from {geo['lag_min_s']:g} s to "
        f"{geo['lag_max_s']:g} s (causal and acausal branches). Real-world problems may be present "
        "(noise, missing days, timing errors, amplitude changes); nobody has told you which.")


def param_question(scenario: str, geo: dict[str, Any]) -> str:
    return (
        "You are setting up a coda-wave interferometry pipeline to monitor relative seismic "
        "velocity change, dv/v, from ambient noise.\n\n"
        f"Setting: {scenario}\n\n{data_paragraph(geo)}\n\n"
        "Choose the processing parameters. Answer with ONE JSON object with these keys:\n"
        f'  "estimator": one of {ESTIMATORS}\n'
        '  "band": [f_min_Hz, f_max_Hz]      frequency band for the measurement\n'
        '  "window": [t_start_s, t_end_s]    coda lag-time window (absolute lag, both branches)\n'
        '  "stack": integer number of days   moving stack length\n'
        '  "reference": "fixed", "moving" or "inversion"\n'
        '  "gate": true or false             drop days whose correlation with the reference is poor\n'
        "Your configuration will be run on these data and judged by how well the recovered dv/v "
        "matches the true one.")


def series_question(scenario: str, geo: dict[str, Any], data_file: str) -> str:
    return (
        "You are measuring the relative seismic velocity change, dv/v, as a daily time series "
        "from ambient-noise cross-correlations.\n\n"
        f"Setting: {scenario}\n\n{data_paragraph(geo)}\n\n"
        f"The data are in the file `{data_file}` (numpy .npz archive with arrays `ccfs` "
        "[days x lags], `t` [s], `days`, `fs` [Hz]"
        + (", `channels` [pairs x days x lags]" if geo["n_pairs"] > 1 else "")
        + "). Missing data are NaN.\n\n"
        f"Recover dv/v for each of the {geo['n_days']} days, as a fraction (0.001 = 0.1 %). "
        "Your series is compared with the true one after removing each series' mean over the "
        "first 20 % of days, so a constant offset does not matter. Put NaN on days you cannot "
        "measure; at least 90 % of the days that have data must carry a value.")


TOOLBOX_CARD = """\
codameter quick reference (installed; import submodules explicitly):
  from codameter.deviations import run_pipeline
  dvv, valid = run_pipeline(ccfs, t, fs, cfg, eps_max=0.05)
      # ccfs [days x lags], t [s], fs [Hz]; cfg = {"estimator": "stretching (TS)" | "MWCS" | "WCS" |
      #   "DTW" | "WCC" | "WTS" | "WTDTW", "band": [fmin, fmax], "window": [t0, t1],
      #   "stack": days, "reference": "fixed" | "moving" | "inversion", "gate": bool}
      # returns the daily dv/v and a boolean mask of days it could measure.
      # It does not handle NaN (missing) days: deal with them yourself.
  from codameter.synthetic_demo import bandpass, measure_stretching, measure_mwcs, measure_dtw
  bandpass(x, fs, fmin, fmax)                                     # zero-phase band-pass along the last axis
  dvv, cc = measure_stretching(cur_mat, ref, t, band=(f0, f1), fs=fs, window=(t0, t1), branch="both")
      # branch: "both", "causal" or "acausal"; ref is one reference correlation function
"""


def tools_instructions(task_type: str, data_file: str, n_days: int, max_calls: int) -> str:
    """Added for the agent condition: what the workspace offers and how to hand in."""
    hand_in = (
        f"Save your answer with numpy as `/work/dvv.npy`: a 1-D float array of length {n_days}. "
        "Save a first estimate EARLY and overwrite it as you improve it: if you run out of tool "
        "calls, the last saved file is your answer. Finish by calling `submit` with one sentence "
        "describing your method."
        if task_type == "dvv_series" else
        "Save your configuration as a JSON object in `/work/config.json`. Save a first version "
        "EARLY and overwrite it as you improve it: if you run out of tool calls, the last saved "
        "file is your answer. Finish by calling `submit` with the same JSON configuration.")
    return (
        "You work in a Linux workspace at /work with Python 3.12 and numpy, scipy, pandas, "
        "matplotlib (files only, no display), xarray, ObsPy and codameter (a dv/v toolbox). "
        f"There is no internet access. The data file is `/work/{data_file}`. Use the `python` tool "
        "(each call is a fresh process: save intermediate results to files in /work) or the "
        f"`bash` tool. You have at most {max_calls} tool calls in total; plan them. Each tool result "
        "is cut after 4 KB, so print short summaries (shapes, statistics, a few values), not whole "
        f"arrays. {hand_in}\n\n"
        + TOOLBOX_CARD)


def no_tools_instructions(task_type: str) -> str:
    return ("You cannot run code. A summary of the data file follows the question. "
            "Answer with the JSON object only.")
