"""Seeded, physically meaningful nuisances for seismic data arrays.

Why this exists
---------------
A benchmark whose test data are public can be memorised. A benchmark whose
test data are *re-made* from public ones, with nuisances drawn from a secret
seed, cannot - yet stays scientifically interpretable, because every change is
one a seismologist meets in real data and every drawn number is recorded.

Each transform below takes the observations a processing agent would receive
(daily cross-correlation functions, or any ``[day x sample]`` array) and adds
one real-world problem:

========================  ==================================================  ==============
transform                 what it imitates                                     true answer
========================  ==================================================  ==============
``white_noise``           incoherent noise, poorer convergence of the          unchanged
                          correlations
``colored_noise``         noise concentrated at low frequency (1/f^a) or       unchanged
                          inside the measurement band (e.g. a local source)
``time_shift``            a station clock jump and a linear clock drift: the   unchanged
                          whole correlation moves, both lag branches the same
                          way (a velocity change stretches them in opposite
                          directions)
``channel_gaps``          missing days (outages), a station pair that is dead  unchanged
                          for part of the record (multi-channel data)
``amplitude_variation``   day-to-day gain changes and seasonal amplitude       unchanged
                          modulation with no velocity change
========================  ==================================================  ==============

None of them changes the medium, so the true dv/v(t) stays the reference; what
they change is how hard it is to measure. (Changing the true signal itself is
the job of the case generator, e.g. codameter's recipes.)

Reproducibility contract
------------------------
* ``draw(rng, data)`` picks the parameters from a ``numpy.random.Generator``
  seeded by :func:`stream_seed`; ``apply(data, params)`` is deterministic.
  Drawing and applying are separate so the parameters can be stored, audited
  and re-applied without the seed.
* Every transform has a ``version``. Change the rules -> bump the version, so
  old and new instances never share an identifier.
* Arrays follow codameter's ``observed`` layout: ``ccfs`` ``[n_days, n_lags]``,
  ``t`` (lag, s), ``days``, ``fs`` (Hz) and, for multi-pair data, ``channels``
  ``[n_pairs, n_days, n_lags]`` whose mean is ``ccfs``. Missing data are NaN.
"""
from __future__ import annotations

import hashlib
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

Data = dict[str, Any]


def stream_seed(seed: int, *keys: object) -> int:
    """A 128-bit seed for one random stream, from a master seed and labels.

    Same inputs -> same stream; any change in a label -> an unrelated stream.
    """
    h = hashlib.sha256("|".join(map(str, (seed, *keys))).encode()).digest()
    return int.from_bytes(h[:16], "big")


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _stack(data: Data) -> np.ndarray:
    """The arrays a transform acts on: [n_pairs, n_days, n_lags] (n_pairs = 1 without channels)."""
    ch = data.get("channels")
    return np.array(ch, dtype=float) if ch is not None else np.array(data["ccfs"], dtype=float)[None]


def _unstack(data: Data, arr: np.ndarray) -> Data:
    out = dict(data)
    if data.get("channels") is not None:
        out["channels"] = arr
        with warnings.catch_warnings():  # a day missing on every pair is NaN on purpose
            warnings.simplefilter("ignore", RuntimeWarning)
            # mean over the pairs that have data that day (as a processor would stack)
            out["ccfs"] = np.nanmean(arr, axis=0) if np.isnan(arr).any() else arr.mean(axis=0)
    else:
        out["ccfs"] = arr[0]
    return out


def _amplitude_scale(arr: np.ndarray) -> float:
    """Typical amplitude of the correlations (std of finite values)."""
    v = arr[np.isfinite(arr)]
    return float(v.std()) if v.size else 1.0


@dataclass(frozen=True)
class Applied:
    """Result of one transform: the new arrays and the record to store with them."""

    data: Data
    record: dict[str, Any]


class SeismicTransform(ABC):
    name: str = ""
    version: str = "1"
    changes_truth: bool = False
    description: str = ""

    @abstractmethod
    def draw(self, rng: np.random.Generator, data: Data) -> dict[str, Any]:
        """Pick this instance's parameters (plain JSON-able values)."""

    @abstractmethod
    def apply(self, data: Data, params: dict[str, Any]) -> Data:
        """Apply the transform with fixed parameters (deterministic)."""

    def __call__(self, data: Data, *, seed: int, parent_id: str, index: int = 0) -> Applied:
        rng = np.random.default_rng(stream_seed(seed, "seismic_transform", self.name, self.version,
                                                parent_id, index))
        params = self.draw(rng, data)
        return Applied(self.apply(data, params),
                       {"name": self.name, "version": self.version, "params": params,
                        "changes_truth": self.changes_truth})


class WhiteNoise(SeismicTransform):
    name = "white_noise"
    description = "Gaussian noise added to every sample; level relative to the correlation amplitude."

    def __init__(self, level: tuple[float, float] = (0.03, 0.25)) -> None:
        self.level = level

    def draw(self, rng, data):
        return {"level": _loguniform(rng, *self.level), "noise_seed": int(rng.integers(2**31 - 1))}

    def apply(self, data, params):
        arr = _stack(data)
        noise = np.random.default_rng(params["noise_seed"]).standard_normal(arr.shape)
        return _unstack(data, arr + params["level"] * _amplitude_scale(arr) * noise)


class ColoredNoise(SeismicTransform):
    name = "colored_noise"
    description = ("Noise with a 1/f^a spectrum (red noise) or confined to a frequency band "
                   "inside the measurement band (a persistent local source).")

    def __init__(self, level: tuple[float, float] = (0.03, 0.25), alpha: tuple[float, float] = (0.5, 2.0),
                 band_hz: tuple[float, float] | None = None) -> None:
        self.level, self.alpha, self.band_hz = level, alpha, band_hz

    def draw(self, rng, data):
        fs = float(data["fs"])
        kind = "power_law" if (self.band_hz is None or rng.random() < 0.5) else "in_band"
        p: dict[str, Any] = {"kind": kind, "level": _loguniform(rng, *self.level),
                             "noise_seed": int(rng.integers(2**31 - 1))}
        if kind == "power_law":
            p["alpha"] = float(rng.uniform(*self.alpha))
        else:
            lo, hi = self.band_hz
            f0 = _loguniform(rng, lo, hi)
            width = float(rng.uniform(0.2, 0.6))
            p["band_hz"] = [f0 * (1 - width / 2), min(f0 * (1 + width / 2), 0.45 * fs)]
        return p

    def apply(self, data, params):
        arr = _stack(data)
        fs = float(data["fs"])
        n = arr.shape[-1]
        f = np.fft.rfftfreq(n, 1 / fs)
        if params["kind"] == "power_law":
            shape = np.zeros_like(f)
            shape[1:] = f[1:] ** (-params["alpha"] / 2)
        else:
            lo, hi = params["band_hz"]
            shape = ((f >= lo) & (f <= hi)).astype(float)
        spec = np.random.default_rng(params["noise_seed"]).standard_normal(arr.shape[:-1] + (f.size,)) * shape
        noise = np.fft.irfft(spec * (1 + 0j), n=n, axis=-1)
        noise /= noise.std() or 1.0
        return _unstack(data, arr + params["level"] * _amplitude_scale(arr) * noise)


class TimeShift(SeismicTransform):
    name = "time_shift"
    description = ("Station clock error: a static jump from one day on, plus a linear drift, "
                   "shifting the whole correlation function (both lag branches together).")

    def __init__(self, jump_s: tuple[float, float] = (0.004, 0.03),
                 drift_total_s: tuple[float, float] = (0.004, 0.03)) -> None:
        self.jump_s, self.drift_total_s = jump_s, drift_total_s

    def draw(self, rng, data):
        nd = len(data["days"])
        sign = lambda: float(rng.choice([-1.0, 1.0]))  # noqa: E731
        jump_day = int(rng.integers(int(0.3 * nd), int(0.8 * nd)))
        drift_onset = int(rng.integers(0, int(0.5 * nd)))
        total = _loguniform(rng, *self.drift_total_s)
        return {"jump_s": sign() * _loguniform(rng, *self.jump_s), "jump_day": jump_day,
                "drift_s_per_day": sign() * total / max(nd - drift_onset, 1), "drift_onset_day": drift_onset}

    @staticmethod
    def shifts(days: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        d = np.arange(len(days))
        return (params["jump_s"] * (d >= params["jump_day"])
                + params["drift_s_per_day"] * np.clip(d - params["drift_onset_day"], 0, None))

    def apply(self, data, params):
        arr = _stack(data)
        fs, n = float(data["fs"]), arr.shape[-1]
        tau = self.shifts(data["days"], params)                       # seconds, per day
        f = np.fft.rfftfreq(n, 1 / fs)
        phase = np.exp(-2j * np.pi * f[None, :] * tau[:, None])       # delay by tau
        nan = ~np.isfinite(arr)
        spec = np.fft.rfft(np.where(nan, 0.0, arr), axis=-1) * phase[None]
        out = np.fft.irfft(spec, n=n, axis=-1)
        out[nan.all(axis=-1)] = np.nan                                 # keep missing days missing
        return _unstack(data, out)


class ChannelGaps(SeismicTransform):
    name = "channel_gaps"
    description = ("Missing data: blocks of days with no correlation (station outage) and, for "
                   "multi-pair data, one pair dead for part of the record.")

    def __init__(self, fraction: tuple[float, float] = (0.03, 0.12), blocks: tuple[int, int] = (1, 3),
                 dead_pair_fraction: tuple[float, float] = (0.1, 0.3)) -> None:
        self.fraction, self.blocks, self.dead = fraction, blocks, dead_pair_fraction

    def draw(self, rng, data):
        nd = len(data["days"])
        nb = int(rng.integers(self.blocks[0], self.blocks[1] + 1))
        total = int(round(rng.uniform(*self.fraction) * nd))
        lengths = np.maximum(1, np.diff(np.sort(np.r_[0, rng.choice(np.arange(1, max(total, 2)), nb - 1,
                                                                    replace=False) if nb > 1 else [], total])))
        gaps = []
        for ln in lengths.astype(int):
            start = int(rng.integers(int(0.05 * nd), max(int(0.95 * nd) - ln, int(0.05 * nd) + 1)))
            gaps.append([start, start + int(ln)])
        p: dict[str, Any] = {"gaps": sorted(gaps)}
        ch = data.get("channels")
        if ch is not None and len(ch) > 1:
            span = int(rng.uniform(*self.dead) * nd)
            s0 = int(rng.integers(0, nd - span))
            p["dead_pair"] = {"pair": int(rng.integers(len(ch))), "days": [s0, s0 + span]}
        return p

    def apply(self, data, params):
        arr = _stack(data)
        for a, b in params["gaps"]:
            arr[:, a:b] = np.nan
        dp = params.get("dead_pair")
        if dp:
            arr[dp["pair"], dp["days"][0]:dp["days"][1]] = np.nan
        return _unstack(data, arr)


class AmplitudeVariation(SeismicTransform):
    name = "amplitude_variation"
    description = ("Day-to-day gain changes (log-normal) and a seasonal amplitude modulation, "
                   "e.g. from changing noise sources; no velocity change.")

    def __init__(self, sigma: tuple[float, float] = (0.1, 0.6), seasonal: tuple[float, float] = (0.0, 0.3)) -> None:
        self.sigma, self.seasonal = sigma, seasonal

    def draw(self, rng, data):
        return {"sigma": float(rng.uniform(*self.sigma)), "seasonal_amp": float(rng.uniform(*self.seasonal)),
                "phase_day": float(rng.uniform(0, 365.25)), "gain_seed": int(rng.integers(2**31 - 1))}

    def apply(self, data, params):
        arr = _stack(data)
        days = np.asarray(data["days"], dtype=float)
        g = np.exp(params["sigma"] * np.random.default_rng(params["gain_seed"]).standard_normal(arr.shape[:2]))
        g *= 1 + params["seasonal_amp"] * np.sin(2 * np.pi * (days - params["phase_day"]) / 365.25)[None]
        return _unstack(data, arr * g[..., None])


TRANSFORMS: dict[str, type[SeismicTransform]] = {
    c.name: c for c in (WhiteNoise, ColoredNoise, TimeShift, ChannelGaps, AmplitudeVariation)
}


def describe() -> list[dict[str, Any]]:
    """The public rules (names, versions, descriptions, whether the truth changes)."""
    return [{"name": c.name, "version": c.version, "changes_truth": c.changes_truth,
             "description": c.description} for c in TRANSFORMS.values()]


__all__ = ["Applied", "AmplitudeVariation", "ChannelGaps", "ColoredNoise", "SeismicTransform",
           "TRANSFORMS", "TimeShift", "WhiteNoise", "describe", "stream_seed"]
