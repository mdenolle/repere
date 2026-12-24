"""Seeded, physically meaningful transformations of RCA cases.

A transformation acts on the *physical parameters* of a case (a drift rate, a
gap position, a query date), never on rendered files or on answers. The case
builder (``fixture.build_case``) turns parameters into assets and recomputes
the reference answer from them, so the gold of a variant is always produced
by the same code as the gold of its parent and is never edited by hand. This
is the contract of ``repere.hidden.HiddenSplitGenerator`` (``make_variant`` /
``recompute_gold``), at the level of a single case.

Every transformation

* is a pure function of ``(parent params, seed)``: its random stream is
  ``derive_seed(seed, "rca.bench", name, version, parent_id, index)``
  (``repere.hidden.derive_seed``, SHA-256 based, identical across machines);
* keeps ``parent_id`` and ``observation_id`` of its parent, so several variants
  of one observation are never counted as independent observations (the
  aggregation in ``runner`` bootstraps over ``observation_id``);
* records its name, version and drawn parameters. Drawn parameters determine
  the answer, so they are written on the scorer side only
  (``scorer/answers.jsonl``); the question side carries name and version.

Three evaluation partitions (``docs/rca_experiment_protocol.md`` §5):

``dev``     public development examples; seed ``DEV_SEED`` below is public on
            purpose and the outputs may be shared.
``frozen``  private evaluation instances; master seed (an integer >= 2**63)
            from ``$REPERE_RCA_SECRET_SEED`` or ``$REPERE_SECRET_SEED`` (never a
            file in the repository), built once and pinned by content hash.
``fresh``   new instances drawn per evaluation campaign from an OS-random seed,
            which is written only beside the private output directory
            (``<out>.FRESH_SEED``, mode 600), never inside it.
"""

from __future__ import annotations

import copy
import hashlib
import math
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from repere.hidden import Rule, derive_seed, resolve_secret_seed

#: Public seed for the development partition. Not a secret by design.
DEV_SEED = 20261219
SECRET_SEED_ENVS = ("REPERE_RCA_SECRET_SEED",)
PARTITIONS = ("dev", "frozen", "fresh")


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="milliseconds") + "Z"


def _parse(t: str) -> datetime:
    return datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc)


@dataclass(frozen=True)
class Applied:
    """The result of one transformation: new parameters plus what to record."""

    params: dict[str, Any]
    record: dict[str, Any]  # {"name", "version", "params": {...drawn values}} — scorer side


class CaseTransform(ABC):
    """One transformation family. Subclasses set ``name``, ``family``, ``version``, ``rules``."""

    name: str = ""
    family: str = ""  # the case family it applies to (fixture.FAMILIES)
    version: str = "1"
    rules: tuple[Rule, ...] = ()

    def rng(self, seed: int, parent_id: str, index: int):
        import numpy as np

        return np.random.default_rng(
            derive_seed(seed, "rca.bench", self.name, self.version, parent_id, index)
        )

    def apply(self, params: dict[str, Any], *, seed: int, parent_id: str, index: int = 0) -> Applied:
        if params.get("family") != self.family:
            raise ValueError(f"{self.name} applies to family {self.family!r}, not {params.get('family')!r}")
        new = copy.deepcopy(params)
        drawn = self._draw(new, self.rng(seed, parent_id, index))
        self.validate(new)
        return Applied(new, {"name": self.name, "version": self.version, "params": drawn})

    @abstractmethod
    def _draw(self, params: dict[str, Any], rng: Any) -> dict[str, Any]:
        """Modify ``params`` in place from ``rng``; return the drawn values."""

    def validate(self, params: dict[str, Any]) -> None:  # noqa: B027 - optional hook
        """Raise ``ValueError`` if the parameters are not physically valid."""

    def describe(self) -> list[dict[str, str]]:
        return [r.as_dict() for r in self.rules]


class LinearClockDrift(CaseTransform):
    """Inject a known linear clock error Δt(t) = offset + drift · (t − t0).

    Sign convention from chronfix (``clock_model.py``): Δt > 0 means the
    station clock is late, so a sample stamped ``t_apparent`` was recorded at
    ``t_apparent − Δt``.
    """

    name = "linear_clock_drift"
    family = "clock_drift"
    rules = (
        Rule(
            "drift_rate",
            "linear clock drift rate in s/day",
            "uniform ±[0.01, 0.20] s/day, sign random",
            "clock_drift cases",
            "typical free-running ocean-bottom clock drifts are 0.01-0.2 s/day",
        ),
        Rule("offset", "clock offset at t0", "uniform [-1.0, 1.0] s", "clock_drift cases"),
        Rule(
            "query_day",
            "day after t0 at which the offset is asked",
            "uniform integer [n_days + 5, n_days + 40]",
            "clock_drift cases",
            "asks for an extrapolation, so the answer is not a value in the table",
        ),
    )

    def _draw(self, p, rng):
        drift = float(rng.uniform(0.01, 0.20)) * (1 if rng.random() < 0.5 else -1)
        offset = float(rng.uniform(-1.0, 1.0))
        qday = int(rng.integers(p["n_days"] + 5, p["n_days"] + 41))
        p["drift_s_per_day"] = round(drift, 4)
        p["offset_s"] = round(offset, 3)
        p["query_time"] = _iso(_parse(p["t0"]) + timedelta(days=qday))
        p["noise_seed"] = int(rng.integers(0, 2**31 - 1))
        return {k: p[k] for k in ("drift_s_per_day", "offset_s", "query_time")}

    def validate(self, p):
        if not 0.005 <= abs(p["drift_s_per_day"]) <= 0.5:
            raise ValueError("drift outside the physical range")


class MissingSamples(CaseTransform):
    """Remove a contiguous run of samples from a continuous record (a telemetry gap)."""

    name = "missing_samples"
    family = "missing_samples"
    rules = (
        Rule(
            "gap_position",
            "index of the first missing sample",
            "uniform over [10 %, 80 %] of the record",
            "missing_samples cases",
        ),
        Rule(
            "gap_length",
            "number of missing samples",
            "log-uniform [5, 20 % of the record]",
            "missing_samples cases",
            "from single-packet drops to minutes-long outages",
        ),
    )

    def _draw(self, p, rng):
        n = int(p["fs"] * p["duration_s"])
        start = int(rng.integers(int(0.1 * n), int(0.8 * n)))
        length = int(round(math.exp(rng.uniform(math.log(5), math.log(0.2 * n)))))
        p["gap_start_index"] = start
        p["gap_samples"] = min(length, n - start - 10)
        p["noise_seed"] = int(rng.integers(0, 2**31 - 1))
        return {"gap_start_index": start, "gap_samples": p["gap_samples"]}

    def validate(self, p):
        n = int(p["fs"] * p["duration_s"])
        if p["gap_samples"] < 1 or p["gap_start_index"] + p["gap_samples"] >= n:
            raise ValueError("gap does not fit inside the record")


class DeploymentEpoch(CaseTransform):
    """Ask about a different instrument deployment epoch of the same station."""

    name = "deployment_epoch"
    family = "deployment"
    rules = (
        Rule(
            "epoch",
            "which deployment epoch the question targets",
            "uniform over the station's epochs, excluding the parent's",
            "deployment cases",
        ),
        Rule(
            "query_date",
            "date inside the chosen epoch",
            "uniform, at least 2 days from either epoch boundary",
            "deployment cases",
        ),
    )

    def _draw(self, p, rng):
        epochs = p["epochs"]
        parent = p.get("query_epoch")
        choices = [e for e in epochs if e["id"] != parent] or epochs
        ep = choices[int(rng.integers(0, len(choices)))]
        t0, t1 = _parse(ep["start"]), _parse(ep["end"])
        span = (t1 - t0).days - 4
        day = int(rng.integers(0, max(span, 1)))
        p["query_epoch"] = ep["id"]
        p["query_date"] = (t0 + timedelta(days=2 + day)).date().isoformat()
        return {"query_epoch": ep["id"], "query_date": p["query_date"]}

    def validate(self, p):
        ep = next(e for e in p["epochs"] if e["id"] == p["query_epoch"])
        d = _parse(p["query_date"] + "T12:00:00Z")
        if not (_parse(ep["start"]) < d < _parse(ep["end"])):
            raise ValueError("query date outside the chosen epoch")


TRANSFORMS: dict[str, CaseTransform] = {
    t.name: t for t in (LinearClockDrift(), MissingSamples(), DeploymentEpoch())
}


def for_family(family: str) -> list[CaseTransform]:
    return [t for t in TRANSFORMS.values() if t.family == family]


#: Smallest master seed accepted for a private partition (64 bits of entropy at
#: least): a short seed such as a date could be found offline by enumerating it
#: against the public generator and the ids or commitment it leaves behind.
MIN_SECRET_SEED = 2**63


class WeakSecretSeed(ValueError):
    """A private-partition master seed below :data:`MIN_SECRET_SEED` was given."""


def seed_commitment(seed: int, salt: str) -> str:
    """SHA-256 commitment to a private seed, salted so equal seeds give unrelated digests."""
    return hashlib.sha256(f"rca.bench|{salt}|{int(seed)}".encode()).hexdigest()


def check_seed_commitment(seed: int, record: dict[str, Any]) -> bool:
    """True when ``seed`` matches a ``partition_seed`` record (``seed_sha256``, ``seed_salt``)."""
    return seed_commitment(seed, record["seed_salt"]) == record["seed_sha256"]


def _strong(seed: int, partition: str) -> int:
    if seed < MIN_SECRET_SEED:
        raise WeakSecretSeed(
            f"the {partition} master seed must be an integer >= 2**63 (64 bits of entropy); "
            "generate one with  python -c 'import secrets; print(secrets.randbits(127) | 1 << 126)'"
        )
    return seed


def partition_seed(partition: str, *, secret: int | str | None = None) -> tuple[int, dict[str, Any]]:
    """The master seed for a partition, and what may be recorded about it.

    The returned record never contains a private seed: ``frozen`` and ``fresh``
    record a salted SHA-256 commitment only (``seed_sha256`` with its random
    ``seed_salt``; see :func:`check_seed_commitment`), so a later rebuild can be
    checked by whoever holds the seed. A private seed below
    :data:`MIN_SECRET_SEED` is refused with :class:`WeakSecretSeed`.
    """
    if partition == "dev":
        return DEV_SEED, {"partition": "dev", "seed": DEV_SEED, "public": True}
    if partition == "frozen":
        seed = _strong(resolve_secret_seed(secret, SECRET_SEED_ENVS), partition)
    elif partition == "fresh":
        # Top bit set: always >= 2**126, so an OS-random seed is never refused.
        seed = _strong(int(secret), partition) if secret is not None else secrets.randbits(127) | 1 << 126
    else:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    salt = secrets.token_hex(16)
    return seed, {"partition": partition, "seed_sha256": seed_commitment(seed, salt), "seed_salt": salt,
                  "public": False}


__all__ = [
    "Applied",
    "CaseTransform",
    "DEV_SEED",
    "DeploymentEpoch",
    "LinearClockDrift",
    "MIN_SECRET_SEED",
    "MissingSamples",
    "PARTITIONS",
    "TRANSFORMS",
    "WeakSecretSeed",
    "check_seed_commitment",
    "for_family",
    "partition_seed",
    "seed_commitment",
]
