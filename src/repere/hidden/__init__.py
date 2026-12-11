"""Hidden test splits built from public items under a secret master seed.

The pattern (``docs/dataset_submission.md`` section 5d): a suite's hidden test
split holds seeded variants of its public validation items. The modification
rules are public and written in the dataset card; the master seed is not. For
each suite a generator implements five things:

``rules``
    Declarative list of what changes and over what range (:class:`Rule`). This
    is the text that goes in the dataset card.
``make_variant(item, rng)``
    Draw one variant of one public item from a per-item random stream.
``recompute_gold(variant)``
    The gold of the variant, from the suite's reference implementation. Never
    edited by hand.
``validate(variant)``
    Physical and format sanity; raise ``ValueError`` to reject a draw (the
    driver redraws from a fresh stream, up to ``max_attempts`` times).
``baseline(record)``
    Score of a fixed reference method on one row, used only for the
    difficulty-parity check (:func:`repere.hidden.parity.difficulty_parity`).

Random streams: every variant gets its own generator seeded by
``derive_seed(master, suite_key, parent_id, k, attempt)``, a SHA-256 of the
tuple. Adding a suite, a public item or a variant therefore changes no other
variant, and no stream reveals the master seed.

This module imports nothing beyond the standard library. numpy is imported
only when a stream is created, so ``import repere.hidden`` works in the
default pixi environment.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "GENERATORS",
    "SECRET_SEED_ENV",
    "HiddenSplitGenerator",
    "MissingSecretSeed",
    "Rule",
    "TrackedOutputError",
    "Variant",
    "default_private_dir",
    "derive_seed",
    "ensure_untracked_output",
    "get_generator",
    "resolve_secret_seed",
]

REPO = Path(__file__).resolve().parents[3]

# Generic env var for the master seed. A generator may name suite-specific
# variables (``seed_env_vars``) that take precedence, e.g. the
# ``REPERE_STALTA_TEST_SEED`` that ``scripts/build_synthetic_stalta.py`` has
# always read.
SECRET_SEED_ENV = "REPERE_SECRET_SEED"

# suite name -> "module:Class". Imported lazily so a generator whose backend is
# missing (codameter) does not break the others.
GENERATORS: dict[str, str] = {
    "synthetic_stalta": "repere_suites.synthetic_stalta.hidden:SyntheticStaltaGenerator",
    "codameter": "repere_suites.dvv.hidden:DVVGenerator",
}
ALIASES = {"dvv": "codameter"}


class MissingSecretSeed(RuntimeError):
    """No master seed was given. Building a hidden split without one is refused."""


class TrackedOutputError(RuntimeError):
    """The output path is inside the repository and not gitignored."""


@dataclass(frozen=True)
class Rule:
    """One modification rule: which field changes, over what range, and why.

    ``applies_to`` names the public items (or item kinds) the rule acts on.
    """

    name: str
    changes: str
    range: str
    applies_to: str = "all items"
    why: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "changes": self.changes,
            "range": self.range,
            "applies_to": self.applies_to,
            "why": self.why,
        }


@dataclass
class Variant:
    """One hidden item. ``record`` is what gets written; ``params`` stays in memory.

    ``params`` holds the values drawn under the rules. The gold is recomputed
    from them by the reference implementation, so they are kept for
    ``recompute_gold`` and for tests, and never serialised.
    """

    parent_id: str
    index: int
    record: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)
    #: gold kept beside the record, for suites that write it to a separate file
    gold: Any = None


def derive_seed(master: int, *keys: object) -> int:
    """A 128-bit integer seed for one stream, from the master seed and a key path.

    SHA-256 over the master seed and the keys, separated by a unit separator.
    The same inputs give the same stream on any machine and Python version.
    """
    blob = "\x1f".join([str(int(master)), *(str(k) for k in keys)]).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:16], "big")


def resolve_secret_seed(cli_value: int | str | None, env_vars: Sequence[str] = ()) -> int:
    """The master seed from the CLI, else the first set env var; never a default.

    ``env_vars`` are checked in order, then :data:`SECRET_SEED_ENV`. Raises
    :class:`MissingSecretSeed` when none is set, so a hidden split can never be
    built from a seed that lives in this repository.
    """
    if cli_value is not None and str(cli_value).strip() != "":
        return int(str(cli_value).strip())
    names = [*env_vars, SECRET_SEED_ENV]
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return int(value)
    raise MissingSecretSeed(
        "no secret master seed. Pass --secret-seed or set one of "
        f"{', '.join('$' + n for n in names)}.\n"
        "The maintainers keep the seed in their private S3 bucket; fetch it out "
        "of band, for example\n"
        '    export REPERE_SECRET_SEED="$(aws s3 cp s3://<private-bucket>/<path> -)"\n'
        "Without a secret seed the hidden answers would be reproducible from this "
        "repository, which defeats the point."
    )


def default_private_dir() -> Path:
    """``$REPERE_EVAL_DATA_DIR``, default ``<repo>/data/private`` (gitignored)."""
    return Path(os.environ.get("REPERE_EVAL_DATA_DIR", REPO / "data" / "private"))


def ensure_untracked_output(path: Path, repo: Path = REPO) -> None:
    """Refuse to write hidden data to a path git would track.

    A path outside the repository is fine. A path inside it must be ignored by
    git (``git check-ignore``). If git cannot answer, a path inside the
    repository is refused unless it sits under ``data/private``.
    """
    path = Path(path).resolve()
    repo = Path(repo).resolve()
    try:
        path.relative_to(repo)
    except ValueError:
        return
    # Ask about a file inside the directory: a "dir/" pattern only matches a
    # directory git can see, and the output directory may not exist yet.
    probe = path / "hidden_split.probe"
    try:
        # Exit 0: ignored. Exit 1: not ignored, or already tracked. Else: no git.
        code = subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "-q", str(probe)],
            capture_output=True,
            check=False,
        ).returncode
    except OSError:
        code = 128
    if code == 0:
        return
    if code != 1 and path.is_relative_to((repo / "data" / "private").resolve()):
        return
    raise TrackedOutputError(
        f"{path} is inside the repository and not gitignored. Hidden splits go "
        "to $REPERE_EVAL_DATA_DIR (default data/private/, gitignored) or outside "
        "the repository."
    )


class HiddenSplitGenerator(ABC):
    """Base class for a per-suite hidden-split generator. See the module docstring."""

    #: registry key and the first element of every stream's key path
    suite: str = ""
    #: version of the rules; bump it when a rule or range changes
    rules_version: str = "1"
    rules: tuple[Rule, ...] = ()
    #: max |mean_public - mean_variant| of ``baseline`` scores
    parity_tolerance: float = 0.0
    #: suite-specific seed env vars, checked before REPERE_SECRET_SEED
    seed_env_vars: tuple[str, ...] = ()
    #: redraws allowed when ``validate`` rejects a variant
    max_attempts: int = 20

    # ---- the five things a suite implements --------------------------------
    @abstractmethod
    def public_items(self) -> list[dict[str, Any]]:
        """The committed public items the variants are built from."""

    @abstractmethod
    def make_variant(self, item: dict[str, Any], rng: Any) -> Variant:
        """Draw one variant of ``item`` from ``rng`` (a numpy Generator)."""

    @abstractmethod
    def recompute_gold(self, variant: Variant) -> Any:
        """Gold for ``variant`` from the reference implementation."""

    @abstractmethod
    def validate(self, variant: Variant) -> None:
        """Raise ``ValueError`` if the variant is not a valid item."""

    @abstractmethod
    def baseline(self, record: dict[str, Any]) -> float:
        """Reference-baseline score in [0, 1] on one row (parity only)."""

    @abstractmethod
    def set_gold(self, variant: Variant, gold: Any) -> None:
        """Store recomputed gold in ``variant.record`` in the suite's own format."""

    @abstractmethod
    def write(
        self, variants: list[Variant], public_items: list[dict[str, Any]], out_dir: Path
    ) -> list[Path]:
        """Write the hidden split under ``out_dir``; return the files written."""

    # ---- optional hooks ----------------------------------------------------
    def prepare(self, public_items: list[dict[str, Any]]) -> None:
        """Derive anything the variants share (a clean signal, a reference onset)."""
        return None

    def eligible(self, item: dict[str, Any]) -> bool:
        """Whether ``item`` gets variants. Default: every public item."""
        return True

    def item_id(self, item: dict[str, Any]) -> str:
        return str(item["id"])

    # ---- driver ------------------------------------------------------------
    def rng(self, master: int, parent_id: str, k: int, attempt: int = 0):
        import numpy as np

        return np.random.default_rng(
            derive_seed(master, self.suite, self.rules_version, parent_id, k, attempt)
        )

    def id_token(self, master: int, parent_id: str, k: int) -> str:
        """Opaque, stable id fragment for a variant. Carries no rule value."""
        return f"{derive_seed(master, self.suite, 'id', parent_id, k):032x}"[:10]

    def generate(
        self,
        master: int,
        n_variants: int,
        public_items: list[dict[str, Any]] | None = None,
    ) -> list[Variant]:
        """K variants of every eligible public item, gold recomputed and validated."""
        if n_variants < 1:
            raise ValueError("n_variants must be >= 1")
        items = self.public_items() if public_items is None else public_items
        self.prepare(items)
        out: list[Variant] = []
        for item in items:
            if not self.eligible(item):
                continue
            pid = self.item_id(item)
            for k in range(n_variants):
                out.append(self._draw(master, item, pid, k))
        return out

    def _draw(self, master: int, item: dict, pid: str, k: int) -> Variant:
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            v = self.make_variant(item, self.rng(master, pid, k, attempt))
            v.parent_id, v.index = pid, k
            v.gold = self.recompute_gold(v)
            self.set_gold(v, v.gold)
            try:
                self.validate(v)
            except ValueError as exc:
                last = exc
                continue
            return v
        raise RuntimeError(
            f"{self.suite}: no valid variant of {pid!r} (k={k}) in "
            f"{self.max_attempts} draws; last rejection: {last}"
        )

    def describe_rules(self) -> list[dict[str, str]]:
        return [r.as_dict() for r in self.rules]


def get_generator(name: str) -> HiddenSplitGenerator:
    """Instantiate the registered generator for a suite (or its alias)."""
    import importlib

    key = ALIASES.get(name, name)
    if key not in GENERATORS:
        raise KeyError(f"no hidden-split generator for {name!r}; known: {sorted(GENERATORS)}")
    mod_name, cls_name = GENERATORS[key].split(":")
    return getattr(importlib.import_module(mod_name), cls_name)()
