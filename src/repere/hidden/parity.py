"""Difficulty parity: the rules may move the answer, not the difficulty.

A reference baseline (``HiddenSplitGenerator.baseline``) is scored on the
public items that received variants and on the variants themselves. If the two
means differ by more than the suite's ``parity_tolerance``, the modification
rules changed the task, and a model's public-to-hidden gap would no longer
measure memorization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from . import HiddenSplitGenerator, Variant


@dataclass(frozen=True)
class ParityResult:
    suite: str
    n_public: int
    n_variants: int
    mean_public: float
    mean_variant: float
    tolerance: float

    @property
    def gap(self) -> float:
        return abs(self.mean_public - self.mean_variant)

    @property
    def ok(self) -> bool:
        return self.gap <= self.tolerance

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "gap": self.gap, "ok": self.ok}

    def __str__(self) -> str:
        verdict = "ok" if self.ok else "FAILS"
        return (
            f"{self.suite}: baseline mean public {self.mean_public:.3f} (n={self.n_public}) "
            f"vs variants {self.mean_variant:.3f} (n={self.n_variants}); "
            f"gap {self.gap:.3f}, tolerance {self.tolerance:.3f} -> {verdict}"
        )


def difficulty_parity(
    gen: HiddenSplitGenerator,
    variants: list[Variant],
    public_items: list[dict[str, Any]] | None = None,
) -> ParityResult:
    """Score ``gen.baseline`` on the parents of ``variants`` and on the variants."""
    if not variants:
        raise ValueError("no variants to compare")
    items = gen.public_items() if public_items is None else public_items
    parents = {v.parent_id for v in variants}
    pub = [it for it in items if gen.item_id(it) in parents]
    gen.prepare(items)
    pub_scores = [float(gen.baseline(it)) for it in pub]
    var_scores = [float(gen.baseline(v.record)) for v in variants]
    return ParityResult(
        suite=gen.suite,
        n_public=len(pub_scores),
        n_variants=len(var_scores),
        mean_public=sum(pub_scores) / len(pub_scores),
        mean_variant=sum(var_scores) / len(var_scores),
        tolerance=float(gen.parity_tolerance),
    )
