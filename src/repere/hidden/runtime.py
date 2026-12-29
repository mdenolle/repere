"""Prepare one private, replayable comparison before dispatching any agents."""

from dataclasses import dataclass

from . import HiddenSplitGenerator, Variant, resolve_secret_seed
from .parity import ParityResult, difficulty_parity


@dataclass
class Comparison:
    # Private harness state. Never pass the records or parameters to a solver.
    variants: list[Variant]
    parity: ParityResult
    rules_version: str


def prepare_comparison(
    generator: HiddenSplitGenerator, *, draw: str = "1"
) -> Comparison:
    """Load parents once, derive a named draw and fail closed on poor parity."""
    from . import derive_seed

    secret = resolve_secret_seed(None, generator.seed_env_vars)
    if secret <= 0 or secret.bit_length() < 128 or not draw.strip():
        raise ValueError(
            "Use a private seed of at least 128 bits and a nonempty draw name"
        )
    master = derive_seed(secret, generator.suite, generator.rules_version, draw)
    items = generator.public_items()
    ids = [generator.item_id(item) for item in items]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique, nonempty benchmark cases")
    variants = generator.generate(master, 1, items)
    parity = difficulty_parity(generator, variants, items)
    if not parity.ok:
        raise ValueError(f"Difficulty parity failed: {parity}")
    return Comparison(variants, parity, generator.rules_version)
