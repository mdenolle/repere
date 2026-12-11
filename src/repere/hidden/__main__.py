"""Build a suite's hidden test split: ``pixi run build-hidden <suite> --n-variants K``.

The master seed comes from ``--secret-seed``, else a suite-specific env var
(``REPERE_STALTA_TEST_SEED`` for synthetic_stalta), else ``REPERE_SECRET_SEED``.
There is no default. Fetch it out of band from the maintainers' private S3
bucket into the env var, for a single shell:

    export REPERE_SECRET_SEED="$(aws s3 cp s3://<private-bucket>/<path> -)"
    pixi run build-hidden synthetic_stalta --n-variants 3
    unset REPERE_SECRET_SEED

Output goes to ``$REPERE_EVAL_DATA_DIR`` (default ``data/private/``,
gitignored) in the shape the suite's loader merges. The command refuses a
tracked output path, refuses to write when difficulty parity fails (unless
``--allow-parity-failure``), and checks that no written file contains the seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import (
    GENERATORS,
    MissingSecretSeed,
    TrackedOutputError,
    default_private_dir,
    ensure_untracked_output,
    get_generator,
    resolve_secret_seed,
)
from .parity import difficulty_parity

# A seed an attacker can enumerate is no secret: anyone holding a hidden
# waveform could regenerate candidates until one matches.
WEAK_SEED_BITS = 64


def _seed_in_files(seed: int, paths: list[Path]) -> list[Path]:
    """Files whose bytes contain the seed's decimal digits.

    Seeds under 8 digits are skipped: their digits occur in any waveform by
    chance, and such a seed already drew the weak-seed warning.
    """
    needle = str(seed).encode()
    if len(needle) < 8:
        return []
    return [p for p in paths if needle in p.read_bytes()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="build-hidden", description=__doc__.split("\n\n")[0])
    ap.add_argument("suite", help=f"one of {sorted(GENERATORS)} (alias: dvv)")
    ap.add_argument("--n-variants", type=int, default=3, help="variants per public item")
    ap.add_argument("--secret-seed", default=None, help="master seed (integer); never commit it")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output dir (default $REPERE_EVAL_DATA_DIR or data/private/)",
    )
    ap.add_argument(
        "--allow-parity-failure",
        action="store_true",
        help="write even if the difficulty-parity check fails",
    )
    ap.add_argument(
        "--rules",
        action="store_true",
        help="print the suite's modification rules and parity tolerance, then exit",
    )
    args = ap.parse_args(argv)

    try:
        gen = get_generator(args.suite)
    except (KeyError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.rules:
        print(
            json.dumps(
                {
                    "suite": gen.suite,
                    "rules_version": gen.rules_version,
                    "parity_tolerance": gen.parity_tolerance,
                    "rules": gen.describe_rules(),
                },
                indent=2,
            )
        )
        return 0

    try:
        master = resolve_secret_seed(args.secret_seed, gen.seed_env_vars)
    except MissingSecretSeed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError:
        print("error: the secret seed must be an integer", file=sys.stderr)
        return 2
    if master.bit_length() < WEAK_SEED_BITS:
        print(
            f"warning: the seed has fewer than {WEAK_SEED_BITS} bits and can be "
            "brute-forced; use e.g. python -c 'import secrets; "
            "print(secrets.randbits(128))'",
            file=sys.stderr,
        )

    out_dir = args.out if args.out is not None else default_private_dir()
    try:
        ensure_untracked_output(out_dir)
    except TrackedOutputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        public = gen.public_items()
        variants = gen.generate(master, args.n_variants, public)
    except ImportError as exc:
        print(
            f"error: {gen.suite} needs a backend that is not importable here: {exc}",
            file=sys.stderr,
        )
        return 2

    parity = difficulty_parity(gen, variants, public)
    print(parity)
    if not parity.ok and not args.allow_parity_failure:
        print(
            "error: difficulty parity fails; nothing written. Narrow the rules or "
            "pass --allow-parity-failure and say why in the dataset card.",
            file=sys.stderr,
        )
        return 1

    written = gen.write(variants, public, out_dir)
    leaked = _seed_in_files(master, written)
    if leaked:
        for p in leaked:
            p.unlink()
        print(f"error: the seed appeared in {leaked}; files removed.", file=sys.stderr)
        return 1
    for p in written:
        print(f"wrote {p}")
    print(
        f"{len(variants)} hidden items from {parity.n_public} public items "
        f"(rules version {gen.rules_version}). Upload to the gated HF dataset "
        "gaia-hazlab/repere-hidden; the seed stays in the private S3 bucket."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
