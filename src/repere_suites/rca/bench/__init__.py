"""Repère-RCA benchmark layer: expert-authored datasets, retrieval conditions, experiments.

This package extends the RCA suite (``repere_suites.rca``) for the controlled
experiments in ``docs/rca_experiment_protocol.md``. It reuses, rather than
replaces, the harness around it:

=========================  ====================================================
Need                       Reused from
=========================  ====================================================
model calls, logs, epochs  Inspect AI (as ``rca/run.py`` does)
seeded variants            ``repere.hidden`` (``derive_seed``, secret seeds)
host and model provenance  ``repere.provenance``
bootstrap CI, consistency  ``repere.reliability``
cost per sample            ``repere_suites.rca.cost`` and ``pricing/prices.yaml``
Atlas pins                 ``repere_suites.atlas`` (proprietary data, pulled)
=========================  ====================================================

Modules
-------
``dataset``     the ``inputs/ scorer/ atlas/`` layout (``docs/rca_dataset_format.md``):
                load, checksum, pin a Hugging Face revision, load assets.
``fixture``     a clearly synthetic five-case development dataset.
``transforms``  seeded, physically meaningful case transformations.
``retrieval``   retrieval clients: none, keyword, vector, graph, expert; the
                Atlas HTTP client and a synthetic mock.
``experiment``  conditions E0-E5 and the experiment config.
``scoring``     the separated metrics (answer, numeric, citation, abstention,
                retrieval, tool selection and execution, completion).
``tools``       scientific tools for E5.
``runner``      Inspect task, solver and scorer; result export.
``probe``       checks of an OpenAI-compatible inference endpoint.

Everything that imports ``inspect_ai`` or ``obspy`` does so lazily; the
package imports with PyYAML alone.
"""

from __future__ import annotations

SCHEMA_VERSION = "rca.bench.v0.1"

__all__ = ["SCHEMA_VERSION"]
