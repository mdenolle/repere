"""dv/v (codameter) benchmark for processing agents that run code.

This is the worked example of Repère's *agent-with-tools* template:

* ``build``   - turn codameter's public cases into a dataset with seeded
  hidden variants (true dv/v re-drawn, one real-world nuisance added), in the
  same ``inputs/ scorer/`` layout as the RCA benchmark, ready for a pinned
  Hugging Face revision.
* ``task``    - Inspect tasks: a language model alone, or an agent with
  Python + codameter in a locked sandbox (``repere.bwrap_sandbox``).
* ``run``     - runs the tasks for several models one after another on one GPU
  and writes the results tables.

Read ``docs/agent_benchmark_template.md`` first.
"""

SCHEMA_VERSION = "dvv.bench.v0.1"
DATASET_ID = "codameter-agent"
