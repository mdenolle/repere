# Models with edited weights

Some models on Repère are open models whose weights somebody changed for a task, by fine-tuning or by
a direct edit. This page says how they are named, built and run.

## Rules

- **Name.** `<model>-<task>`: `qwen3.5-4b-rca-atlas` is Qwen3.5-4B edited for the RCA Atlas task.
- **Pinned.** The profile in [`open_models.yaml`](../config/models/open_models.yaml) names the original
  model, the commit and file that hold the change, and two SHA-256 hashes: the file's, and the changed
  weights'. Nothing is built or served when either differs.
- **Same settings.** Every serving setting comes from the original's profile, so the two differ in
  weights only.
- **Tools allowed, no added instructions.** The model gets the plain question, the tool descriptions and
  the answer format. It gets no skill, expert guidance or practice text. The AgentSeismo runner skips a
  task that adds them and records why. The dv/v tasks add none.
- **Next to its original.** Both run in the same experiment, with the same harness.

```bash
python -m repere_suites.edited_models build qwen3.5-4b-rca-atlas     # once; 9 GB, no GPU
pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/edited_models.yaml
pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/edited_models.yaml
```

To add a model, copy the `qwen3.5-4b-rca-atlas` block. The builder reads rank-one edits (`v`, `k` pairs)
of bfloat16 matrices. A full fine-tune or a LoRA needs a small extension.

## Models

| Model | Original | Task and author | Report |
|---|---|---|---|
| `qwen3.5-4b-rca-atlas` | `qwen3.5-4b` | RCA Atlas questions, by Maleen Kidiwela (Atlas commit `67f7e5f`, who calls it h1) | [Audit and first evaluation](edited_models_report.md) |

The edit is calculated correctly and does part of its job on new Atlas-style questions. On other tasks the
model can stop before giving its answer in the required form, so read its scores with the share answered.
