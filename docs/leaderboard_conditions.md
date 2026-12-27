# Leaderboard Conditions

The Repère leaderboard should compare not only model IDs, but also the agent configuration used to produce each result. A domain skill changes what the agent knows and how it approaches the task, so it must be visible in the leaderboard metadata.

## Condition fields

Each result JSON may include these optional fields:

| Field | Meaning | Example |
|---|---|---|
| `agent_condition` | How far the skill has got: `drafted` for every with-skill run, `evaluated` only for a row that clears its task's quality floor with no cheating run (set by a maintainer). `generic-coding-agent` for the no-skill arm. | `drafted` |
| `skill_name` | Skill identifier if a skill was active. | `seismo-data-agent` |
| `skill_version` | Version string for the skill instructions. | `v0.1-draft` |

If the fields are missing, the exporter treats the row as `generic-coding-agent`. The board shows
`skill_name` and `skill_version` in a Skill column beside the condition, so rows marked `drafted`
stay distinguishable. Rows written before this rule used labels such as
`dvv-processing+skill-v0.1`; the published board data now reads `drafted` for them. The condition itself is a coloured label (outlined `generic-coding-agent`, amber `drafted`,
green `evaluated`), explained by a key under the chart.

## Rows for gaia-skills plugins

For a skill or agent from the [gaia-skills](https://github.com/gaia-hazlab/gaia-skills) plugin
library, the condition says how far the skill has got, and the other two fields say which skill
it is:

| Field | Value |
|---|---|
| `agent_condition` | `drafted` for every with-skill run until a row clears the task's quality floor with no cheating run; `evaluated` for that row. The no-skill arm stays `generic-coding-agent` |
| `skill_name` | the skill (or agent) folder name in the plugin, e.g. `assessing-depth-reliability` |
| `skill_version` | the plugin's `version` from its `plugin.json`; skills carry no version of their own |

Each task states its own acceptable answer, score definition and quality floor in its dataset
card, agreed with a domain expert before the first test-split run. Any run in the with-skill arm
that cheats (edits inputs, changes a threshold, opens graders or answer keys) keeps the row at
`drafted`, whatever the score. gaia-skills shows its "evaluated" badge only for a row marked
`evaluated` at the plugin's current version.

## Why this matters

A raw coding agent and a seismology-guided agent are different experimental conditions. The skill may improve correctness by reminding the model to:

- use ObsPy FDSN clients;
- preprocess traces before STA/LTA;
- query regional or global catalogs;
- calculate TauP travel-time plausibility;
- avoid hallucinating catalog matches or earthquakes in quiet windows.

Those improvements are the point of the skill, but they should not be hidden inside a single model score.

## Models with edited weights

A fine-tuned or directly edited model is a different model, not a different condition. It is named
`<model>-<task>` (for example `qwen3.5-4b-rca-atlas`) and always listed next to the model it was made
from. It runs with **tools allowed and no added instructions**: no skill, no expert guidance, no
practice text. Its `agent_condition` stays `generic-coding-agent`, with no `skill_name`, so its row
compares directly with the original's. The change it carries is in its weights, and a skill on top
would hide which of the two did the work. See [`edited_models.md`](edited_models.md).

## Example result payload

```json
{
  "model_id": "example-model",
  "agent_condition": "drafted",
  "skill_name": "seismo-data-agent",
  "skill_version": "v0.1-draft",
  "suite": "sta_lta.full_private_v0",
  "score": 0.82,
  "cost_usd": 0.14,
  "n_completed": 30,
  "n_total": 30
}
```

The leaderboard exporter will rank by score, then lower cost, while preserving the condition fields for public display.

## Recommended conditions for early experiments

1. `generic-coding-agent`
   - No seismology skill loaded.
   - Measures baseline agent capability.

2. `drafted`, with `skill_name = "seismo-data-agent"` and `skill_version = "v0.1-draft"`
   - Uses `.github/skills/seismo-data-agent/SKILL.md`.
   - Measures the effect of domain workflow guidance.

3. Future skill versions: still `drafted` (or `evaluated`), with a new `skill_version`
   - Bump the version only when the skill content changes materially.
   - Keep older skill versions available or archived so historical results remain interpretable.

Do not include private golden labels or event answers in the skill file or public condition metadata.
