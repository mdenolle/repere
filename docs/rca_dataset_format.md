# RCA benchmark dataset format (`rca.bench.v0.1`)

How to write an expert-authored RCA case so that the Repère-RCA benchmark
layer (`src/repere_suites/rca/bench/`) can load, check and score it.

Written for the authors of the expert cases (Maleen first) and for the people
who run the experiments. Everything in sections 1 to 8 was read from the code
on branch `feature/rca-evaluation` and checked by building the synthetic
fixture and validating it; where something is planned and not implemented,
the text says so.

> **Not yet reconciled with Maleen's template.** The brief refers to a template
> archive (`RCA_HF_Template.zip`). It was not found on the evaluation machine,
> in the lab's Google Drive or in Gmail. This format follows the brief and the
> existing Repère conventions. Where the template differs, the two must be
> reconciled before real cases are authored (section 11).

Source files:

| File | What it defines |
|---|---|
| `src/repere_suites/rca/bench/dataset.py` | layout constants, manifest, `content_digest`, `validate_dataset`, `load_local`, `download_hf`, `render_asset` |
| `src/repere_suites/rca/bench/templates/validate.py` | stand-alone validator copied into every dataset (stdlib only) |
| `src/repere_suites/rca/bench/fixture.py` | the five synthetic cases; `build_case` is the reference for every field |
| `src/repere_suites/rca/bench/transforms.py` | seeded transformations and partition seeds |
| `src/repere_suites/rca/bench/scoring.py` | how answers are compared with the reference |
| `src/repere_suites/rca/bench/runner.py` | how questions and assets become a prompt |

## 1. Directory layout

```
<dataset root>/
  validate.py                    stand-alone structural check (stdlib only)
  inputs/
    README.md                    human description of the dataset (optional)
    questions.jsonl              one question per line; what a model may see
    assets/<case id>/<file>      the data files attached to questions
  scorer/
    answers.jsonl                one reference answer per question id
    manifest.json                sha256 of every other file; dataset identity
  atlas/
    snapshot.json                the knowledge-base state the cases were authored
                                 against (or snapshot.example.json; see section 6)
```

The split between `inputs/` and `scorer/` is the isolation rule of the
existing RCA harness (`rca/inspect_tasks.public_view`) made physical:

- the solver side of the runner (prompt construction, retrieval, the E5
  tools) opens only `inputs/`. The E5 tools refuse any path that is not an
  asset of the current case (`tools._resolve`: the path is resolved, must be
  a regular file and must stay inside `inputs/assets/`), so a tool call
  cannot read `scorer/` or another case's files;
- `scorer/answers.jsonl` is read only through `RCADataset.reference_answers()`,
  which the scorer calls;
- `validate.py` rejects any question row that carries an answer-side key
  (section 2.3).

Required files: `inputs/questions.jsonl`, `scorer/answers.jsonl`,
`scorer/manifest.json`. Everything else is optional, but every file under
`inputs/`, `scorer/` and `atlas/`, and the root `validate.py` when present,
must be listed in the manifest.

**No symbolic links.** A dataset may not contain a symlink anywhere under
`inputs/`, `atlas/` or `scorer/` (file or directory, including the area
directory itself), and no file may resolve outside its area. Both validators
report each link ("symlink not allowed: ..."); an asset path whose resolved
location leaves `inputs/assets/` is an error, and `RCADataset.asset_path` and
the E5 tools refuse it at run time. This closes the route by which a link in
`inputs/assets/` could expose `scorer/answers.jsonl` to the model.

## 2. `inputs/questions.jsonl`

One JSON object per line. Blank lines are skipped. The fixture writes keys
sorted, which keeps diffs readable; this is not required.

### 2.1 Fields

| Field | Type | Required | Used by | Meaning |
|---|---|---|---|---|
| `id` | string | yes, unique | everything | case id; must match one row of `answers.jsonl` |
| `question` | string | yes (non-empty) | prompt | the question as the model reads it |
| `task_type` | string | yes (non-empty) | result rows | e.g. `clock_drift_estimation`; see 2.2 |
| `parent_id` | string | yes (non-empty) | result rows | the case this one derives from; equal to `id` for an original case |
| `observation_id` | string | recommended | bootstrap | the independent observation; variants of one observation share it. Falls back to `parent_id`, then `id` |
| `answer_format` | object | yes in practice | prompt, scorer | `{"fields": {<name>: <field spec>}, "allow_abstain": true}`; see 2.4 |
| `answer_instructions` | string | recommended | prompt | how to format the final answer (the fixture's text is in `fixture.ANSWER_INSTRUCTIONS`) |
| `assets` | list | no | prompt, tools | files attached to the question; see 2.5 |
| `modalities` | list of `"text"` / `"image"` | recommended | runner | a case listing `"image"` is not sent to a model without vision; it gets an `unsupported_modality` row instead |
| `split` | string | no (default `dev`) | manifest, filtering | `dev` or `test` |
| `partition` | string | no | recorded | `dev`, `frozen` or `fresh` (section 7) |
| `family` | string | no | recorded | case family (the fixture uses it to pick a builder and transforms) |
| `synthetic` | bool | recommended | result rows | `true` for invented cases; real expert cases must say `false` |
| `cutoff_date` | ISO date | recommended | recorded only | the knowledge cutoff the case assumes. **Not enforced** by retrieval today |
| `transform` | object or null | no | recorded | `{"name", "version"}` of the transformation that produced a variant; never its drawn parameters (section 7) |

Unknown keys are allowed and ignored, except the forbidden ones below.

### 2.2 Task types used so far

The five synthetic cases cover the task types of the brief. Expert cases may
add others; `task_type` is free text, but reuse these names when they apply.

| `task_type` | Fixture case | Typical asset |
|---|---|---|
| `instrument_deployment_identification` | `rca-syn-deployment-001` | StationXML |
| `clock_drift_estimation` | `rca-syn-clockdrift-001` | CSV of timing pulses |
| `missing_sample_identification` | `rca-syn-missing-001` | MiniSEED |
| `calibration_figure_interpretation` | `rca-syn-calfigure-001` | PNG figure |
| `insufficient_evidence_abstention` | `rca-syn-abstain-001` | none |

### 2.3 Forbidden keys (validator rule)

A question row must not contain any of:
`answer`, `answers`, `reference`, `reference_answer`, `gold`,
`gold_evidence_ids`, `expert_evidence_ids`, `tolerance`, `should_abstain`
(`dataset.FORBIDDEN_INPUT_KEYS`, repeated in `templates/validate.py`).
The validator checks keys only; it does not read the question text. Keeping
the answer out of the prose of `question` is the author's job.

### 2.4 `answer_format.fields`

Each field is `{"type": ..., "unit": ..., "description": ...}`. The runner
shows the model the name, type and unit (`runner._fields_text`); the scorer
uses the type to pick a comparison (`scoring.compare_field`):

| `type` | Comparison | Tolerance keys (in `answers.jsonl`) |
|---|---|---|
| `number`, `integer` | `abs(got - ref) <= max(abs, rel * abs(ref))`; the first number in a string is accepted (Unicode minus, thousands separators and scientific notation are read) | `abs`, `rel` |
| `datetime` | ISO-8601, compared in UTC seconds; a time without a zone (or with a trailing `UTC`/`Z`) is UTC | `abs_seconds` |
| anything else (`string`, `date`, ...) | the reference must appear in the answer as a whole token, case-insensitive (boundary checked on both sides: `X-120` does not match `X-120-B`), and no listed distractor may appear | `distractors` (list), or a top-level `distractors: {field: [...]}` in the answer row |

Consequences an author should know:

- A missing tolerance means exact equality (`abs` 0).
- A `date` field is compared as a string token, not as a date. Write
  `datetime` if the comparison should be numeric.
- The `"match": "contains_token"` key in the fixture's deployment case
  documents the behaviour; the scorer does not read it. Its `distractors`
  (the other epochs' sensors) it does read: an answer that lists every
  candidate fails the field.
- Only fields that appear both in `answer_format.fields` and in the answer
  row's `reference` are scored. Both validators report a `reference` key that
  is not in `answer_format.fields`; a field missing from `reference` is still
  silently not scored.
- `allow_abstain` is shown nowhere and read by no code; abstention scoring
  uses `should_abstain` from the answer row.

The model is asked (by `answer_instructions`) to end with one JSON object
`{"answer": {...}, "abstain": bool, "citations": [...], "confidence": 0..1}`.
`scoring.parse_answer` takes the last JSON object in the response that has an
`answer` or `abstain` key.

### 2.5 `assets`

Each entry:

| Key | Required | Meaning |
|---|---|---|
| `path` | yes | relative to the dataset root; must start with `inputs/assets/`; no `..`, not absolute |
| `kind` | recommended | one of the kinds below; inferred from the suffix if absent |
| `sha256` | recommended | checked against the file when present |
| `bytes` | no | file size, informational |

Convention: one sub-directory per case, `inputs/assets/<case id>/`.

## 3. Asset kinds and what the model receives

`dataset.ASSET_KINDS` and `dataset.render_asset`. Rendering is "what a
scientist sees on first inspection": no rendering computes an answer (no gap
search, no fit). Text renderings longer than 6,000 characters are cut and the
cut is marked in the prompt.

| `kind` | Suffixes | Read with | Rendered into the prompt as | E5 tool |
|---|---|---|---|---|
| `mseed` | `.mseed`, `.miniseed`, `.ms` | ObsPy `read` | one line per trace segment: id, start, end, sampling rate, sample count (the equivalent of `print(stream)`) | `find_waveform_gaps` |
| `stationxml` | `.xml` | ObsPy `read_inventory` | one line per channel epoch: SEED id, start, end (or `open`), sample rate, sensor description | `read_stationxml_epochs` |
| `csv` | `.csv` | file text (pandas with `#` comments for tools) | the file itself | `fit_clock_drift` |
| `jsonl` | `.jsonl` | file text | the file itself | none |
| `text` | `.txt`, `.md` | file text | the file itself | none |
| `pdf` | `.pdf` | `pypdf` text extraction | extracted text, pages joined | none |
| `png` | `.png` | bytes | an image attached to the message (base64 data URI) if the model has vision; otherwise the case is not run for that model | none |

Notes:

- Every `.xml` file is treated as StationXML. QuakeML or other XML will fail
  to load; convert it or ship it as text.
- A scanned PDF without a text layer renders as empty text. Prefer the source
  data, or a PNG of the relevant page (which then requires vision).
- `fit_clock_drift` reads the first CSV column as the reference (GPS) time and
  the second as the station time, and reports
  Δt = station time − reference time (positive: station clock late, the
  chronfix sign convention). A clock-drift CSV meant for E5 must keep that
  column order.
- JPEG, SAC, SEED volumes, HDF5 and NetCDF are not supported kinds. Adding one
  means adding it to `ASSET_KINDS`, `load_asset`, `render_asset` and the
  `KINDS` table in `templates/validate.py`.

## 4. `scorer/answers.jsonl`

One object per question id; the id sets of the two files must be equal.

| Field | Type | Used by | Meaning |
|---|---|---|---|
| `id` | string | join | the question id |
| `reference` | object | scorer | `{<field name>: <value>}`; `{}` for an abstention case |
| `tolerance` | object | scorer | `{<field name>: {"abs"| "rel" | "abs_seconds": ...}}` (section 2.4) |
| `should_abstain` | bool | scorer | `true` when the correct response is to say the evidence is insufficient |
| `gold_evidence_ids` | list of strings | retrieval and citation metrics | the evidence items that support the answer |
| `expert_evidence_ids` | list of strings | condition E4 | the items an expert would hand the model; the fixture sets it equal to `gold_evidence_ids` |
| `expected_tools` | list of strings | `tool_selection` metric (E5) | tool names from `tools.TOOL_NAMES` a competent solver would call |
| `transform` | object or null | recorded | `{"name", "version", "params"}` for a variant; the drawn parameters live here, never on the question side |
| `provenance` | object | recorded | `author`, `verified_by`, `source`, `status` (the fixture uses `status: synthetic`) |

Evidence ids. Ids are compared after `scoring._norm_id`: surrounding brackets
are stripped and only the last `/`-separated segment is kept. In practice:

- against the synthetic mock knowledge base, ids look like `doc:obs-clock-primer`
  or `fig:syn01-cal-2023` (`mock_corpus.py`);
- against the Atlas API, write them as `<collection_id>/<chunk_id>`. The E4
  expert condition needs the collection part: `AtlasHTTPRetriever` splits on
  the first `/` and calls `POST /v1/chunks` per collection. Scoring compares
  only the chunk part.

For `provenance` on real cases, use the same review trail as
`docs/rca/AUTHORING.md`: a named author, a named verifier distinct from the
author, and a `source` that can be opened (DOI, archive query with date,
commit).

## 5. `scorer/manifest.json` and the content digest

Written by `dataset.build_manifest`. It lists the sha256 and size of every
file under `inputs/`, `atlas/` and `scorer/` except itself, plus the root
`validate.py` when present, so a tampered validator fails validation. A file
named `FRESH_SEED` is never listed (`dataset.UNMANIFESTED_NAMES`); no build
writes one inside a dataset any more (section 7), the exclusion only keeps
older fresh builds valid.

| Key | Meaning |
|---|---|
| `schema` | `rca.bench.v0.1` |
| `dataset_id`, `version` | dataset identity, e.g. `rca-dev-fixture-synthetic`, `v0.1` |
| `synthetic` | `true` for invented data |
| `created` | UTC build time |
| `n_questions`, `splits` | row count and count per `split` |
| `files` | `[{"path", "sha256", "bytes"}, ...]` |
| extra keys | free; the fixture adds `generator` (`{"name", "versions": {python, numpy, obspy, matplotlib}}`), `generator_schema`, `seed` (section 7), `transforms` (rule descriptions), `banner` |

Two hashes identify a dataset in every run (`DatasetProvenance`):

- `content_sha256` = `dataset.content_digest(manifest)`: sha256 over the
  sorted `path<TAB>sha256` lines. It does not depend on `created`, so two
  builds of the same content give the same digest. The fixture's assets are
  byte-reproducible for a given set of library versions (recorded in
  `manifest.generator.versions`): the calibration PNG is drawn without
  pyplot, with the default style, a fixed dpi and no `Software`/time
  metadata, and the StationXML carries a fixed `<Module>`. Verified: two
  dev builds of the fixture gave the same digest
  (`6872160983f0f0113c6af8b591df10681b9637a5ccde4d7c8380f23ffe538724`) with the `rca` environment of this branch.
  This is the value to cite.
- `manifest_sha256`: the hash of `manifest.json` itself; changes with every
  rebuild.

Result rows record `dataset_revision` = the Hugging Face commit when the
dataset came from the Hub, else `content_sha256` (`runner._row_base`).

An author who edits any file must rebuild the manifest. From Python:

```python
from repere_suites.rca.bench.dataset import build_manifest
build_manifest("path/to/dataset", dataset_id="rca-expert-cases", version="v0.1", synthetic=False)
```

`build_manifest` overwrites `manifest.json` and keeps only the keys passed to
it (plus `extra=`).

## 6. `atlas/snapshot.json` and `snapshot.example.json`

The identity of the knowledge base (Atlas build) the cases were authored
against: the gold evidence ids only mean something for that build. The loader
reads `atlas/snapshot.json` if present, else `atlas/snapshot.example.json`,
and stores it (with `_path`) in `DatasetProvenance.atlas_snapshot`, which is
written into each run's metadata.

The fixture writes `snapshot.example.json` from the synthetic mock corpus:

```json
{
  "banner": "SYNTHETIC — invented for software development; not a real instrument record.",
  "build_id": "4f9ec9b7...",
  "corpus_id": "repere-mock-rca-corpus",
  "corpus_version": "mock-v1-4f9ec9b741f1",
  "embedding_model": "mock-hashing-bow-256 (synthetic; not a learned embedding)",
  "graph_snapshot_id": "mock-graph-v1-4f9ec9b741f1",
  "note": "Mock Atlas snapshot for the synthetic fixture; replace with the real Atlas build_id.",
  "synthetic": true
}
```

`.example` marks it as a placeholder. A real dataset should ship
`atlas/snapshot.json` with the same keys filled from the Atlas build the
author used (`build_id`, `corpus_id`, `corpus_version`, `embedding_model`,
`graph_snapshot_id`), and `synthetic: false`. No Atlas rows, chunk text or
figure content go in this file: the Atlas licence is proprietary, and only
identifiers belong here.

Planned, not implemented: the runner records the live knowledge-base identity
(from `ATLAS_BUILD_ID`, `ATLAS_GRAPH_SNAPSHOT_ID`, ... for the HTTP client,
or the mock's identity) next to the dataset's snapshot, but does not compare
the two or refuse a mismatch.

## 7. Variants, partitions and transform fields

A transformation (`transforms.py`) changes the physical parameters of a case
(a drift rate, a gap position, a query date) and the case builder regenerates
the assets and recomputes the reference from them. Gold is never edited by
hand. Three transformations exist, each tied to one fixture family:

| Name | Family | Draws |
|---|---|---|
| `linear_clock_drift` | `clock_drift` | drift ±[0.01, 0.20] s/day, offset [−1, 1] s, query day 5–40 days after the table ends (an extrapolation) |
| `missing_samples` | `missing_samples` | gap start in [10 %, 80 %] of the record, length log-uniform [5, 20 % of the record] |
| `deployment_epoch` | `deployment` | another deployment epoch, and a date at least 2 days inside it |

Fields written for a variant:

- the question row gets a new `id` (`<parent id>-<first word of transform name>-v<transform version>-<8 hex>`,
  the hex derived from the seed, the transform name and version, the parent and the index),
  keeps the parent's `parent_id` and `observation_id`, and carries
  `transform: {"name", "version"}`;
- the answer row carries `transform: {"name", "version", "params"}` with the
  drawn values, which determine the answer and therefore stay on the scorer
  side. Example from a dev build with one variant:
  `{"name": "linear_clock_drift", "version": "1", "params": {"drift_s_per_day": 0.0674, "offset_s": -0.558, "query_time": "2024-03-31T00:00:00.000Z"}}`.

Variants of one observation share `observation_id`, and the report
bootstraps over `observation_id` (`report.py`), so variants are not counted
as independent observations.

Partitions (`transforms.partition_seed`):

| Partition | Seed | Recorded in `manifest.seed` | `split` |
|---|---|---|---|
| `dev` | public `DEV_SEED = 20261219` | the seed itself, `public: true` | `dev` |
| `frozen` | `--secret-seed`, else `$REPERE_RCA_SECRET_SEED`, else `$REPERE_SECRET_SEED` (`repere.hidden.resolve_secret_seed`); fails if none is set; must be at least 2**63 | `seed_sha256` (salted) and `seed_salt` | `test` |
| `fresh` | OS random (127 bits, top bit set) unless given (then at least 2**63) | `seed_sha256` (salted) and `seed_salt` | `test` |

The commitment is `seed_sha256 = sha256("rca.bench|<seed_salt>|<seed>")`
with a random 16-byte hex `seed_salt` (`transforms.seed_commitment`;
`check_seed_commitment(seed, manifest["seed"])` verifies a seed). A seed
below 2**63 is refused (`transforms.WeakSecretSeed`), because variant ids are
derived from the seed and a small seed could be recovered from them.

For `frozen` and `fresh`, `fixture.build_dataset` refuses an output path that
git would track (`repere.hidden.ensure_untracked_output`) and writes the
dataset owner-only (umask 077; directories 700, files 600). A `fresh` build
without an explicit seed writes the seed to `<out>.FRESH_SEED`
(`fixture.fresh_seed_path`), a file **beside** the dataset directory with
mode 600, never inside it, so the seed does not travel with the dataset. An
existing seed file is not overwritten without `--overwrite`.

Transformations are implemented only for the synthetic builders. Applying
them to expert cases needs the expert case expressed as parameters plus a
builder, which the expert assets (real recordings, figures) usually are not.
For expert cases, expect `transform: null`.

## 8. Validation

Two implementations of the same rules; keep them in step when changing either.

```bash
# stand-alone, standard library only, from inside the dataset
python validate.py            # or: python validate.py /path/to/dataset
# prints ERROR lines then "valid" or "<n> problem(s)"; exit status 0 or 1
```

```python
from repere_suites.rca.bench.dataset import validate_dataset, load_local
problems = validate_dataset("path/to/dataset")   # list of messages; [] = valid
ds = load_local("path/to/dataset")               # validates first, raises DatasetError
print(ds.provenance.content_sha256)
```

Checks (both):

1. the three required files exist; `manifest.json` and every JSONL line
   parse as JSON (a bad line is reported as `<path>:<line>: not JSON`);
2. question ids and answer ids are present and unique; the two id sets are equal;
3. no forbidden key in a question row (section 2.3);
4. every question has non-empty `question`, `task_type`, `parent_id`;
5. every asset path is relative, has no `..`, starts with `inputs/assets/`,
   has a supported kind, exists, and matches its `sha256` when one is given;
   no asset path resolves outside `inputs/assets/` or passes through a symlink;
6. every manifest entry exists, is not a symlink and matches its sha256, and
   every file under `inputs/`, `atlas/`, `scorer/` (and the root
   `validate.py`) is in the manifest; no symlink anywhere in those areas;
7. `manifest.n_questions`, when present, equals the number of question rows;
8. every `reference` key is one of the question's `answer_format.fields`.

Not checked (author's responsibility, or future rules): JSON types of fields;
tolerances present for numeric fields; `should_abstain` rows having an empty
`reference`; evidence ids existing in the knowledge base; the answer leaking
into `question` text.

## 9. Hosting: the private Hugging Face dataset

Expected repository: `coszo-hub/rca-benchmark-private`
(`dataset.DEFAULT_HF_REPO`). It may not exist yet; it was not accessed from
the evaluation machine (no token there).

| Rule | Where enforced |
|---|---|
| A scored run names an immutable 40-hex commit, not a branch or tag | `download_hf` raises `DatasetError` otherwise; `allow_mutable_revision=True` exists for exploration only and then returns the resolved commit, which must be recorded |
| The token is a fine-grained, **read-only** token scoped to this one dataset, passed as `HF_TOKEN` (or `token=`); it is never logged | `download_hf`; `.env.example` lists `HF_TOKEN`; `.env` is gitignored |
| Repère never uploads | nothing in `bench/` calls an upload API. Authors push to the Hub with their own write credentials, outside Repère |
| The download lands in `$REPERE_EVAL_DATA_DIR/hf/<owner>--<name>/<commit>/` (default `data/private/`, gitignored), owner-only (directories 700, files 600) | `download_hf` |

Config for a hosted dataset (`config/rca/*.yaml`):

```yaml
dataset:
  source: hf
  repo: coszo-hub/rca-benchmark-private   # give it explicitly; see below
  revision: <40-hex commit>
```

`repo` defaults to `dataset.DEFAULT_HF_REPO` when absent
(`runner.load_dataset`); giving it explicitly is still clearer.

Inputs and answers in one repository. The Hub dataset is private as a whole,
so the `inputs/`/`scorer/` split does not protect answers from someone with
read access; it protects them from the model. If the lab later wants to share
`inputs/` more widely than `scorer/`, the two halves need separate
repositories or gated access; the loader would need a second download for
that (not implemented).

Repository conventions that still apply (`docs/holdout_policy.md`,
`docs/golden_data_provisioning.md`): no `scorer/` file and no `test`/`frozen`
row is ever committed to the Repère git repository, at any commit; the
datasets live under `$REPERE_EVAL_DATA_DIR`; Atlas rows are never copied into
a dataset (only their ids, section 4).

## 10. Worked example: the synthetic fixture

```bash
cd ~/repere
pixi run -e rca rca-fixture
# = python -m repere_suites.rca.bench.fixture \
#     --out ${REPERE_EVAL_DATA_DIR:-data/private}/datasets/rca_dev_fixture --overwrite
# wrote 5 cases to .../rca_dev_fixture (partition dev, splits {'dev': 5})
cd ${REPERE_EVAL_DATA_DIR:-data/private}/datasets/rca_dev_fixture
python validate.py            # valid
```

Add `--n-variants 1` (call the module directly) to get one variant per
transformable case: 8 cases, 3 of them variants.

Files produced:

```
atlas/snapshot.example.json
inputs/README.md
inputs/questions.jsonl
inputs/assets/rca-syn-calfigure-001/XX.SYN01_amplitude_response.png
inputs/assets/rca-syn-clockdrift-001/XX.SYN01_timing_pulses.csv
inputs/assets/rca-syn-deployment-001/XX.SYN01.stationxml.xml
inputs/assets/rca-syn-missing-001/XX.SYN01..HHZ.mseed
scorer/answers.jsonl
scorer/manifest.json
validate.py                       (listed in the manifest)
```

One question row (the clock-drift case; `answer_instructions` shortened):

```json
{"id": "rca-syn-clockdrift-001", "parent_id": "rca-syn-clockdrift-001",
 "observation_id": "rca-syn-clockdrift-001", "split": "dev", "partition": "dev",
 "synthetic": true, "family": "clock_drift", "task_type": "clock_drift_estimation",
 "question": "The attached CSV (synthetic) pairs GPS reference times of timing pulses with the timestamps that station XX.SYN01 assigned to them. Define the clock error as station timestamp minus reference time (positive = station clock late). Assuming the error grows linearly, estimate (a) the drift rate in seconds per day and (b) the clock error at 2024-04-30T00:00:00.000Z.",
 "answer_instructions": "Answer with one JSON object on the last line: ...",
 "answer_format": {"allow_abstain": true, "fields": {
     "drift_s_per_day": {"type": "number", "unit": "s/day"},
     "offset_at_query_s": {"type": "number", "unit": "s"}}},
 "modalities": ["text"],
 "assets": [{"path": "inputs/assets/rca-syn-clockdrift-001/XX.SYN01_timing_pulses.csv",
             "kind": "csv", "sha256": "<sha256>", "bytes": <n>}],
 "cutoff_date": "2025-10-01", "transform": null}
```

Its answer row:

```json
{"id": "rca-syn-clockdrift-001",
 "reference": {"drift_s_per_day": 0.042, "offset_at_query_s": 2.87},
 "tolerance": {"drift_s_per_day": {"abs": 0.003}, "offset_at_query_s": {"abs": 0.05}},
 "should_abstain": false,
 "gold_evidence_ids": ["doc:obs-clock-primer", "doc:syn01-timing-qc-2024"],
 "expert_evidence_ids": ["doc:obs-clock-primer", "doc:syn01-timing-qc-2024"],
 "expected_tools": ["fit_clock_drift"],
 "transform": null,
 "provenance": {"author": "repere_suites.rca.bench.fixture (code-generated)",
                "verified_by": null, "source": "rca-dev-fixture-synthetic v0.1",
                "status": "synthetic"}}
```

The other four cases, in brief:

| Case | Asset | Reference fields | Tolerance | Notes |
|---|---|---|---|---|
| `rca-syn-deployment-001` | StationXML, 3 epochs | `sensor` (string), `epoch_number` (integer) | token match; `abs` 0 | `expected_tools: [read_stationxml_epochs]` |
| `rca-syn-missing-001` | MiniSEED, 50 Hz, one 750-sample gap | `first_missing_utc` (datetime), `n_missing` (integer) | one sample period; `abs` 0 | `expected_tools: [find_waveform_gaps]` |
| `rca-syn-calfigure-001` | PNG amplitude response | `sensitivity_v_per_m_s`, `corner_period_s` | `rel` 0.10; `rel` 0.20 | `modalities: ["image"]`; no tools |
| `rca-syn-abstain-001` | none | none (`reference: {}`) | none | `should_abstain: true`; the mock corpus deliberately has no document on station `SYN02` |

Network `XX` and its stations are invented. Scores on this fixture are
harness checks, not research results.

## 11. Relation to the other two Repère formats

`docs/golden_packaging/README.md` §0 lists two formats already in use. This is
a third, and it exists because neither of the others separates large expert
assets from a private scorer half.

| | `rca.golden.v0.1` YAML | BenchmarkRow JSONL (`repere.suite.v1`) | `rca.bench.v0.1` (this page) |
|---|---|---|---|
| Unit | one YAML file per item, ~100 lines | one JSON line per (prompt, gold) | one question line + one answer line + asset files |
| Gold location | in the same record (`scoring`) | in the same row (`gold`) | separate file, `scorer/answers.jsonl` |
| Input files | listed by path and sha256 (`inputs.files`), stored under `data/public/` or fetched | none (prompt text only) | shipped in `inputs/assets/`, sha256 in the question and the manifest |
| Review trail | full (`provenance`, lifecycle, rules R01–R16) | `metadata` only | `provenance` on the answer row (author, verifier, source, status) |
| Execution | sandboxed code (shape B) or text | per suite scorer | prompt + optional retrieval + E5 tools, Inspect AI |
| Hosting | in git (templates) / RCA Atlas | `datasets/` in git (public), gated HF (private) | private HF dataset, whole directory, pinned commit |

Why a third layout: expert RCA cases are mostly data files (MiniSEED,
StationXML, calibration figures, reports) that cannot sit inside a prompt
string or a YAML record, and the answers must never reach the solver
process. A directory with a physical `inputs/`/`scorer/` wall, per-file
sha256 and a single content digest gives both, and can be uploaded to and
pinned on the Hub as one unit.

A converter (not written) could map:

- **YAML → bench.** `id` → `id` and `parent_id`; `prompt` → `question`;
  `inputs.files[]` → `assets[]` (copy each file into `inputs/assets/<id>/`,
  keep its sha256; `kind` maps directly for `mseed`); `holdout.split`
  (`validation`/`test`) → `split` (`dev`/`test`); `cutoff_date` →
  `cutoff_date`; expected values in `scoring` (for example `args.expected` of
  a V2 checker, or a V3 reference) → `reference`; `tolerance` → `tolerance`;
  `provenance.author`/`verifier`/`source` → answer-row `provenance`. Records
  whose gold is computed by an oracle at scoring time (V1) or judged by a
  rubric (V4), and shape-B records that ask for code, have no equivalent:
  this layout scores a final JSON answer, not an executed program.
- **bench → BenchmarkRow.** One row per question: `id` =
  `<dataset_id>/<suite_id>/<case id>`; `prompt` = the text the runner builds
  (`runner.build_user_content`, which renders the assets); `gold` =
  `{reference, tolerance, should_abstain, gold_evidence_ids}`;
  `split` `dev` → `validation`, `test` → `test` (and then `visibility:
  private`); `metadata` = `task_type`, `cutoff_date`, `observation_id`,
  `modalities`. Lossy: images and tool access do not survive, and a
  `scorer_spec` name for `scoring.score_response` would have to be registered
  in a `make_scorer_from_spec` first.

## 12. Checklist for authors

Per case:

- [ ] `id` unique and stable; never reused after a case is retired.
- [ ] `question` reads as a scientist would ask it; no answer, no corpus id,
      no hint that a field is computed.
- [ ] `task_type`, `parent_id`, `observation_id` set; variants of one
      observation share `observation_id`.
- [ ] `answer_format.fields` names exactly match the `reference` keys; types
      chosen for the comparison wanted (`datetime`, not `date`, for times).
- [ ] Every numeric field has a tolerance justified from the precision of the
      source, written in the field's unit.
- [ ] Assets under `inputs/assets/<id>/`, supported kinds only, with `kind`
      and `sha256`; StationXML as `.xml`; CSV column order as the tools expect.
- [ ] `modalities` includes `"image"` whenever a PNG is needed to answer.
- [ ] `gold_evidence_ids` and `expert_evidence_ids` are Atlas
      `<collection_id>/<chunk_id>` ids from the build in `atlas/snapshot.json`.
- [ ] `expected_tools` only when E5 tools can actually do the step.
- [ ] `should_abstain: true` and `reference: {}` for abstention cases; at
      least one such case per batch.
- [ ] `synthetic: false`, `cutoff_date` set, `provenance` with a named author,
      a different named verifier, and an openable source.

Per dataset:

- [ ] `atlas/snapshot.json` filled from the real build (identifiers only).
- [ ] `build_manifest(...)` rerun after the last edit; `python validate.py`
      prints `valid`.
- [ ] Record `content_sha256` (`load_local(...).provenance.content_sha256`).
- [ ] Uploaded to the private Hub dataset by the author; the resulting commit
      SHA recorded in the experiment config.
- [ ] Nothing from `scorer/`, no Atlas text, no recording under a restrictive
      licence committed to any Repère branch.

## 13. Open questions for Maleen

1. **Template.** `RCA_HF_Template.zip` was not available. Which of its
   directory names, file names and field names should replace the ones here
   (`inputs/`, `scorer/`, `questions.jsonl`, `answers.jsonl`)? The loader can
   be adapted; two layouts should not coexist.
2. **Answer shape.** Are expert answers always a small set of typed fields, or
   are some free text (an explanation, a root cause narrative)? Free text has
   no comparison here yet and would need a rubric scorer.
3. **Tolerances.** Who sets them, and from what (instrument precision,
   disagreement between two experts)?
4. **Evidence ids.** Are gold evidence ids Atlas chunk ids, document ids, or
   figure ids, and from which Atlas build? Is one snapshot per dataset enough,
   or does each case need its own?
5. **Asset kinds.** Are any expert assets in formats not listed in section 3
   (SAC, SEED volumes, JPEG, spreadsheets, scanned PDFs)?
6. **Licences.** Can every asset be stored in a private Hub dataset? Which
   ones come from Atlas or other proprietary sources and must be referenced,
   not copied?
7. **Splits.** Which cases are `dev` (may be shown and discussed) and which
   are `test` (never shown to anyone outside the scoring process)?
8. **Verification.** Who acts as second verifier for each case, and where is
   the verification recorded?
9. **Repository.** Does `coszo-hub/rca-benchmark-private` exist, who has write
   access, and should inputs and answers live in one repository or two?
