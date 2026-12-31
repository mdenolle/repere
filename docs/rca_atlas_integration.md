# Repère-RCA and RCA Atlas: how retrieval is wired

This note says how the Repère-RCA benchmark layer (`src/repere_suites/rca/bench/`)
retrieves evidence from RCA Atlas. It covers what is recorded per retrieval, how
the synthetic mock works, how evaluation material stays out of the index, how a
Repère record maps onto Atlas's own `model_eval` schema, the licence constraint,
and what Machine 1 (the Atlas host) has to provide.

Each statement is marked **verified** (read in the code or run on Machine 2),
**derived** (read from the code but not exercised against a live Atlas), or
**planned** (not built yet). Since 2026-12-30 Machine 2 runs a private copy of
the real Atlas search service (§12). Every retrieval number produced before that
comes from the synthetic mock.

Sources read for this note:

| Side | Path | State |
|---|---|---|
| Repère | `src/repere_suites/rca/bench/retrieval.py`, `mock_services.py`, `mock_corpus.py`, `runner.py`, `experiment.py`, `endpoints.py`, `scoring.py` | branch `feature/rca-evaluation` |
| Repère | `config/rca/endpoints.yaml`, `config/rca/pilot.yaml`, `.env.example` | same |
| Repère | `src/repere_suites/atlas/__init__.py`, `pins.yaml` | same |
| Atlas | `src/graphrag_runtime/app/main.py`, `models.py`, `repository.py`, `config.py` | `coszo-hub/Atlas` main `fc83040` |
| Atlas | `src/graphrag_runtime/migrations/001_initial.sql`, `004_paper_passages.sql`, `compose.yaml`, `README.md`, `discover_corpora.py` | same |
| Atlas | `src/model_eval/schemas.py`, `runner.py`, `README.md` | same |
| Atlas | `src/ooi_llm_relay/relay.py`, `README.md` | same (branch `ooi-llm-relay` is merged into main) |

## 1. The Atlas Graph-RAG API (verified by reading the Atlas code)

A FastAPI app, `src/graphrag_runtime/app/main.py`, over a read-only Postgres role
that may only call `SECURITY DEFINER` functions in schema `graphrag_api`.

**Address.** The container listens on 8000. `compose.yaml` publishes it on
`127.0.0.1:${GRAPHRAG_API_PORT:-8000}`; the README's rootless deployment uses
`GRAPHRAG_API_PORT=18000`. It binds loopback only, so Repère reaches it through
an SSH tunnel to the Atlas host (`ATLAS_API_URL=http://127.0.0.1:18000` in
`.env.example`).

**Auth.** Every `/v1/*` route requires header `X-API-Key`. The server stores
only SHA-256 digests of accepted keys (`GRAPHRAG_API_KEY_SHA256`, comma
separated) and compares with `hmac.compare_digest`. A wrong or missing key
returns 401. `/health` and `/` need no key.

**Routes Repère uses or mirrors.**

| Route | Request model (`models.py`) | Response | Notes |
|---|---|---|---|
| `GET /health` | none | `{"status": "ok"}` or 503 | Deliberately returns no version (comment in `main.py`). |
| `POST /v1/search` | `SearchRequest`: `query` (2-1000 chars), `limit` 1-50 (default 10), `lexical_weight` 0-1 (0.45), `vector_weight` 0-1 (0.55), `collection_ids` (≤20) | `SearchResponse {query, hits: [SearchHit]}` | 422 if both weights are 0. |
| `POST /v1/context` | `ContextRequest` = `SearchRequest` + `graph_hops` 0-3 (1), `neighbors_per_seed` 1-25 (8), `tool_limit` 0-10 (3) | `ContextResponse {query, hits, neighbors: [Neighbor], tool_hints}` | Hybrid search, then a graph walk from the hits' nodes. |
| `POST /v1/neighbors` | `NeighborsRequest`: `seeds: [{collection_id, local_id}]` (1-20), `hops` 1-3, `limit` 1-100 | `{neighbors: [Neighbor]}` | Not called by the Repère client; served by the mock. |
| `POST /v1/chunks` | `ChunksByIdRequest`: `collection_id` (`^[a-z0-9_]{2,60}$`), `chunk_ids` (1-12, `^[A-Za-z0-9_.:-]{3,120}$`) | `SearchResponse` | Chunks in the order asked; unknown ids are left out. `score` is fixed at 1.0. |

Atlas also serves `/v1/passages`, `/v1/papers-naming`, `/v1/papers-linked`,
`/v1/paper-links`, `/v1/papers-by-author`, `/v1/tools` and `/v1/answer`
(the last calls Gemini). Repère does not use them.

**Shapes.**

- `SearchHit`: `chunk_id`, `collection_id`, `collection_label`, `title`, `text`,
  `score`, `lexical_score`, `vector_score`, `citations: [{source_id, title, url}]`,
  `metadata` (`node_local_id`, `locator`; `places` for passages and chunks).
- `Neighbor`: `collection_id`, `local_id`, `name`, `depth`, `direction`
  (`in`/`out`), `predicate`, `source_url`. It does **not** name the seed it was
  reached from, nor the path; `predicate` is the last edge's.

**Hybrid ranking** (`graphrag_api.hybrid_search`, latest definition in
`migrations/004_paper_passages.sql`):

- lexical: Postgres full text, `websearch_to_tsquery('english', query)` matched
  against `chunks.search_tsv`, ranked by `ts_rank_cd`, top `4·limit`;
- vector: pgvector cosine distance (`<=>`) over 384-dimensional
  `BAAI/bge-small-en-v1.5` embeddings (FastEmbed), top `4·limit`;
- fusion: weighted reciprocal-rank fusion with k = 60,
  `score = vector_weight/(60 + vector_rank) + lexical_weight/(60 + lexical_rank)`,
  a missing rank contributing 0, over a `FULL JOIN` of the two lists;
- `lexical_score` and `vector_score` in the response are `1/(60 + rank)`, not
  `ts_rank_cd` or cosine values, and are reported whatever the weights.
- Only the active build (`graphrag.active_corpus`) is searched. Collections
  named `*_fulltext` are left out unless a request names them (migration 003).

**Graph context** (`/v1/context`): each hit's `(collection_id,
metadata.node_local_id)` becomes a seed (at most 20); `graphrag_api.graph_neighbors`
walks `edge_facts` in both directions up to `graph_hops`, sharing a budget of
`min(100, neighbors_per_seed × n_seeds)` neighbours across seeds in hit order.
If the walk fails or times out, the hits come back without neighbours (no error).

## 2. Retrieval modes and how each maps onto Atlas

Conditions are defined in `experiment.py` (`CONDITIONS`): E0 none, E1 keyword,
E2 vector, E3 graph, E4 expert, E5 graph + tools. The retrieval backend is chosen
per experiment (`retrieval.backend: mock | atlas` in the config) and the same
`k` and `graph_hops` apply to every condition. `make_retriever()` in
`retrieval.py` builds the client.

| Mode | `AtlasHTTPRetriever` (real Atlas) | `MockRetriever` (in-process, synthetic) |
|---|---|---|
| none | no call; empty record | same |
| keyword | `POST /v1/search`, `lexical_weight=1, vector_weight=0`, `limit=k` | BM25 (k1 1.2, b 0.75) over title + text |
| vector | `POST /v1/search`, `lexical_weight=0, vector_weight=1` | cosine over a 256-dim hashed bag of unigrams and bigrams (not a learned embedding) |
| graph | `POST /v1/context`, weights `lexical_weight=0.45, vector_weight=0.55` sent explicitly (Atlas's defaults), `graph_hops` from config, `tool_limit=0`; items = hybrid hits; neighbours recorded as graph nodes (`role: "neighbor"`, `text: null`) and edges; the request parameters go into `record.params` and `record.retrieval_method` = `atlas_context: hybrid seed hits + graph neighbours` | entities named in the question (station, sensor, concept keywords) seed a breadth-first walk; only documents reachable from them are candidates, ranked by BM25 plus a proximity bonus |
| expert | `POST /v1/chunks`, grouped per collection, at most 12 ids per request (`CHUNKS_PER_REQUEST`), the expert's order kept; ids given as `<collection_id>/<chunk_id>`, or bare ids read in `$ATLAS_EXPERT_COLLECTION` | look up the ids in the mock corpus |

The query sent is the question text cut to 1000 characters. `collection_ids`
defaults to empty (all collections except `*_fulltext`).

Things to know before reading E1-E3 numbers from the real Atlas (**derived** from
the SQL and the client, not yet observed live):

1. **Keyword mode is not purely lexical when lexical matches are few.**
   `websearch_to_tsquery` joins plain words with AND, so a whole natural-language
   question often matches no chunk. Because the fusion is a `FULL JOIN`, vector
   candidates still come back with score 0 and fill the `limit`. A keyword
   record can therefore contain hits that are vector-only. They can be detected
   per item: `scores.lexical == 0.0`. The analysis should either drop them or
   report how many there are. Possible fixes: extract keywords before querying,
   or have Atlas drop zero-score rows (a request to Atlas, see §8).
2. **Graph mode on Atlas is hybrid search plus a neighbour list.** The evidence
   items are the same hybrid hits; neighbours only add lines of the form
   `seed --PREDICATE--> collection/local_id` to the prompt (first 30), with no
   text. The mock's graph mode instead *restricts* candidates to graph-reachable
   documents. E3 against the mock and E3 against Atlas are therefore different
   procedures, not the same procedure on different data. E3 retrieval metrics
   on Atlas therefore measure the seed hits.
3. **The edge source may be unknown.** `Neighbor` has no seed field in Atlas
   `fc83040`. The client uses the real seed when the response gives `seed_id`
   or `seed_collection_id`/`seed_local_id`, and otherwise writes
   `"source": "seed"`; in that case the relation between a hit and a
   neighbour cannot be rebuilt from the record.
4. **Expert ids must carry their collection.** The client splits ids on the
   first `/`. A bare id (for example the fixture's `doc:syn01-deployment-log`)
   is read in `$ATLAS_EXPERT_COLLECTION` (or the constructor's
   `expert_collection=`) when set; otherwise the record gets an `error` naming
   the ids and the variable, and the row is void `retrieval_error`. Ids are
   sent at most 12 per request; any id the server does not return is listed in
   `error` (the row is void). The mock server also refuses more than 12 ids
   with 422, as Atlas does.
5. **Figure detection is by name.** An item is a figure when its
   `collection_id` contains `figure` (Atlas's curated collection is `figures`).

Retrieval scoring (`scoring.retrieval_metrics`) compares ids as
`collection/chunk`: two ids match when they are equal, or when one side has no
collection and the chunk ids are equal. So `figures/abc` and `abc` match, but
`figures/abc` and `literature/abc` do not.

## 3. What is recorded per retrieval (verified)

Every call returns a `RetrievalRecord` (`retrieval.py`). The solver stores
`record.to_dict()` in the Inspect sample store, and `runner.rows_from_log`
copies it into each result row with `retrieved_ids` and `retrieval_latency_s`.

| Field | Content | Atlas source |
|---|---|---|
| `mode`, `backend` | `none/keyword/vector/graph/expert`; `none/mock/atlas` | client |
| `question` | full question | client |
| `search_query` | text sent (`null` for none and expert) | client |
| `k` | evidence items requested | config `retrieval.k` |
| `items[]` | `RetrievedItem`: `id` (`collection/chunk_id`), `kind` (`document`/`figure`), `title`, `text`, `rank`, `score`, `scores {hybrid, lexical, vector}`, `metadata` (`citations`, `node_local_id`, `locator`, …) | `SearchHit` |
| `graph_nodes[]` | `{id, name, depth, role: "neighbor", text: null}` | `Neighbor` |
| `graph_edges[]` | `{source, predicate, target, direction, depth}`; `source` is the seed when the response names it, else `"seed"` | `Neighbor` |
| `params` | the request parameters (weights, limit, `graph_hops`, `tool_limit`, `collection_ids`; for expert, `expert_collection` and the requested ids) | client |
| `retrieval_method` | a label of what the mode does on this backend | client |
| `leak_flags` | ids of items, nodes and edges dropped by the per-record leakage check (§5) | runner |
| `latency_s` | wall time of the HTTP calls | client |
| `corpus_id` | `$ATLAS_CORPUS_ID`, default `atlas-graphrag` | env |
| `corpus_version` | `$ATLAS_BUILD_ID`, else `/health`'s `corpus_version` or `build_id`, else `null` | env, then `/health` (see gap below) |
| `embedding_model` | `$ATLAS_EMBEDDING_MODEL`, else `/health`, default `BAAI/bge-small-en-v1.5` | env |
| `graph_snapshot_id` | `$ATLAS_GRAPH_SNAPSHOT_ID`, else `$ATLAS_BUILD_ID`, else `/health` | env |
| `synthetic` | `true` for every mock record, and for an Atlas client once `/health` or any response says `synthetic: true` or carries `X-Repere-Synthetic` | client |
| `error` | HTTP status, "unreachable", a non-JSON response, an expert id without a collection, or ids not returned; the items are emptied, the model is not called and the row is void `retrieval_error` | client |
| derived: `retrieved_ids`, `retrieved_text_ids`, `retrieved_figure_ids` | from `items` | |

**Gap: the corpus version is not available over HTTP.** Atlas keys every build
by a 64-hex `build_id` (`graphrag.corpus_builds`, `graphrag.active_corpus`), and
the SQL function `graphrag_api.runtime_health()` already returns `build_id`,
`chunk_count` and `embedding_count`. The `/health` route discards all of it and
returns `{"status": "ok"}`. Until that changes, the operator must set
`ATLAS_BUILD_ID` by hand from the Atlas host (`SELECT build_id FROM
graphrag.active_corpus`; `runtime_data/GraphRAG/deployment_status.json` has no
`build_id` key). The runner refuses a non-synthetic KB without a corpus
version unless the experiment config sets `retrieval.allow_unversioned_kb:
true` (then `run.json` carries the warning "UNVERSIONED"), and refuses a
version different from the dataset's `atlas_snapshot.build_id` unless
`retrieval.allow_kb_mismatch: true` ("KB MISMATCH").

**Preflight.** Before any model call the runner calls `preflight()` on every
retriever: for Atlas `GET /health`, then one authenticated `POST /v1/search`
with `limit 1`. A failure stops the run with "Atlas preflight failed: ..."
(plus "check ATLAS_API_KEY" on 401/403; the key is never printed). The
knowledge-base identity in `run.json` is read from the preflighted retriever.

**Request to the Atlas maintainers.** Expose the active build identity on an
authenticated route, for example `GET /v1/version` returning `build_id`,
`embedding_model`, `chunk_count`, `embedding_count` and the loaded time. A new
route keeps `/health` free of versions, which is what `main.py`'s comment asks
for. Repère would then read it at run start, write it into the run manifest,
and check it again at run end to detect a mid-run reload.

## 4. The mock Atlas (verified)

Two pieces, both synthetic, used because the real API is not reachable from
Machine 2:

- `mock_corpus.py`: about a dozen invented documents and one figure about
  network `XX` (the FDSN code for temporary or test use), stations `SYN01` and
  `SYN03`, and sensors `SYNTH-*`, plus a typed graph (`USES_SENSOR` and
  `MENTIONS_SENSOR` follow Atlas predicate names). Every document has
  `synthetic: true` and a title marked `(synthetic)`. There is deliberately no
  record of `SYN02`, so that the abstention case can be answered only by
  abstaining. Identity: `corpus_id: repere-mock-rca-corpus`,
  `corpus_version: mock-v1-<sha12>`, `graph_snapshot_id: mock-graph-v1-<sha12>`,
  `embedding_model: mock-hashing-bow-256 (synthetic; not a learned embedding)`.
- `mock_services.py`: a stdlib HTTP server bound to 127.0.0.1 with Atlas's routes
  and response shapes (`/health`, `/v1/search`, `/v1/context`, `/v1/neighbors`,
  `/v1/chunks`). It enforces `X-API-Key` when `MOCK_ATLAS_API_KEY` is set. It
  fuses BM25 and hashed-vector ranks with the same weighted RRF (k = 60). Every
  JSON body carries `"synthetic": true`, every response has the header
  `X-Repere-Synthetic: 1`, and hits carry `metadata.synthetic: true`.

Run it with `pixi run -e rca python -m repere_suites.rca.bench.mock_services --port 18001`
and point `ATLAS_API_URL` at it to exercise `AtlasHTTPRetriever` end to end.

Where the mock server differs from Atlas:

| Behaviour | Atlas | Mock |
|---|---|---|
| lexical match | `websearch_to_tsquery` (AND) | BM25 (any term) |
| zero-score rows | can be returned (`FULL JOIN`) | dropped (`score > 0`) |
| vector | bge-small 384-d | hashed bag of words 256-d |
| `/v1/context` seeds | hit nodes only | hit ids plus entities named in the query |
| `/v1/chunks` | per collection, 422 on bad ids or more than 12 | ignores `collection_id`; 422 on more than 12 ids |
| `/health` | `{"status": "ok"}` | adds `synthetic`, `build_id` and the corpus identity |

**Labelling.** With `backend: mock` the run manifest records
`knowledge_base.synthetic: true` and the warning "SYNTHETIC knowledge base (mock
Atlas): retrieval numbers do not describe Atlas"; every row has `kg_synthetic`.
With `backend: atlas` and `ATLAS_API_URL` pointed at the *mock server*, the
preflight reads the mock's `synthetic: true` from `/health` (and the
`X-Repere-Synthetic` header on every response), so `run.json` and every record
say `synthetic: true` and carry the same warning.

## 5. Evaluation material is never indexed

Rule: the knowledge base an evaluated model retrieves from must not contain
evaluation questions, reference answers, rubrics, or outputs of earlier runs.

`retrieval.LeakageIndex` compiles the evaluation material once; a text leaks
when it:

- shares an 8-token shingle (after tokenizing and dropping stop words) with any
  evaluation question;
- contains verbatim any string reference value of 24 characters or more;
- contains an evaluation case, observation or parent id, or the markers
  `rca.result` or `rca.bench` that Repère's outputs and schemas carry;
- for the case being asked, shows a reference field name next to its value
  (`name: value`, `name = value`, a quoted JSON key), or two or more distinct
  reference values of that case. Numbers are matched in their usual renderings
  (repr, integer form, rounded to the tolerance, with thousands separators)
  but not inside identifiers, and only values of at least 3 characters count
  alone. One value alone is not a leak: a document may name the installed
  sensor. A graph id such as `sensor:SYNTH-OBS-120` is not a name-value pair.

Two checks use it:

- **Per record, every backend** (`check_record_leakage`, verified): the runner
  checks every retrieval record (items' title and text, graph node ids, names
  and labels, edge text) against all questions and the case's answer row.
  Flagged items, nodes and edges are dropped and listed in `leak_flags`, and
  the row is void `kb_leak` (the model is not called).
- **Whole corpus, mock only** (`assert_no_eval_leakage(documents, questions,
  answers)`): run at run start for `backend: mock`. For the real Atlas the
  whole build cannot be checked in advance, because Repère cannot see the
  corpus text: the API returns only the top hits of a query.

What is known about Atlas's corpus (**derived**): `discover_corpora.py` builds
the index from collections under Atlas `data/` (`COLLECTION_NAMES`: `arcada`,
`literature`, `figures`, `coszo_hub`, …). Atlas's own evaluation sets live under
`src/model_eval/datasets/` and `src/atlas_eval/datasets/`, not under `data/`.
This has not been confirmed by comparing texts. `coszo_hub` ("computational
outputs") and any notebook-derived collection are the most likely places for
leaked answers.

Proposal (**planned**; needs Atlas maintainers):

1. **Export option.** For each build, Atlas publishes, to authorized users only,
   a file of `(collection_id, chunk_id, sha256(text), text)` for the active
   build, named by `build_id`. Repère downloads it into
   `$REPERE_EVAL_DATA_DIR/atlas/<build_id>/` (never into git), runs
   `assert_no_eval_leakage` against the private question set, and records the
   result and the export hash in the run manifest.
2. **Server-side option** (if the text cannot leave the host). A SQL function or
   script on the Atlas host takes a list of question shingle hashes and reference
   string hashes, and returns the ids of matching chunks. Repère sends hashes,
   never the questions themselves. Shingle hashes could be inverted for short
   texts, so this still has to stay inside the lab.
3. Either way, a run against Atlas without a passing whole-build check should be
   marked `leakage_check: not_run` in the manifest and excluded from reported
   tables (not implemented; the per-record check above runs regardless).

Held-out RCA cases follow `docs/holdout_policy.md`: they live only in
`$REPERE_EVAL_DATA_DIR` (default `data/private/`, gitignored; on Machine 2,
`/fd3/repere_eval`) and must never be sent to Atlas for indexing.

## 6. Mapping onto Atlas `model_eval.EvidencePackage`

Atlas's Model Lab (`src/model_eval/schemas.py`) freezes retrieval into an
immutable `EvidencePackage` so that answer models can be compared on identical
evidence:

```
EvidencePackage(package_id, corpus_version, graph_version, query,
                items: tuple[EvidenceItem], graph_entities: tuple[str],
                graph_edges: tuple[str], retrieval_trace: dict)
EvidenceItem(stable_id, kind, text, source_url, locator, score, metadata)
```

`model_eval/runner.py` treats `kind == "chunk"` and `kind == "figure"`
separately when it writes `retrieved_chunk_ids` / `retrieved_figure_ids`.

No converter exists in Repère yet (**planned**). The intended mapping:

| `EvidencePackage` | From `RetrievalRecord` |
|---|---|
| `package_id` | sha256 of the canonical JSON of the record without `latency_s` (proposed) |
| `corpus_version` | `corpus_version` (must not be `null`) |
| `graph_version` | `graph_snapshot_id` |
| `query` | `search_query` (or `question` for expert mode) |
| `items[].stable_id` | `items[].id` with the `collection/` prefix (Atlas ids are only unique within a collection) |
| `items[].kind` | `document` → `chunk`; `figure` → `figure` |
| `items[].text` | `items[].text` |
| `items[].source_url` | `items[].metadata.citations[0].url` |
| `items[].locator` | `items[].metadata.locator` |
| `items[].score` | `items[].score` (`0.0` when `null`, as in expert mode) |
| `items[].metadata` | rest of `metadata`, plus `rank` and `scores` |
| `graph_entities` | `graph_nodes[].id` |
| `graph_edges` | `"{source} {predicate} {target}"` strings (source is `seed` today, see §2) |
| `retrieval_trace` | `mode`, `backend`, `k`, `latency_s`, `embedding_model`, `corpus_id`, `synthetic`, `error`, the request bodies |

With this mapping an E1-E4 record can be fed to Atlas's
`run_frozen_answer_eval`, and Atlas packages can be replayed in Repère's E4
(expert) condition by listing their `stable_id`s.

## 7. Licence and data handling (verified)

Atlas is under the "RCA Atlas Proprietary License" (`LICENSE` in the Atlas
repository): use is limited to authorized project work, and redistribution is
not permitted. Third-party material inside Atlas keeps its own terms
(`THIRD_PARTY_NOTICES.md`). Consequences for Repère:

- No Atlas row, chunk text, retrieved item or Atlas evaluation question is
  committed to Repère or placed under `src/`. `tests/test_no_holdout_in_repo.py`
  and `docs/holdout_policy.md` already enforce this for held-out data.
- Atlas evaluation datasets are pulled, not copied, as
  `src/repere_suites/atlas` does: `pins.yaml` names a commit and the SHA-256 and
  row count of each file; `fetch_atlas()` downloads into
  `$REPERE_EVAL_DATA_DIR/atlas/<commit>/` and refuses a hash mismatch. Only
  hashes and counts are in git. The current pin (`e8d828d`) is on Atlas's
  unmerged `rca-atlas-eval-suite` branch. `pins.yaml` names the repository
  `coszo-hub/RCA-Atlas`; the local clone's remote is `coszo-hub/Atlas`.
  GitHub redirects renamed repositories, but the name should be updated when
  the pin moves.
- Run outputs against the real Atlas contain retrieved text (in the Inspect log,
  `prompt_text`, and the `retrieval` column). They are Atlas material: keep them
  in `$REPERE_EVAL_DATA_DIR` or another private location, and publish only
  aggregates and ids.
- `ATLAS_API_KEY` lives in `.env` (gitignored) or the environment. The client
  sends it only as `X-API-Key` and never writes it to the record; `endpoints.yaml`
  stores only the variable names.

## 8. Gemma: OOI LLM relay or Machine 1

`endpoints.yaml` has a `remote_gemma` entry (`REMOTE_GEMMA_BASE_URL`,
`REMOTE_GEMMA_MODEL_ID`, `REMOTE_GEMMA_API_KEY`, `REMOTE_GEMMA_REVISION`). It is
not configured; no Gemma run has been made.

The Atlas OOI LLM relay (`src/ooi_llm_relay/relay.py`, verified by reading) is
built for the Atlas web Worker, not for evaluation:

| Property | OOI relay | Needed for the RCA conditions |
|---|---|---|
| reachability | only through a Cloudflare Workers VPC binding to a named tunnel; no public address | an address Repère can call |
| messages | plain-text `{role, content: string}` only | image parts (figure cases), tool calls (E5) |
| tools | stripped | needed for E5 |
| `max_tokens` | capped at 6000 | pilot uses 8192 |
| seed, top_p | dropped | set and recorded |
| thinking | forced off | recorded per row; off in the pilot |
| model | fixed alias (Gemma 4 26B-A4B), no revision | exact model id and revision |
| concurrency, timeout | 3 at a time, 429 when busy; 50 s upstream timeout | many samples with long outputs |
| hardware | a GPU shared with JupyterHub users | stable latency for timing metrics |

Conclusion: the relay is not usable for Repère-RCA runs as it is. Gemma should
be served on Machine 1 (or Machine 2) by vLLM, with an OpenAI-compatible `/v1`,
and probed with `probe.py` the way the local Qwen3.6-27B endpoint was.

## 9. What Machine 1 must provide

For the Atlas backend:

1. The Atlas Graph-RAG API on a loopback port (deployed: 18000), reachable from
   Machine 2 through an SSH tunnel (no new public port).
2. An API key issued to Repère, its SHA-256 added to `GRAPHRAG_API_KEY_SHA256`,
   delivered out of band and stored only in Machine 2's `.env`.
3. The active `build_id`, embedding model id and chunk count for each run, until
   Atlas exposes them over HTTP (§3); the runner refuses a run without a
   corpus version unless explicitly allowed.
4. A whole-build leakage check: either the per-build corpus export or the
   server-side check (§5). (Each retrieved record is already checked.)
5. A note when the active build changes, so that runs are not compared across
   builds by accident.
6. Optionally, drop zero-score rows in `hybrid_search` when a weight is 0, or a
   flag to do so (§2, item 1).

For a Gemma endpoint on Machine 1:

7. An OpenAI-compatible `/v1/chat/completions` (vLLM recommended) reachable
   through the same tunnel, with tool calling (`--enable-auto-tool-choice` and a
   matching parser) and image input.
8. The exact Hugging Face model id and revision, dtype or quantization, vLLM
   version, `max_model_len` (at least 16k; 32k preferred), and the GPU model.
9. Support for `seed`, `temperature 0`, `max_tokens` ≥ 8192, and the
   `enable_thinking` chat-template switch; `usage` on every response.
10. A run of `probe.py` against it (basic, structured output, tool round trip,
    image, context length, usage), saved with the run.

## 10. Status summary

| Item | Status |
|---|---|
| Atlas routes, request and response fields, auth, ports, fusion | verified by reading Atlas main `fc83040` |
| `AtlasHTTPRetriever` against the HTTP mock (keyword, vector, graph, expert with `collection/id`) | verified on Machine 2 |
| `AtlasHTTPRetriever` against the real Atlas | verified on Machine 2 with the snapshot (§12): keyword, vector, graph, expert |
| Keyword-mode vector filler, AND semantics of `websearch_to_tsquery` | verified with the snapshot (§12); not corrected yet |
| Corpus version over HTTP | missing in Atlas; request in §3 |
| Leakage check for the real Atlas | per record: implemented (every backend); whole build: not possible yet, proposal in §5 |
| `RetrievalRecord` → `EvidencePackage` converter | planned |
| Synthetic flag when the HTTP mock is used as `backend: atlas` | fixed: read from `/health`, response bodies and the `X-Repere-Synthetic` header |
| Preflight (health + authenticated search) before a run | implemented |
| Gemma endpoint | not configured; relay unsuitable (§8) |

## 11. Status on 2026-12-21 and next steps

Read from Atlas main `fc83040` (2026-12-18) on GitHub; nothing was run against a
live Atlas.

**What changed on the Atlas side.**

- `coszo-hub/RCA-Atlas` now redirects to `coszo-hub/Atlas`. Main is 178 commits
  ahead of the branch Repère pins (`rca-atlas-eval-suite`, `e8d828d`) and 4
  behind it. `src/atlas_eval/datasets/` exists only on that branch. The two
  `model_eval` files are on main with the same SHA-256 as pinned
  (`rca_eval_v1.jsonl` 60 rows, `rca_eval_v1_gold.jsonl` 60 rows).
- Atlas now separates development questions from held-out ones by entity
  (sensor, site).
- **All 60 `rca_eval_v1` questions are among Atlas's development questions**, so
  Atlas has developed against them: a Repère score on `rca_eval_v1` is a
  development score, not a test score.
- The held-out set needs a private location before Repère can use it as a test
  set; this was raised with the Atlas team directly.

**Plan.**

| Step | Who | What |
|---|---|---|
| 1 | Maleen | Keep the held-out set in a private location (repository or Hub dataset). |
| 2 | Maleen | Tag a commit on Atlas main for evaluation, so Repère pins a tag on main instead of an unmerged branch. |
| 3 | Repère | Re-pin `src/repere_suites/atlas/pins.yaml` to that tag: `rca_eval_v1` (marked development), Atlas's development questions (development), and the held-out set from its private location (test). |
| 4 | Repère | Converter from Atlas question rows to `rca.bench` rows, keeping `split`, `type` and the entity used for the split. Deterministic scorers for the gold kinds that are patterns or computed values (`paper_title_regex`, `relevant_chunk_regex`, `paper_facts`, `computed_from_sources`); `reference_answer` needs a rubric or a judge, scored separately. |
| 5 | Maleen | API access for Machine 2 (§9 items 1-5): SSH tunnel, a Repère key, the active build id, and confirmation that evaluation questions are not in collections that get indexed. |
| 6 | Repère | Leakage check of retrieved text against the held-out questions (already implemented per record, §5), then the E0-E5 runs on the open models already served on Machine 2. The Gemma 4 variant Atlas uses (26B-A4B) can be added to `open_models.yaml`, so the OOI relay (§8) is not needed. |

## 12. The Atlas snapshot on Machine 2 (2026-12-30)

Atlas publishes a complete copy of what Ask Atlas searches as a private release,
[`atlas-snapshot-20261229`](https://github.com/coszo-hub/Atlas/releases/tag/atlas-snapshot-20261229):
the loaded database, the passage index, the models and the service.
`src/repere_suites/atlas/snapshot.py` runs it on Machine 2.

```sh
pixi run -e rca atlas-fetch   # once: 3 GB, checked against pins.yaml, 5 GB more unpacked
pixi run -e rca atlas-start   # about 5 s; the harness then finds it by itself
pixi run -e rca atlas-check   # Atlas's 85 reference searches
pixi run -e rca atlas-stop
```

An experiment uses it with `retrieval.backend: atlas`. No tunnel is needed, and no
key from Atlas: `atlas-start` makes a key that is valid for this copy only. This
settles items 1-3 and 5 of §9 for the snapshot, and an evaluation no longer sends
its repeated questions to the Atlas server.

**Why not Docker.** The release's `restore.sh` needs a running Docker service, which
Machine 2 does not have. The two images are unpacked and run under bubblewrap as
ordinary processes: the database on a private socket, the service on 127.0.0.1.

**Checked on 2026-12-30.**

- 85 of 85 reference searches give the recorded results in the same order.
- `AtlasHTTPRetriever` works in all four modes, about 0.2 s per search; a wrong key
  is refused at preflight. Records carry the build id `abc9e696…`.
- §2 item 1 is confirmed: of four test questions in keyword mode, one got five hits
  without any keyword match and another got four of five. Until this is corrected,
  condition E1 (keyword) partly measures vector search.
- Ask Atlas itself searches with `/v1/ranked` and `/v1/best-passages`, which no
  Repère condition calls yet.

**Limits.** The snapshot is the search service only: Ask Atlas also reads live
instrument status and the data gap matrix. According to its release notes it holds
none of Atlas's 5,150 benchmark questions or long reference answers, apart from
five ordinary short phrases; the per-record check of §5 still applies. It contains
the full text of papers that belong to others: it stays in
`$REPERE_EVAL_DATA_DIR/external`, is readable by one user, and is not passed on.
