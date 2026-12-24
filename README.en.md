# mini-rag

[![CI](https://github.com/cedaniel200/mini-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/cedaniel200/mini-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-261230?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Español](README.md)

A small, readable RAG: answers questions about one or more documents
(Markdown, plain text or PDF) using only those documents.

## What it does

It takes a question, finds the most similar sections of the documents and asks
the model for an answer built from them. If the answer is not in the documents,
it says so.

## How it works

1. **Extract and chunk**: each format is extracted into blocks (`##` sections,
   paragraphs or pages) and a chunker turns them into chunks; by default it
   splits blocks longer than 1800 characters with 180 characters of overlap.
2. **Embed**: each chunk becomes a vector and is stored on disk.
3. **Answer**: the question is embedded, the closest chunks are retrieved and
   the model answers with them as the only source.

Ingestion runs when any document, the embedding model or the chunker
configuration changes. Queries load the stored index and do not embed the
documents again.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible API key (by default, from [NVIDIA Build](https://build.nvidia.com))

## Getting started

```bash
git clone https://github.com/cedaniel200/mini-rag.git
cd mini-rag
uv sync --all-extras
cp .env.example .env      # fill in MINI_RAG_API_KEY
uv run mini-rag-ingest
```

`.env` is not committed: it holds the key. `.env.example` is, and documents the
available variables.

## Providers

Models are configured per capability and per provider. Registered providers:

- **`nvidia`**: OpenAI-compatible; chat and embeddings (default profile).
- **`gemini`**: OpenAI-compatible; chat and embeddings.
- **`anthropic`**: native; chat only (no embeddings).

Default models:

| Provider | Chat | Embeddings |
|---|---|---|
| `nvidia` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `nvidia/nemotron-3.5-embed-8b` |
| `gemini` | `gemini-3.8-flash` | `gemini-embedding-2-preview` |
| `anthropic` | `claude-sonnet-5-5` | — (no embeddings) |

They are overridden with `MINI_RAG_CHAT_MODEL` and `MINI_RAG_EMBEDDING_MODEL`.

To get started you only need `MINI_RAG_API_KEY`: the default profile is `nvidia`
(base URL and models come from it). If either side uses another provider or
key, override it:

- **Chat**: `MINI_RAG_CHAT_PROVIDER`, `MINI_RAG_CHAT_API_KEY`,
  `MINI_RAG_CHAT_MODEL` and `MINI_RAG_CHAT_BASE_URL`.
- **Embeddings**: `MINI_RAG_EMBEDDING_PROVIDER`,
  `MINI_RAG_EMBEDDING_API_KEY`, `MINI_RAG_EMBEDDING_MODEL`,
  `MINI_RAG_EMBEDDING_BASE_URL` and `MINI_RAG_EMBEDDING_METRIC`.

The profile only provides the defaults: these variables override them.

Example with Gemini (OpenAI-compatible, chat and embeddings):

```bash
MINI_RAG_CHAT_PROVIDER=gemini
MINI_RAG_CHAT_API_KEY=...
MINI_RAG_CHAT_MODEL=gemini-3.8-flash
MINI_RAG_EMBEDDING_PROVIDER=gemini
MINI_RAG_EMBEDDING_API_KEY=...
MINI_RAG_EMBEDDING_MODEL=gemini-embedding-2-preview
```

Example with Anthropic for chat and NVIDIA for embeddings (Anthropic does not
offer embeddings):

```bash
MINI_RAG_CHAT_PROVIDER=anthropic
MINI_RAG_CHAT_API_KEY=...
MINI_RAG_CHAT_MODEL=claude-sonnet-5-5
MINI_RAG_EMBEDDING_PROVIDER=nvidia
MINI_RAG_EMBEDDING_API_KEY=...
```

### Retries, timeout and batches

Provider requests retry with exponential backoff and jitter on `408`, `429`,
`500`, `502`, `503` and `504`, and on network errors; other `4xx` responses
(`400`, `401`, `403`, `404`, `422`…) are not retried. A numeric `Retry-After`
response header is respected (up to 60 s). In streaming only opening before the
first token is retried, never mid-stream. Documents are sent to embeddings in
batches.

Variables (defaults in parentheses):

- `MINI_RAG_PROVIDER_TIMEOUT` (60.0): per-request timeout, in seconds.
- `MINI_RAG_PROVIDER_MAX_RETRIES` (2): retries; `0` disables them.
- `MINI_RAG_PROVIDER_BACKOFF` (0.5): backoff base, in seconds; `0` waits nothing.
- `MINI_RAG_EMBEDDING_BATCH_SIZE` (64): texts per embeddings request.

### Adding a provider

Each provider lives in its own module under `infrastructure/outbound/providers/`.
Adding one is creating its module and adding its entry in `registry.py`; removing
it is deleting both. If it needs its own environment variables (region,
deployment…), it reads and validates them in its own module. A provider may
offer a single capability (chat or embeddings).

- **OpenAI-compatible**: only profile(s) (`CHAT_PROFILE` and/or
  `EMBEDDING_PROFILE`) and `build_chat`/`build_embedder` reusing
  `openai_compatible.py` (like `nvidia.py` or `gemini.py`).
- **Own API (not OpenAI-compatible)**: profile(s) + an **adapter** implementing
  `LanguageModel` and/or `Embedder` (like `anthropic.py`).

If you remove the default provider, change `DEFAULT_PROVIDER` in
`providers/config.py`.

## Vector store

The default vector store is **numpy**: it stores `matrix.npy` and `chunks.json` under
`MINI_RAG_INDEX_DIR` (default `index/`), with no external services. The manifest
lives separately under `MINI_RAG_MANIFEST_DIR` (default `index/`).

To use **Qdrant**:

```bash
uv sync --extra qdrant      # already included by `uv sync --all-extras`
```

```bash
MINI_RAG_VECTOR_STORE=qdrant
# Local mode (no server):
MINI_RAG_QDRANT_PATH=qdrant-data
# Or server:
# MINI_RAG_QDRANT_URL=http://localhost:6333
# MINI_RAG_QDRANT_API_KEY=
MINI_RAG_QDRANT_COLLECTION=mini_rag
# MINI_RAG_QDRANT_BATCH_SIZE=256
# MINI_RAG_QDRANT_MAX_RETRIES=3
# MINI_RAG_QDRANT_TIMEOUT=5
# MINI_RAG_QDRANT_HNSW_M=16
# MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT=100
```

The logical collection name is an **alias** pointing to a versioned physical
collection (`<collection>__<id>`). Each `replace` creates the new collection
with the configured HNSW index (`MINI_RAG_QDRANT_HNSW_M`, default `16`, and
`MINI_RAG_QDRANT_HNSW_EF_CONSTRUCT`, default `100`), uploads points in batches
of `MINI_RAG_QDRANT_BATCH_SIZE` (default `256`) with up to
`MINI_RAG_QDRANT_MAX_RETRIES` retries (default `3`) on transient errors and
waits for server confirmation, atomically switches the alias with
`update_collection_aliases`, and then removes old collections. The connection
uses `MINI_RAG_QDRANT_TIMEOUT` seconds (default `5`) in both server and local
mode. An empty `replace` deletes the alias and all associated collections and
searches return `[]`. Searches call `query_points` directly on the alias,
without `collection_exists` or `get_collection`. If a real collection with the
logical name exists (installations predating aliases), it is migrated on the
next `replace` by removing it just before creating the alias. In local mode,
index operations are serialized by a single-process lock so the client can be
shared between threads.

### Similarity metric

`MINI_RAG_EMBEDDING_METRIC` (default `cosine`) chooses the metric used to
compare vectors; for now `cosine` is the only supported value. The same variable
feeds the manifest's embedding identity and every index configuration, and
changing it invalidates the manifest and requires re-ingestion.

The `score` contract for retrieved chunks and citations is "higher is better".
With `cosine` it is cosine similarity. The scale depends on the metric, and
scores are not comparable across metrics.

To add another metric, extend `SimilarityMetric` in the domain and map it in
each index adapter in use: in Qdrant to `Distance`, in PostgreSQL to its HNSW
opclass, operator and score expression, and in NumPy to the search calculation.
The application, HTTP and ingestion do not change.

To use **PostgreSQL with `pgvector`**:

```bash
uv sync --extra postgres
```

```bash
MINI_RAG_VECTOR_STORE=postgres
MINI_RAG_POSTGRES_URL=postgresql://mini_rag:mini_rag@localhost:5432/mini_rag
# MINI_RAG_POSTGRES_TABLE=mini_rag_chunks
# MINI_RAG_POSTGRES_POOL_MIN_SIZE=1
# MINI_RAG_POSTGRES_POOL_MAX_SIZE=10
# MINI_RAG_POSTGRES_HNSW_M=16
# MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION=64
# MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS=5000
```

It needs the `vector` extension in the database: the adapter runs
`CREATE EXTENSION IF NOT EXISTS vector`. `replace` serializes concurrent
ingestions with a PostgreSQL session advisory lock and works in separate
phases: it loads the staging table `<table>__new` with `COPY` in its own
transaction, builds its HNSW index in another, and performs a short swap in a
third transaction that replaces the table and renames the index. The swap sets
`lock_timeout` from `MINI_RAG_POSTGRES_LOCK_TIMEOUT_MS` (default `5000`; `0`
disables it); if any phase before the swap fails or the timeout expires, the
staging table is cleaned up and the current table remains intact. The HNSW index
uses `vector` with `vector_cosine_ops` up to 2000 dimensions and an expression
`halfvec` index with `halfvec_cosine_ops` up to 4000, with searches using the
same expression; above 4000 dimensions pgvector cannot build an ANN index, a
warning is logged to `mini_rag.postgres`, and exact search is used. Its build
parameters are `MINI_RAG_POSTGRES_HNSW_M` (default `16`, range `2–100`) and
`MINI_RAG_POSTGRES_HNSW_EF_CONSTRUCTION` (default `64`, range `4–1000` and
`>= 2 * m`). An empty `replace` drops the table and any staging table. It uses
a connection pool (`psycopg_pool`) with `MINI_RAG_POSTGRES_POOL_MIN_SIZE`
(default `1`) and `MINI_RAG_POSTGRES_POOL_MAX_SIZE` (default `10`).

All three implement the `ChunkIndex` port (`replace` and `search`) and each lives
in its own module (`numpy_index.py`, `qdrant_index.py`, `postgres_index.py`) with
its config and adapter; `registry.py` imports them lazily. The manifest
(`MINI_RAG_MANIFEST_DIR/manifest.json`) records the vector store in
`ingestion_pipeline`: switching stores requires re-ingesting.

To add another one (for example Milvus): create a module under
`infrastructure/outbound/index/` exposing `config_from_env()` and `create_index(config)`
with its config and adapter, add its entry to
`infrastructure/outbound/index/registry.py`, and add it to the contract tests
(`tests/infrastructure/test_chunk_index_contract.py`). To remove a store, delete
its module and its registry entry. The domain and use cases do not change.

## Ingestion

The index is built by the `mini-rag-ingest` process (or
`python -m mini_rag.infrastructure.inbound.ingestion`):

```bash
uv run mini-rag-ingest
```

The CLI and the HTTP endpoint only query the stored index: they do not ingest.
Re-run ingestion when the documents, the embedding model or configuration, or the
chunker change. The CLI detects a stale index and asks for re-ingestion; the HTTP
endpoint checks freshness on every request and responds `409` if the index does
not match, telling the user to run `mini-rag-ingest`.

### Changing the documents

1. Replace or add files. `MINI_RAG_DOCUMENT` accepts one path, several separated
   by commas, or a folder with top-level `.md`, `.txt` and `.pdf` files (files
   directly inside the folder only; no subfolders), sorted by name. Example:
   `MINI_RAG_DOCUMENT=doc1.md,doc2.txt,doc3.pdf,doc4.md`. Documents cannot share
   a name.
2. If the paths change, update `MINI_RAG_DOCUMENT` in `.env`.
3. Run `uv run mini-rag-ingest`.

The `mini-rag ask` CLI fails until ingestion runs: the stored index belongs to
other documents or to another embedding model.

### Embedding cache

Ingestion stores chunk vectors in a persistent SQLite cache at
`<MINI_RAG_MANIFEST_DIR>/embedding-cache.sqlite3` (default
`index/embedding-cache.sqlite3`). It is configured with
`MINI_RAG_EMBEDDING_CACHE` (file path, or `off` to disable it). Each vector's
key combines the embedding identity (provider, model, modalities, input schema
and metric) with the content of the input, without its location: changing the
model or metric changes the keys and invalidates the cache on its own. The cache
is read and written in batches: unchanged chunks are reused and only new or
changed chunks are embedded. It does not avoid the index `replace`: reindexing
still runs, but cached vectors are not requested from the provider again. If
the cache fails, ingestion proceeds with the real embedder and logs a warning to
`mini_rag.cache`; queries are never cached. To clear it, just delete the file.

## Usage

The already ingested index is queried in two ways: the **CLI** and the **HTTP endpoint**.

### CLI

```bash
uv run mini-rag ask "How much water does honey contain?"
```

```text
Hello. According to the document, honey contains around 18 % water. Goodbye.

Sections consulted: Composición
```

![Terminal example](docs/demo.svg)

If there is no index or the document changed since the last ingestion, `ask`
detects it and asks for `ingest` before answering.

To see the answer in fragments as it is generated:

```bash
uv run mini-rag ask --stream "How much water does honey contain?"
```

In `--stream` mode the text is printed as it arrives and Markdown is stripped
incrementally (same rules as the normal mode); the consulted sections are shown
at the end.

By default the CLI strips Markdown so the output reads in any terminal. If your
viewer renders it (or you want raw Markdown):

```bash
uv run mini-rag ask --markdown "How much water does honey contain?"
```

`--markdown` also applies with `--stream` (the fragments are printed as is).

### HTTP

The HTTP endpoint is optional and separate from the CLI:

```bash
uv sync --extra http       # already included by `uv sync --all-extras`
uv run mini-rag-http       # or: uv run python -m mini_rag.infrastructure.inbound.http
```

Variables: `MINI_RAG_HTTP_HOST` (default `127.0.0.1`),
`MINI_RAG_HTTP_PORT` (default `8000`), `MINI_RAG_HTTP_AUTH` (default
`required`) and `MINI_RAG_HTTP_API_KEY` (one or more comma-separated keys).
Except `/chat` (SSE), responses are UTF-8 JSON. It serves the already ingested
index (ingestion is the separate `mini-rag-ingest` process, not an endpoint).

Bearer authentication is required by default on `/ask` and `/chat`: without an
`Authorization: Bearer <key>` header or with a wrong key they respond `401`
with `WWW-Authenticate: Bearer`. `MINI_RAG_HTTP_API_KEY` accepts several
comma-separated keys to rotate them without restarting the service. For local
development you can disable it with `MINI_RAG_HTTP_AUTH=off`. The `/health` and
`/ready` probes are public.

Keys are validated through the `ApiKeyVerifier` port (`domain/ports.py`); the
default `EnvApiKeys` adapter lives in `infrastructure/outbound/auth/` and reads
`MINI_RAG_HTTP_API_KEY`. To use another source (Postgres, Vault, etc.),
implement the port in an outbound adapter and change
`build_api_key_verifier()` in `wiring.py`, without touching HTTP.

Every response includes `X-Request-ID` (a valid incoming ID is preserved,
otherwise one is generated) and every request logs a JSON line with `event`,
`request_id`, `method`, `path`, `status` and `duration_ms`, without body, query,
headers or keys. The level is controlled by `MINI_RAG_LOG_LEVEL` (default
`INFO`).

The service is built once on startup (index, embedder, model and PostgreSQL
pool) and closed on shutdown. It checks index freshness on every request and
responds `409` if it does not match the current documents, model or pipeline,
telling the user to run `mini-rag-ingest`; re-ingesting does not require
restarting the server. Invalid configuration prevents startup.

If the provider fails while answering a question, `/ask` and `/chat`
preparation respond `502` with `{"detail": "fallo del proveedor"}`; on timeout,
`504` with `{"detail": "tiempo de espera agotado del proveedor"}`. The detail is
generic and does not include the provider's internal error. If the failure
happens with the `/chat` stream already open, it remains an `event: error`.

#### `POST /ask`

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $MINI_RAG_HTTP_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question": "How much water does honey contain?"}'
```

Response (`200`, `application/json`):

```json
{
  "answer": "Hello. According to the document, honey contains 18 % water. Goodbye.",
  "citations": [
    {
      "id": "46191f363bed71b9",
      "source": "documento.md",
      "section": "Composición",
      "text": "La miel contiene un 18 % de agua.",
      "page": null,
      "media": [],
      "score": 0.632906
    }
  ]
}
```

- `page` is `null` except in PDF (page number); `media` is a list of
  `{"kind", "mime_type", "digest", "name"}`.
- `score` follows the "higher is better" contract and, with the default
  `cosine` metric, is cosine similarity rounded to 6 decimals.
- Empty question (`""`): `422` (validation); whitespace only: `400` with
  `{"detail": "la pregunta no puede estar vacía"}` (message in Spanish).
- Missing authorization or wrong key: `401` with `WWW-Authenticate: Bearer` and
  `{"detail": "no autorizado"}`.
- Stale index: `409` with
  `{"detail": "<reason>. Ejecuta `mini-rag-ingest`."}`.

#### `POST /chat`

Same body as `/ask`; responds with SSE (`text/event-stream`):

```bash
curl -N -s -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $MINI_RAG_HTTP_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question": "How much water does honey contain?"}'
```

```text
event: citations
data: [{"id": "46191f363bed71b9", "source": "documento.md", "section": "Composición", "text": "La miel contiene un 18 % de agua.", "page": null, "media": [], "score": 0.632906}]

event: token
data: {"text": "Hello. "}

event: token
data: {"text": "According to the document, honey contains 18 % water. "}

event: token
data: {"text": "Goodbye."}

event: done
data: {}
```

- `citations` arrives before the tokens; each `event: token` is a fragment
  (`{"text": "..."}`).
- If the model fails with the stream already open: `event: error` with
  `{"detail": "..."}` and no `event: done`.
- Empty or whitespace-only question: same `422`/`400` as `/ask`.
- Missing authorization or wrong key: same `401` as `/ask`.
- Stale index: same `409` JSON as `/ask` before opening the SSE stream (not an
  SSE event).

#### `GET /health`

Liveness: responds `200` while the process is alive, even if the index is not
ready. It is public and does not require authorization.

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

#### `GET /ready`

Readiness: public and does not require authorization. It checks that the index
responds (`ping` to the dependency) and is fresh with respect to the current
documents, model and pipeline.

```bash
curl -s http://127.0.0.1:8000/ready
```

```json
{"status":"ready"}
```

- Ready: `200` with `{"status": "ready"}`.
- Stale index: `503` with `{"status": "not_ready", "detail": "<reason>"}`.
- Dependency unavailable: `503` with
  `{"status": "not_ready", "detail": "dependencia no disponible"}` (without
  exposing the internal error).

## QA (internal)

The QA layer (`mini_rag.qa`) has two internal commands for the evaluation
pipeline —the eval that runs in CI— and for inspecting the index. They are **not
part of the published package**: they live in the source tree, run with
`python -m`, and are not the interface for a user.

```bash
uv run python -m mini_rag.qa.trace "How much water does honey contain?"
uv run python -m mini_rag.qa.retrieve "How much water does honey contain?"
```

`trace` returns the answer, the model and the citations; `retrieve` returns only
the chunks, without calling the chat model.

`trace` output:

```json
{
  "schema": 2,
  "question": "How much water does honey contain?",
  "answer": "Hello. According to the document…",
  "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
  "citations": [
    {
      "id": "46191f363bed71b9",
      "source": "documento.md",
      "section": "Composición",
      "page": null,
      "text": "…",
      "media": [],
      "score": 0.632906
    }
  ]
}
```

- `schema` versions the contract: a shape change does not silently break the eval.
- `score` is cosine similarity (higher is better; not comparable across
  metrics), not a percentage.
- Errors go to `stderr` and the exit code is `1`.
- Traces are stored by redirecting to `traces/`, which is not committed.

`retrieve` returns the same object without `answer` or `model`.

The published **wheel** (the installable `.whl` package published to install the
product) excludes `mini_rag.qa`: whoever installs the product does not get these
commands.

## Layout

```text
src/mini_rag/
├── domain/                    # models and ports, no dependencies
├── application/               # use cases: ingestion, retrieval and query
├── infrastructure/
│   ├── inbound/               # inbound adapters
│   │   ├── cli/               # `mini-rag` (ask)
│   │   ├── http/              # `mini-rag-http` (FastAPI)
│   │   └── ingestion/         # `mini-rag-ingest`
│   ├── outbound/              # outbound adapters
│   │   ├── document/          # extractors, parsers, chunkers
│   │   ├── cache/             # persistent embedding cache
│   │   ├── index/             # NumPy, Qdrant, PostgreSQL and manifest
│   │   └── providers/         # model profiles and clients
│   ├── presentation/          # shared presentation utility (Markdown)
│   ├── settings.py            # application settings
│   └── wiring.py              # composition root
└── qa/                        # internal commands: trace and retrieval
docs/                          # terminal example for the README
scripts/                       # prepares the practice branch
documento.md                   # sample document
index/                         # generated by `ingest`; not committed
traces/                        # traces from the internal surface; not committed
```

### Architecture

Dependencies point inward:

- **`domain/`**: models and ports; only depends on the standard library.
- **`application/`**: use cases; depends only on `domain`.
- **`infrastructure/outbound/`**: implements ports (documents, indexes, providers); depends on `domain`.
- **`infrastructure/inbound/`**: entry points (`cli`, `http`, `ingestion`); calls `application` and `wiring`, and does not import `outbound` directly.
- **`infrastructure/presentation/`**: shared pure utilities; no external dependencies.
- **`infrastructure/wiring.py`**: the only composition root connecting inbound and outbound.
- **`qa/`**: internal inspection surface, outside the wheel.

The layer contracts live in `[tool.importlinter]` (`pyproject.toml`) and
`tests/architecture/test_layers.py` runs them inside `pytest` (you can also run
`uv run lint-imports`). `inbound` and `outbound` do not import each other
directly; `wiring.py` is the only bridge.

### Removing adapters

Ingestion (`infrastructure/inbound/ingestion/`, `mini-rag-ingest` script), the
query CLI (`infrastructure/inbound/cli/`, `mini-rag` script) and HTTP
(`infrastructure/inbound/http/`, `mini-rag-http` script) are separate
inbound adapters: all call the same use cases and `wiring.py`. To remove one:

- **Remove HTTP**: delete `src/mini_rag/infrastructure/inbound/http/`, the `http` extra, the
  `mini-rag-http` script and `tests/http/`.
- **Remove CLI**: delete `src/mini_rag/infrastructure/inbound/cli/`, the `mini-rag` script and their
  tests; the endpoint keeps working and `mini-rag-ingest` still indexes.
- **Remove ingestion**: delete `src/mini_rag/infrastructure/inbound/ingestion/`, the `mini-rag-ingest`
  script and its tests.

When removing any of them (or an outbound adapter: provider or vector store),
also remove its entry from `[tool.importlinter]` in `pyproject.toml` and run
`uv run pytest` (or `uv run lint-imports`).

`mini_rag.qa` is a shared internal surface (it depends on neither CLI nor HTTP);
it can be kept or removed separately in a fork.

## Decisions

- **Interchangeable vector store**: `ChunkIndex` (`replace`/`search`) has three
  implementations: `NumpyIndex` (default, no services), `QdrantIndex` and
  `PostgresIndex` with `pgvector` (optional). Each lives with its config and
  adapter in its own module and is registered in `outbound/index/registry.py` with lazy
  imports. `MINI_RAG_VECTOR_STORE` selects the store and it is recorded in
  `ingestion_pipeline`; switching it requires re-ingesting. Adding another one
  (e.g. Milvus) is a new module + a registry entry; removing one is deleting the
  module and the entry. Contract tests run against all of them.
- **CLI, HTTP and ingestion separated**: all are inbound adapters over the same
  use cases; ingestion is a separate batch process (`mini-rag-ingest`) and
  `mini_rag.qa` is internal and shared. Each can be removed without touching the
  core.
- **Shared presentation utilities**: `infrastructure/presentation/markdown.py` holds Markdown
  cleanup (whole text and incremental stream), reusable by any inbound adapter.
- **Pluggable provider per profile and capability**: chat and embeddings are
  configured separately (provider, key, URL and model). Each provider lives with
  its profiles and adapter in its module
  (`infrastructure/outbound/providers/nvidia.py`) and is registered in `registry.py` with
  lazy imports; adding one is a module and an entry, removing it is deleting
  both. OpenAI-compatible providers reuse `openai_compatible.py`; one with its
  own API implements its adapter.
- **Ports and adapters**: the use case knows neither the provider nor the
  model. Switching model or provider is changing configuration and a profile.
- **Ingestion separated from query**: `ingest` embeds and saves; `ask` loads the
  index. It avoids embedding the document on every question.
- **The index is an artifact**: `index/` is not committed. Ingestion stores the
  document hash and is idempotent: if the document, the embedding model and the
  ingestion pipeline did not change, it does not call the model again.
- **The index is bound to the document, the model and the ingestion pipeline**:
  the manifest (`index/manifest.json`) carries `schema_version` and stores
  `documents` (source and hash of each document), `embedding` (provider, model,
  dimension, modalities, input schema and metric) and `ingestion_pipeline`
  (ingestion steps; today the chunker fingerprint). If the document, the
  embedding configuration, the ingestion pipeline or the schema changes,
  `ingest` reindexes and `ask` detects it before answering.
- **Embeddings by role and capability**: `Embedder` separates
  `embed_documents` and `embed_query`, and receives `EmbeddingInput` (text or
  media parts). The profile declares `modalities` and the manifest stores
  `input_schema` (`parts-v1`). The current OpenAI-compatible adapter rejects
  media with a clear error; a future multimodal adapter implements the same
  port.
- **Content in parts**: each chunk stores `parts` (text or `MediaRef`); its `id`
  derives from source, section, page and parts. Citations include source, page
  and media references; media bytes do not live in the domain.
- **Extraction and chunking separated**: each format (Markdown, plain text and
  PDF; PDF with `pypdf`, pure Python) is a `DocumentExtractor` that returns
  normalized blocks (section, page, parts); a `Chunker` turns them into chunks.
  Strategies: `blocks` (one per block) and `size` (character limit with overlap,
  1800/180 by default), configured with `MINI_RAG_CHUNKER`,
  `MINI_RAG_CHUNK_MAX_CHARS` and `MINI_RAG_CHUNK_OVERLAP`. The limit is in
  characters, not tokens; scanned PDFs without text are not read.
- **Chat model without reasoning**: Nemotron 3.5 Super can reason before
  answering; the NVIDIA profile disables it with
  `chat_template_kwargs.enable_thinking=false` so the reply is direct and keeps
  the greeting, the answer and the goodbye separate.
- **Content-derived id**: each chunk identifies source, section, page and
  parts. Re-ingesting does not duplicate, and it is the key for the future
  *upsert* in a database.
- **32,768-token embeddings**: the embedding model truncates long inputs; by
  default the chunker limits chunks to 1800 characters, configurable.
- **One question per run**: there is no conversation and no memory between
  questions.
- **Separate internal surface**: the trace and the retrieval live in
  `mini_rag.qa`, run with `python -m`, and the wheel excludes that package. What
  the evaluation pipeline needs —the chunks and their scores— is not in the user
  interface but in the QA one.

## Tests

```bash
uv run pytest          # includes the architecture contracts (Import Linter)
uv run ruff check .
uv run lint-imports    # direct report of the architecture contracts
```

Tests cover the domain, the retrieval, the ingestion, the use case and the
client with a simulated HTTP session. **Evaluating the quality of the model
answers is still pending**: today the app is tested for working, not for
answering well.

For the PostgreSQL integration tests, export `MINI_RAG_TEST_POSTGRES_URL`, and
for the Qdrant tests against a real server, `MINI_RAG_TEST_QDRANT_URL` (in CI
they are set with the `pgvector` and `Qdrant` services; the Qdrant tests are
skipped when the variable is not defined).

## Practice

If you want to write the evaluation tests (evals) from scratch, with a clone or a fork:

```bash
uv run python scripts/prepare_practice.py --push
```

Creates the `practice` branch from the current state and removes `evals/`; the
evaluation workflow stays as `eval.yml.example`. Today the branch is a copy of
`main`; when `main` has evaluations, it starts without them.

If you downloaded the ZIP, run the script without `--push`: there is no git
repository, so it just removes `evals/` and renames the workflow, without a branch.

## CI

- `ci.yml`: lint, formatting and tests on every push and pull request. No secrets.
- `ingest.yml`: re-indexes when the document or the code changes. It uses the
  `MINI_RAG_API_KEY` secret (Settings → Secrets and variables → Actions) and
  uploads the index as an artifact.

## Deployment

Requires Docker with BuildKit and Docker Compose v2. Copy `.env.example` to
`.env` and set at least `MINI_RAG_API_KEY` and `MINI_RAG_HTTP_API_KEY`: Bearer
authentication is enabled by default (`MINI_RAG_HTTP_AUTH=required`);
`MINI_RAG_HTTP_AUTH=off` is for local development only. Also choose the
chat/embeddings provider and vector store as described above. `.env` is never
committed or included in the image. The `Dockerfile` caches `uv` dependencies
with a BuildKit cache mount and separates them from the code (`src/`), so code
changes do not reinstall dependencies. In production, pin base images by
digest or exact version instead of mutable tags such as `qdrant/qdrant:latest`.

Image (the default target is production, `runtime`, without `mini_rag.qa` or
tests):

```bash
docker build -t mini-rag:local .
```

The `Dockerfile` also defines two targets that are not deployed:

- `dev`: sources, tests, scripts and development tools (`pytest`, `ruff`,
  `import-linter` and `git`); used for development and test certification.
- `qa`: the same production dependencies as `runtime` plus the internal
  `mini_rag.qa` layer reachable from `src/` (`PYTHONPATH=/app/src`); it is a
  one-shot job, exposes no ports and does not serve as the API.

```bash
docker build --target dev -t mini-rag:dev .
docker build --target qa -t mini-rag:qa .
```

`mini_rag.qa` remains outside the published wheel (the `paquete` job) and the
production image does not include it. `qa` does not ingest: run ingestion
first with `mini-rag-ingest` or `ingest`, then QA against the index:

```bash
docker compose --profile qa run --rm qa python -m mini_rag.qa.trace "How much water does honey contain?"
```

It can also be run without Compose, with the same volumes:

```bash
docker run --rm --env-file .env \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:qa python -m mini_rag.qa.retrieve "How much water does honey contain?"
```

With the `dev` target, test certification runs with
`docker run --rm mini-rag:dev python -m pytest`.

To run the API with the default NumPy store:

```bash
docker run -d --name mini-rag --env-file .env \
  -p 127.0.0.1:8000:8000 \
  -e MINI_RAG_HTTP_HOST=0.0.0.0 \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:local
```

And to ingest (one-shot job with the same volumes and variables):

```bash
docker run --rm --env-file .env \
  -e MINI_RAG_INDEX_DIR=/data/index \
  -e MINI_RAG_MANIFEST_DIR=/data/index \
  -e MINI_RAG_DOCUMENT=/data/documentos/documento.md \
  -v mini_rag_index:/data/index \
  -v "$PWD/documento.md:/data/documentos/documento.md:ro" \
  mini-rag:local mini-rag-ingest
```

Compose (same as above plus the optional stores):

```bash
cp .env.example .env   # once; edit keys and provider
docker compose up -d --build api
docker compose --profile ingest run --rm ingest
```

- **Qdrant:** in `.env` set `MINI_RAG_VECTOR_STORE=qdrant` and
  `MINI_RAG_QDRANT_URL=http://qdrant:6333` (optionally
  `MINI_RAG_QDRANT_COLLECTION`). Start API and Qdrant with
  `docker compose --profile qdrant up -d --build` and ingest with
  `docker compose --profile qdrant --profile ingest run --rm ingest`.
- **PostgreSQL:** in `.env` set `MINI_RAG_VECTOR_STORE=postgres` and
  `MINI_RAG_POSTGRES_URL=postgresql://mini_rag:mini_rag@postgres:5432/mini_rag`
  (the default credentials in `compose.yaml` are `mini_rag`/`mini_rag` and
  database `mini_rag`; if you override them with `MINI_RAG_POSTGRES_USER`,
  `MINI_RAG_POSTGRES_PASSWORD` and `MINI_RAG_POSTGRES_DB`, adjust the URL).
  Start with `docker compose --profile postgres up -d --build` and ingest with
  `docker compose --profile postgres --profile ingest run --rm ingest`.

`ingest` is a one-shot job (`profiles: [ingest]`, no `restart`): it is excluded
by default and does not stay running. Re-run it whenever the documents,
embedding model, chunker or vector store change; the API never ingests. No
restart is needed after re-ingesting: it checks freshness on every request and
returns `409` if the index is stale.

Operations:

- Logs go to stdout as one-line JSON (`docker compose logs -f api`).
- `/health` is liveness (public, `200` while the process is alive); `/ready` is
  readiness (public, `503` when the index is stale or the dependency does not
  respond). The `HEALTHCHECK` of the image and of `api` uses `/health`.
- On shutdown (`docker compose stop`/`down`), the lifespan closes the
  PostgreSQL pool, the Qdrant client and the index.
- `/ask` and `/chat` require `Authorization: Bearer` by default. The `api` port
  is only published on `127.0.0.1`; for public exposure put it behind a reverse
  proxy with TLS and rate limiting.
- The image includes no secrets or `.env`; `.dockerignore` keeps them out of
  the build context.

Scale limits:

- Multiple processes or replicas on Qdrant: use the server with
  `MINI_RAG_QDRANT_URL`; do not use `MINI_RAG_QDRANT_PATH` with more than one
  process because the local lock is per process.
- NumPy allows a single writer: do not run concurrent ingestions on the same
  index.
- With PostgreSQL each worker opens its own pool: size
  `MINI_RAG_POSTGRES_POOL_MAX_SIZE` (and the server's `max_connections`) for
  the number of workers.

## Limitations

- A folder in `MINI_RAG_DOCUMENT` is not scanned recursively: only its direct
  files.
- Without `##` sections, a whole Markdown file is a single block (the chunker
  may split it by size).
- Size chunking counts characters, not tokens: adjust
  `MINI_RAG_CHUNK_MAX_CHARS` if your model has a strict limit.
- Scanned PDFs (images only) have no extractable text: they need OCR before
  indexing.
- No conversation: every question is independent.
- Model identifiers expire: a 410 with "end of life" means choosing another
  one from the account catalog.
- The prompt is in Spanish and assumes Spanish documents.
- The HTTP endpoint requires Bearer authentication by default: for TLS and rate
  limiting, put it behind a reverse proxy.

## Production notice

This project is provided “as is” (see MIT license), without warranty of fitness
for a production environment. If you choose to use it in production, you must
review and adjust on your own the security controls (authentication, TLS, rate
limiting, secret management), observability (logs, metrics, alerts, backups)
and deployment required by your environment. No responsibility is assumed for
damage or incidents arising from its production use.

## License

MIT.
