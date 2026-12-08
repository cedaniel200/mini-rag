# mini-rag

A small, readable RAG: answers questions about a Markdown document using only
that document.

## What it does

It takes a question, finds the most similar sections of the document and asks
the model for an answer built from them. If the answer is not in the document,
it says so.

## How it works

1. **Split**: the document is divided by sections (`##`).
2. **Embed**: each section becomes a vector and is kept in memory.
3. **Answer**: the question is embedded, the closest sections are retrieved and
   the model answers with them as the only source.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An API key from [NVIDIA Build](https://build.nvidia.com)

## Getting started

```bash
git clone https://github.com/cedaniel200/mini-rag.git
cd mini-rag
uv sync --all-extras
cp .env.example .env      # fill in NVIDIA_API_KEY
```

`.env` is not committed: it holds the key. `.env.example` is, and documents the
available variables.

## Usage

```bash
uv run python app.py "How much water does honey contain?"
```

```text
Hello. According to the document, honey contains around 18 % water. Goodbye.

Sources: Composición
```

## Layout

```text
src/mini_rag/
├── domain/           # models and ports, no dependencies
├── application/      # use case and prompt
└── infrastructure/   # NVIDIA, numpy, file reading
app.py                # entry point for `python app.py`
documento.md          # sample document
```

## Decisions

- **numpy in memory** instead of a vector database. The document is small and
  this keeps the ranking readable in code. A lightweight vector database is the
  pending improvement.
- **Ports and adapters**: the use case does not know about NVIDIA. Switching
  providers means changing one file in `infrastructure`.
- **Nemotron 3 Super without reasoning**: the default model can reason before
  answering; it is disabled with `MINI_RAG_ENABLE_THINKING=false` so the reply
  is direct and keeps the greeting, the answer and the goodbye separate.
- **512-token embeddings**: the embedding model truncates long inputs; document
  sections must fit in that limit.
- **One question per run**: there is no conversation and no memory between
  questions.

## Tests

```bash
uv run pytest
uv run ruff check .
```

Tests cover the domain, the retrieval, the use case and the client with a
simulated HTTP session. **Evaluating the quality of the model answers is still
pending**: today the app is tested for working, not for answering well.

## Limitations

- A single document.
- No conversation: every question is independent.
- The prompt is in Spanish and assumes a Spanish document.

## License

MIT.
