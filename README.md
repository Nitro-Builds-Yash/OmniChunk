# OmniChunk

OmniChunk splits documents, spreadsheets and recordings into chunks for retrieval. It
reads the structure of a file first, so tables keep their headers, figures keep their
captions, and every chunk records why it was cut where it was.

The Python package and command are called `cleave`.

- [User guide](docs/USER_GUIDE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Contract for external workers](docs/CONTRACT.md)

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 or newer is installed for you.

```bash
uv sync
uv run cleave serve        # http://127.0.0.1:8321
```

From the command line or Python:

```bash
uv run cleave chunk report.pdf sales.csv -o units.jsonl
```

```python
from cleave import chunk_file

for unit in chunk_file("report.pdf"):
    print(unit.context.heading_path, unit.content[:80])
```

With Docker, set `CLEAVE_API_KEY` in `.env` first, then:

```bash
docker compose up                    # the app
docker compose --profile infra up    # plus Qdrant, MinIO, Redpanda and Neo4j
```

## How it works

1. **Parse.** Docling turns the file into headings, paragraphs, tables and figures. Audio
   comes in as timestamped segments from a separate speech-to-text service.
2. **Link.** Captions are tied to their figures, "Table 3" to the actual table, and
   sections to their parents.
3. **Route.** Mostly tables, a clear heading hierarchy, timestamps or plain prose each get
   their own strategy.
4. **Cut.** Cuts that would separate linked parts are refused, and the refusal is recorded.
   Large tables split between rows and repeat their header.
5. **Enrich (optional).** Chunks that depend on missing context can get a one-line summary
   from Gemini or a local Ollama model. Everything else runs without an LLM.

## Search

`GET /api/search` combines keyword (BM25) and embedding search, and returns the chunks a
result depends on, such as the column summary for a group of rows. It falls back to
keywords alone when no embedding model is available.

```bash
curl "http://127.0.0.1:8321/api/search?q=SO-10042&k=5"
```

## Results

Twelve questions over the CSV, XLSX and Markdown fixtures, BM25 only. A hit means one
retrieved chunk holds the full answer, including the column name for spreadsheet values.

| | Fixed 512/64 | OmniChunk |
|---|---|---|
| recall@1 | 0.667 | 0.917 |
| recall@3 | 0.667 | 1.000 |
| MRR | 0.667 | 0.958 |

This is a small set, meant to catch regressions. Reproduce it with:

```bash
uv run cleave eval-retrieval benchmarks/qa_fixtures.jsonl
uv run cleave eval tests/fixtures/executive_summary.pdf tests/fixtures/attention_paper.pdf
```

## Configuration

Copy `.env.example` to `.env`. The settings you are most likely to need:

| Variable | Purpose |
|---|---|
| `CLEAVE_API_KEY` | Require a key on every page and API call. Set it before exposing the app |
| `GEMINI_API_KEY` | Use Gemini for enrichment |
| `CLEAVE_RATE_LIMIT_PER_MIN` | Uploads allowed per client per minute |
| `CLEAVE_MAX_CONCURRENT_JOBS` | Jobs processed at once |
| `CLEAVE_EMBED_MODEL` | Sentence-transformers model used for search |

`scripts/run_app_ngrok.py` opens a public tunnel. It needs `uv sync --extra ngrok`, and both
`NGROK_AUTHTOKEN` and `CLEAVE_API_KEY`.

## Rust extension

Optional. It speeds up tokenizing, BM25 and duplicate detection, and gives the same results
as the Python versions.

```bash
uv run maturin develop -r -m rust/cleave_core/Cargo.toml
uv run python benchmarks/bench_text_engine.py
```

`uv sync` removes it, so build it again after syncing.

## Development

```bash
uv run pytest -m "not slow"    # the slow tests download Docling's models
uv run ruff check . && uv run ruff format --check . && uv run mypy
scripts/build_css.sh           # after changing Tailwind classes; needs Node
```

```
cleave/          Python package
  ingest/        file parsers and text cleaning
  chunking/      routing and chunking strategies
  enrich/        LLM context and entities
  evaluation/    scorecard and retrieval benchmark
  storage/       Qdrant; MinIO and Neo4j adapters are experimental
  web/           routes, jobs, search, templates and static files
  workers/       wrappers around external services
rust/            optional extension
tests/           test suite and sample files
benchmarks/      question set and speed benchmark
docs/            guides
scripts/         CSS build and ngrok launcher
```
