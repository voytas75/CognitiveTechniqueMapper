# Cognitive Technique Mapper

Cognitive Technique Mapper (CTM) pairs real-world problem descriptions with the most suitable cognitive or problem-solving techniques using a configurable CLI and optional FastAPI surface.

## Installation

```bash
# Python 3.12+; install the local SQLite-only CLI by default.
uv sync --frozen


# Full development environment, including all optional integrations and test tools.
uv sync --all-extras --frozen

# Configure provider credentials (example)
cp .env.example .env  # or export directly
export AZURE_API_BASE="https://<your-endpoint>.openai.azure.com/"
export AZURE_OPENAI_KEY="..."
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
```

## Quick Start

```bash
# Seed or refresh local data
uv run --frozen python -m src.cli refresh --skip-embeddings

# Capture a problem description, analyze it, and generate justification
uv run --frozen python -m src.cli describe "I'm torn between two job offers."
uv run --frozen python -m src.cli analyze --show-candidates
uv run --frozen python -m src.cli explain

# Optional local-only FastAPI surface
uv run --frozen uvicorn src.api:app --reload --host 127.0.0.1
```

## Agent CLI

The primary sequential workflow has a non-interactive JSON mode. Successful
commands write one JSON object to stdout; structured failures write one JSON
object to stderr and return a non-zero exit code.

```bash
# Give each concurrent agent its own session state file.
export CTM_STATE_PATH=/tmp/ctm-agent-a.json

# Preferred input path for a problem description.
printf '%s' '{"action":"describe","problem_description":"Prioritize two projects."}' \
  | uv run --frozen python -m src.cli describe --stdin-json

uv run --frozen python -m src.cli analyze --json
uv run --frozen python -m src.cli explain --json
uv run --frozen python -m src.cli simulate --json
uv run --frozen python -m src.cli compare --json
uv run --frozen python -m src.cli report --json
uv run --frozen python -m src.cli techniques list --json
uv run --frozen python -m src.cli techniques search "decision support" --json
```

`describe --stdin-json` accepts only an object whose `action` is `"describe"`.
The `--json` mode is also available for `feedback`; the explicit
`interactive-flow` command remains a separate human-oriented surface.

## Features

- Configurable workflows (`describe`, `analyze`, `explain`, `simulate`, `compare`, `feedback`, `interactive-flow`) that blend SQLite data, vector search, and LLM reasoning through `litellm`.
- Shareable Markdown reports plus preference-aware recommendations backed by feedback loops and history inspection commands.
- YAML-driven configuration for providers, models, and storage paths. Tracked `config.example/` templates initialize ignored local `config/*.yaml` on first use without overwriting existing settings.
- Technique catalog lifecycle commands (`techniques list|add|update|import|export|refresh`) that keep SQLite and the SQLite vector index synchronized.
- Lightweight local-only FastAPI surface for registered orchestrator workflows, health checks, and optional GraphQL access; CLI-only flows such as `explain` remain outside the HTTP contract.

## Local API boundary

The HTTP surface is a **local loopback development utility**, not a production deployment interface. Bind it only to `127.0.0.1`; requests from non-loopback peers are rejected with HTTP 403. It has no authentication or cross-origin contract. `/workflows` is authoritative for HTTP-capable flows, so CLI-only `explain` / `explain_logic` is intentionally unavailable through `/workflow/{name}`.

## Vector index

The vector index uses `technique_vectors.sqlite3` in the configured `chromadb_path`.
The earlier Chroma index is left on disk. Existing catalog entries are still searchable
through SQLite while the new index is incomplete. The existing `refresh` without
`--skip-embeddings` rebuilds the index from the configured dataset and replaces the
catalog with that dataset.

## Developer

For detailed setup, architectural notes, environment variables, and contribution workflows, see [README-DEV.md](README-DEV.md). Release history follows [Keep a Changelog](https://keepachangelog.com); consult `CHANGELOG.md` for the latest updates.

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for full terms.
