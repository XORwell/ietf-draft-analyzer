# IETF Draft Analyzer

Track, categorize and map AI/agent-related IETF Internet-Drafts.

The IETF sees a wave of standardization work around AI agents. This tool
collects those drafts from the Datatracker and gives a quantitative view of
them: who writes them, which organizations work together, which drafts build
on each other, and which topics they cover.

- **Fetches** draft metadata, full text and author data from the IETF Datatracker API
- **Filters** keyword matches with a local relevance classifier (Ollama)
- **Embeds** drafts locally for similarity search and clustering
- **Categorizes** drafts into topics
- **Maps** the co-authorship network, organizations and citations between drafts
- **Serves** a web dashboard and builds a static site with graph views
- **Updates itself** weekly through GitHub Actions, at no cost and without any API key

Optional analysis steps with a language model of your choice (Claude, any
OpenAI-compatible provider, a local model or a command-line tool) add
ratings, extracted ideas and a gap analysis. Read [docs/methodology.md](docs/methodology.md) before relying on
any of those: the topic labels are reasonably reproducible, the numeric
quality ratings are not.

## Quick Start with Docker

```bash
docker compose up
```

Opens the dashboard on `http://localhost:5000`. On the first start the
container installs a database snapshot (the *seed*): the one baked into the
image if there is one, otherwise the published one at
`IETF_ANALYZER_SEED_URL`. No API key and no Ollama are needed to browse.

```bash
# Fetch new drafts, texts and authors from the Datatracker (free)
docker compose run --rm web ietf update

# Same, plus local relevance filter and embeddings (free, starts Ollama and pulls two models)
docker compose --profile ollama up -d
docker compose run --rm web ietf update

# Replace the local database with the latest published seed
docker compose run --rm web ietf data pull
```

### What `ietf update` does, and what it leaves out

`ietf update` runs only steps that cost nothing:

| Step | Needs | Without it |
|------|-------|------------|
| Fetch changed drafts, full text, authors | Datatracker | — |
| Relevance pre-filter for new drafts | Ollama (`nomic-embed-text`, `llama3.2`) | every keyword match is stored |
| Embeddings | Ollama (`nomic-embed-text`) | no similarity, no derived topics for new drafts |
| Topics for new drafts | stored embeddings | new drafts have no topic |

Topics normally come from the paid analysis step (`ietf analyze`). A new draft
instead inherits the topics that dominate among its ten nearest already
analysed drafts. `ietf categorize --evaluate` reports how well that reproduces
the analysed topics (leave-one-out; optimistic, because revisions and sibling
drafts are close neighbours). Such topics are stored with
`categories_source = 'knn'`, are marked "by similarity" on the public site and
are replaced as soon as the draft is analysed. Ratings, ideas and gaps of new
drafts stay empty until the paid steps are run.

### Automatic weekly update (GitHub Actions)

`.github/workflows/data-update.yml` runs `ietf update` every Monday and
publishes the result three ways, without any secret:

- the seed as an asset of the rolling release `data-latest` (`ietf data pull` reads it),
- a Docker image on GHCR with that seed baked in,
- a static site on GitHub Pages (`ietf site build`): overview, searchable
  draft and author lists with a page per draft and per author, topics,
  timeline, a similarity map of the drafts, and graph views of co-authorship,
  organizations and citations between drafts. It shows public Datatracker
  data and topics only, no ratings.

The database is not tracked in git. One-time setup: publish the first seed
with `scripts/publish-seed.sh`, and set *Settings → Pages → Source* to
"GitHub Actions". Scheduled runs are skipped while the repository is private.

## Quick Start from Source

```bash
# Install
pip install -e .

# Start from the published data instead of an empty database (optional)
export IETF_ANALYZER_SEED_URL=https://github.com/XORwell/ietf-draft-analyzer/releases/download/data-latest/drafts.db.gz
ietf data pull

# Free update: fetch, authors, embeddings, topics
ietf update

# Launch the web dashboard
./scripts/run-webui.sh

# Optional analysis steps (need a model provider, see Configuration; always try --dry-run first)
ietf analyze --all --cheap --dry-run
ietf ideas --all --cheap --batch 5 --dry-run
ietf gaps --dry-run
```

## Web Dashboard

```bash
./scripts/run-webui.sh          # production mode: public pages only
./scripts/run-webui.sh --dev    # development mode: all pages
```

Public pages: overview, draft explorer and detail, authors, citations, search.
Development mode adds the pages that expose model judgements or cost data
(gaps, ideas, similarity, landscape, monitor, compare).

### Configuration

| Variable | Effect | Default |
|----------|--------|---------|
| `IETF_ANALYZER_DB_PATH` | Location of the SQLite database | `data/drafts.db` |
| `IETF_ANALYZER_OLLAMA_URL` | Ollama server for pre-filter and embeddings | `http://localhost:11434` |
| `IETF_ANALYZER_SEED_URL` | Published seed that `ietf data pull` installs | unset |
| `IETF_ANALYZER_SHOW_SCORES` | Show the numeric LLM ratings on public pages | off |
| `IETF_ANALYZER_IMPRINT_NAME`, `_ADDRESS`, `_EMAIL` | Operator details; enables the imprint and privacy pages | unset (pages hidden) |
| `IETF_ANALYZER_IMPRINT_URL`, `IETF_ANALYZER_CONTACT_EMAIL` | Imprint link and contact address in the footer of the static site | unset |
| `IETF_ANALYZER_IMPRINT_NAME`, `IETF_ANALYZER_IMPRINT_ADDRESS` | Operator name and postal address (lines separated by `\|`); also used by `ietf site build`: the static site then gets its own imprint and privacy page | unset |
| `IETF_ANALYZER_LLM_PROVIDER` | Model provider for the analysis steps: `anthropic`, `openai`, `command` | `anthropic` |
| `IETF_ANALYZER_LLM_MODEL`, `_LLM_MODEL_CHEAP` | Model names (required for `openai`) | Claude defaults |
| `IETF_ANALYZER_LLM_BASE_URL` | Endpoint for the `openai` provider | `https://api.openai.com/v1` |
| `IETF_ANALYZER_LLM_COMMAND` | Command for the `command` provider | unset |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Key for the chosen provider | unset |

### Choosing the model for the analysis steps

`ietf analyze`, `ietf ideas` and `ietf gaps` are not tied to one vendor:

```bash
# Anthropic (default)
export ANTHROPIC_API_KEY=...

# OpenAI, or any service with an OpenAI-compatible API (OpenRouter, Mistral, Groq, ...)
export IETF_ANALYZER_LLM_PROVIDER=openai
export IETF_ANALYZER_LLM_MODEL=<model name>
export OPENAI_API_KEY=...
export IETF_ANALYZER_LLM_BASE_URL=https://api.openai.com/v1   # change for other services

# A local model through Ollama's OpenAI-compatible endpoint: no key, no cost
export IETF_ANALYZER_LLM_PROVIDER=openai
export IETF_ANALYZER_LLM_BASE_URL=http://localhost:11434/v1
export IETF_ANALYZER_LLM_MODEL=llama3.2

# Any command-line tool that reads the prompt on stdin and prints the answer,
# for example a coding-agent CLI (Codex, Claude Code) in non-interactive mode
export IETF_ANALYZER_LLM_PROVIDER=command
export IETF_ANALYZER_LLM_COMMAND="<your cli> <its flag for reading stdin>"
```

Reasoning models spend output tokens on thinking; if answers come back empty
or cut off, raise `llm_token_scale` (`ietf config --set llm_token_scale 4`).
The cost estimates printed by `--dry-run` assume Claude prices. Results are
cached per prompt, and the model name is stored with every result.

## CLI Commands

### Core Pipeline

| Command | Description |
|---------|-------------|
| `ietf fetch` | Fetch AI/agent drafts from IETF Datatracker |
| `ietf update [--full] [--dry-run]` | Free update: fetch, authors, embeddings, derived topics |
| `ietf categorize [--evaluate]` | Topics for unanalysed drafts from embedding neighbours |
| `ietf data export-seed FILE` | Write a publishable copy of the database |
| `ietf data pull` / `ietf data verify` | Install the published seed / check a database |
| `ietf site build DIR` | Build the static public site |
| `ietf analyze --all [--cheap] [--dry-run]` | Topics, summary and ratings from the configured language model |
| `ietf embed [--dry-run]` | Generate semantic embeddings via Ollama |
| `ietf ideas --all [--cheap] [--batch N] [--dry-run]` | Extract technical ideas |
| `ietf ideas convergence [--threshold 0.75]` | Cross-org convergence analysis |
| `ietf ideas dedup` | Deduplicate similar ideas |
| `ietf gaps [--dry-run]` | Identify landscape gaps |
| `ietf authors --fetch` | Fetch author/affiliation data |

### Exploration

| Command | Description |
|---------|-------------|
| `ietf list` | List tracked drafts |
| `ietf show <name>` | Show detailed info for a draft |
| `ietf search <query>` | Full-text search (FTS5) |
| `ietf similar <name>` | Find similar drafts by embedding similarity |
| `ietf clusters` | Find clusters of near-duplicate drafts |
| `ietf compare <name1> <name2>` | Compare drafts for overlap |
| `ietf authors` | Top authors and draft counts |
| `ietf network` | Organizational collaboration network |

### Reports (`ietf report`)

| Command | Description |
|---------|-------------|
| `ietf report overview` | Sortable table of all rated drafts |
| `ietf report landscape` | Category-grouped view with rankings |
| `ietf report authors` | Top authors, organizations, collaboration |
| `ietf report ideas` | Ideas by type, most common, unique |
| `ietf report gaps` | Gap analysis with severity ratings |
| `ietf report timeline` | Monthly submission trends |
| `ietf report overlap-matrix` | Similar pairs and cross-category matrix |

## Ratings and their limits

The paid step `ietf analyze` asks a Claude model for topic labels, a summary
and five 1-5 ratings per draft (novelty, maturity, overlap, momentum,
relevance). A re-rating study with a second model found:

- **Topic labels**: substantial agreement on the primary topic (Cohen's kappa about 0.65).
- **Numeric ratings**: poor agreement (weighted kappa 0.13 to 0.21).

The ratings are therefore hidden on public pages by default and absent from
the static site. They remain in the database as experimental data. Do not use
them to rank drafts or their authors.

## Data

The published seed contains Datatracker metadata, author names and
affiliations as published by the IETF, the full text of IETF drafts, local
embeddings, and the model output described above. Entries from other
standards bodies carry metadata only. Internet-Drafts are subject to the IETF
Trust's Legal Provisions; this project redistributes them unmodified for
analysis.

## Tech Stack

- **Python 3.11+** with a Click CLI
- **SQLite** with FTS5 full-text search
- **Ollama** (`nomic-embed-text`, `llama3.2`) for local embeddings and the relevance filter
- **Flask** and Plotly for the dashboard; plain HTML, CSS and canvas for the static site
- **NumPy, SciPy, scikit-learn, networkx** for similarity, clustering and graph layout
- **A language model of your choice** for the optional analysis steps: Anthropic Claude, any OpenAI-compatible API, a local model, or a CLI

## Project Structure

```
src/ietf_analyzer/
    cli.py             # entry point; commands live in commands/
    commands/          # fetch, analysis, reports, admin, data (update, seed, site)
    fetcher.py         # IETF Datatracker client
    classifier.py      # two-stage local relevance filter
    embeddings.py      # Ollama embeddings, similarity, clustering
    knn_categories.py  # topics from embedding neighbours
    seed.py            # export, verify and pull database snapshots
    site.py            # static site with graph views
    analyzer.py        # optional analysis (ratings, ideas, gaps)
    llm.py             # model providers: anthropic, openai-compatible, command
    db.py              # SQLite schema and queries
src/webui/             # Flask dashboard
docker/                # container entrypoint
seed/                  # build context for the baked database snapshot
tests/
```

## License

MIT, see [LICENSE](LICENSE).
