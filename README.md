# Fiber Lab

AI features for a fiber-arts community app (knitting, crochet, sewing, quilting), built and measured
one feature at a time with Claude.

**Principle:** AI supports makers (finding, tagging, searching, pricing). It never generates patterns.
The catalogue stores pattern metadata and a link to the designer's page, never the pattern itself.
Robots.txt and sites that opt out of AI use are respected.

## Features

| # | Feature | What it does | Status |
|---|---|---|---|
| 1 | Pattern seeder | Turns public pattern pages and the Ravelry API into structured records (craft, item, difficulty, yarn or fabric, sizes, price) | Built |
| 2 | Maker assistant | Chat that takes an inspiration photo and finds patterns that make it, with tools for search, US/UK crochet terms and yarn amounts | Built |
| 3 | Voice notes | Spoken progress notes to a post draft and an issues list (Whisper) | Planned |
| 4 | Model showdown | Accuracy, cost and speed of Haiku, Sonnet and Opus on extraction | Planned |
| 5 | Smart search | Plain-language search and answers with links ("something to keep my neck warm") | Built |
| 6 | Price suggester | Classical ML baselines vs LLMs for pattern pricing | Planned |
| 7 | Fine-tuned price model | LoRA fine-tune of a small open model | Planned |
| 8 | Pattern scouts | Scheduled agents that keep the catalogue fresh, exposed over MCP | Planned |

## Highlights

- **Photo assistant.** Sonnet reads the photo into a structured description (item, stitch or fabric,
  construction, closures, technique); Haiku runs the chat and tools. When the catalogue has nothing
  close, it falls back to Ravelry and web search, and adds what it finds to the catalogue in the
  background. On a 10-photo eval graded by an LLM judge (2 runs each), checks passed went from 92%
  with Haiku alone to 99-100%, at about $0.08 per photo question.
- **Search.** Local `bge-small` embeddings in Chroma, hard filters for craft and price, soft
  preference boosts for difficulty, yarn weight and fabric, and Claude rewriting each question into
  catalogue language. 100% hit rate at 5 and MRR 0.94 on 34 test queries; answers only link to
  retrieved patterns.
- **Seeder.** Code does the bulk (fetching, cleaning, prices from shop metadata) and Claude only
  extracts and judges, at well under a cent per page with Haiku.

## Layout

```
fiberlab/   shared code: Claude calls and structured output, fetching, search index, chat tools,
            photo reading, fallback discovery
stages/     one folder per feature, with its scripts and evals
data/       generated locally (catalogue, index, eval runs), not committed
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an Anthropic API key.

```bash
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY, optionally RAVELRY_* and PHOTO_MODEL
```

## Running

```bash
# Seed the catalogue (seed_urls.txt: one pattern URL per line)
uv run python stages/stage1_seeder/find_urls.py --count 20
uv run python stages/stage1_seeder/seed.py
uv run python stages/stage1_seeder/ravelry_seed.py --count 100

# Build the search index and ask a question
uv run python stages/stage5_search/build_index.py
uv run python stages/stage5_search/ask.py "chunky beginner cardigan, no seaming"

# Maker assistant chat
uv run python stages/stage2_assistant/app.py
```

## License

MIT, see [LICENSE](LICENSE). Pattern data is not part of this repository; patterns belong to their designers.
