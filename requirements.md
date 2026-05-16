# syoko requirements

## Project goal

Build `syoko`: a local CLI tool that turns a PDF paper library into a searchable research corpus. The CLI is deterministic: it scans PDFs, extracts text, builds SQLite FTS indexes, verifies Hermes-written artifacts, and creates local question drafts. Hermes performs every LLM-touching step.

PDFs remain in `papers_dir` and must never be copied, modified, or deleted by maintenance commands.

## Default paths

```yaml
project_root: /Users/tianyi/Documents/Zheng/Code/syoko
papers_dir:   /Users/tianyi/Documents/Zheng/Paper_small_batch
```

Generated files live under `{project_root}/data/`.

## Config

Required root `config.yaml`:

```yaml
paths:
  project_root: /Users/tianyi/Documents/Zheng/Code/syoko
  papers_dir: /Users/tianyi/Documents/Zheng/Paper_small_batch

storage:
  paper_index: data/index/papers.jsonl
  extracted_dir: data/extracted
  search_db: data/search/syoko.sqlite
  question_dir: data/questions

digest:
  splitter_version: v1
  parallel_extract_workers: 4

search:
  default_limit: 20

cascade:
  stage1_recall_floor: 50
  stage2_recall_floor: 15
  stage3_recall_floor: 5

ask:
  default_length: standard
  answer_filename_date_format: "%Y-%m-%d"

enrichment:
  metadata_model: gpt-5.5
  tldr_model: gpt-5.5

hermes:
  session_name: syoko
  reuse_session: true
  auto_create_session: true
```

All commands load `config.yaml` by default and support `--config /path/to/config.yaml`. Relative paths resolve under `project_root`.

## Generated data layout

```text
data/
  ToC.jsonl
  index/
    papers.jsonl
    duplicates.jsonl
    dedupe_report.jsonl
  extracted/{paper_id}/
    metadata.json
    tldr.md
    paragraphs.jsonl
    full_text.txt
    status.json
  search/
    syoko.sqlite
  questions/
    YYYY-MM-DD-{question-slug}.md
```

Each artifact uses `paper_id` as the join key.

## Commands

- `syoko scan`: inventory PDFs and write `data/index/papers.jsonl`.
- `syoko digest`: extract text and invoke Hermes for metadata/TLDR unless `--mock-llm` is used.
- `syoko index`: rebuild SQLite FTS search tables for internal TLDR and paragraph retrieval.
- `syoko search "query" --layer metadata|tldr|paragraph|all`: run the Hermes search cascade until the requested layer. All stages output paper candidates only. `paragraph` is the default and is equivalent to `all`; SQLite TLDR/paragraph FTS remains an internal retrieval primitive.
- `syoko ask "question"`: create a local draft in `data/questions/`.
- `syoko dedupe`: report likely duplicates without deleting anything.
- `syoko status`: show inventory, digest, and search DB health.
- `syoko reset-data --yes`: delete and recreate generated `data/` only.

## Reset safety

`reset-data --yes` deletes only `{project_root}/data`. It must refuse to run if the target is not exactly the project data directory, if it is symlinked, or if it overlaps `papers_dir`. It recreates `data/index`, `data/extracted`, `data/search`, and `data/questions`.

## Future frontend

A web frontend can be added later on top of the CLI artifacts and SQLite database. No frontend is required for v0.
