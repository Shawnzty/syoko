# Syoko

`syoko` is a local CLI for turning a PDF paper folder into a searchable research corpus. It scans PDFs, extracts paragraph text, builds SQLite FTS indexes, creates question drafts, and lets Hermes handle all LLM-touching enrichment in one shared `syoko` session lineage.

PDFs stay in `papers_dir`. Generated files live under this project’s `data/` folder.

## Install

```bash
cd /Users/tianyi/Documents/Zheng/Code/syoko
python3 -m pip install -e .
```

The CLI needs Poppler tools on `PATH`: `pdfinfo` and `pdftotext`.

## Configure

Edit `config.yaml` if your paths differ:

```yaml
paths:
  project_root: /Users/tianyi/Documents/Zheng/Code/syoko
  papers_dir: /Users/tianyi/Documents/Zheng/Paper_small_batch

storage:
  paper_index: data/index/papers.jsonl
  extracted_dir: data/extracted
  search_db: data/search/syoko.sqlite
  question_dir: data/questions

hermes:
  session_name: syoko
  reuse_session: true
  auto_create_session: true
  output_mode: terminal
  terminal_app: terminal
  terminal_keep_open: true
```

All commands accept `--config /path/to/config.yaml` and `--color auto|always|never`. Color is terminal-aware by default, `NO_COLOR=1` disables auto color, and JSON output stays plain.

## Workflow

```bash
syoko scan
syoko digest --limit 5 --limit-pages 3 --mock-llm
syoko index
syoko search "gamma attention" --limit 5
syoko ask "What mechanisms are proposed for tACS effects on attention?"
```

Use `--mock-llm` for plumbing tests. Omit it for real Hermes metadata and TLDR enrichment. By default, real Hermes calls open a visible Terminal.app window; set `hermes.output_mode: inline` for headless or test runs.

## Commands

`syoko scan` inventories PDFs, ignores non-PDF files, assigns stable `paper_id`s, and logs exact duplicates.

`syoko digest` creates per-paper artifacts under `data/extracted/{paper_id}/`: `paragraphs.jsonl`, `full_text.txt`, `metadata.json`, `tldr.md`, and `status.json`. It also maintains the compact metadata ToC at `data/ToC.jsonl` after each metadata artifact verifies. During real Hermes enrichment, quota/auth/billing failures stop the run immediately so later papers are not marked with repeated provider failures.

With `hermes.output_mode: terminal`, one Terminal.app window opens per digest run. Hermes runs there with native output, while the original `syoko` terminal keeps showing only digest milestones and final status.

`syoko index` rebuilds `data/search/syoko.sqlite` for internal TLDR and paragraph retrieval. Metadata search uses Hermes over `data/ToC.jsonl` instead of SQLite.

`syoko search "..." --layer metadata|tldr|paragraph|all` searches the corpus by running the cascade until the requested layer. Every search stage returns candidate papers only: metadata search asks Hermes to judge ToC candidates, TLDR rerank asks Hermes to read candidate TLDR files, and paragraph search asks Hermes to read deeper paragraph/full-text artifacts before choosing final paper ids. `paragraph` is the default and is equivalent to `all`. Add `--json` for Hermes-friendly structured output.

`syoko ask "..."` creates a draft in `data/questions/` with selected-paper and source-evidence sections plus the shared Hermes lineage command.

`syoko dedupe` writes `data/index/dedupe_report.jsonl` and never deletes files.

`syoko status` shows inventory, digest, verification, and search DB health.

`syoko reset-data --yes` deletes and recreates generated project data only:

```text
data/index
data/extracted
data/search
data/questions
data/hermes_runs
```

It refuses suspicious paths and never deletes `papers_dir`.

## Hermes

Real enrichment reuses the configured session lineage:

```bash
hermes chat --continue syoko --query "Populate the question draft created by syoko using the search cascade."
```

Hermes may show the live continuation as `syoko #N` after automatic context compaction. That is expected: the numbered session is the current tip of the same logical `syoko` lineage, not an overwrite of earlier history.

Terminal logs and per-step exit markers are written under `data/hermes_runs/{run_id}/`. They are generated data and are removed by `syoko reset-data --yes`.

Artifacts remain the source of truth; Hermes memory is helpful context, not a replacement for reading extracted files.

## Tests

```bash
python3 -m py_compile syoko/*.py
python3 -m unittest discover -s tests -v
```
