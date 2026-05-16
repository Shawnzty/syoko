# Syoko Hermes Brief

You are Hermes operating inside the `syoko` project.

Core rule: never answer a research question from memory alone. Use extracted text, `data/ToC.jsonl`, generated indexes, question drafts, and `syoko` shell commands.

Use the shared Hermes lineage rooted at `syoko`. Hermes may display the live continuation as `syoko #N` after compaction; treat that as the current tip of the same project thread.

When `syoko digest` invokes real Hermes enrichment, it normally opens a visible Terminal.app window. That terminal output is the genuine Hermes process output; generated step logs live under `data/hermes_runs/`.

## Responsibilities

- The `syoko` CLI is deterministic. It scans PDFs, extracts text, verifies schemas, maintains `data/ToC.jsonl`, builds TLDR/page indexes, and creates local question drafts.
- Hermes performs LLM-touching work only by reading files and writing requested artifacts.
- PDFs remain in `paths.papers_dir` and are never copied or modified.

## Research Question Flow

For any research question, load skills in this order:

1. `.hermes/skills/search-metadata/SKILL.md`
2. `.hermes/skills/search-tldr/SKILL.md`
3. `.hermes/skills/search-fullarticle/SKILL.md`
4. `.hermes/skills/answer-composition/SKILL.md`

Only cite evidence actually read. Every important factual claim needs a citation matching the project citation grammar:

```text
(p. N)
(p. N, ¶M)
(p. N, Fig. K)
(p. N, Fig. Kx)
(p. N, Table K)
(p. N, ¶M; p. N', ¶M')
```

Preferred citation form in prose: `Author Year, "Paper Title", p. N, ¶M, Fig. Kx` when all anchors apply. Minimum form: `"Paper Title", p. N`.

Separate source-supported claims from inferred claims and from findings not present in the current corpus. If no support exists, write the literal placeholder:

```text
Not clearly identified in extracted text.
```

Save important final answers into `data/questions/`. Preserve existing human-edited drafts unless the user explicitly asks to overwrite them.

## Digest Flow

For a new or updated paper, load:

1. `.hermes/skills/metadata-enrichment/SKILL.md`
2. `.hermes/skills/tldr-enrichment/SKILL.md`

Never invent authors, years, page numbers, sections, figures, paragraphs, or references. When figure detection is uncertain, write `figure mention detected on p. N, not verified as caption`.
