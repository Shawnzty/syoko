from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import Config
from .scan import slugify


def create_question_draft(
    config: Config,
    question: str,
    length: str | None = None,
    limit: int | None = None,
    evidence_from: Path | None = None,
) -> Path:
    outputs = config.storage_path("question_dir")
    outputs.mkdir(parents=True, exist_ok=True)
    length = length or config.get("ask", "default_length", "standard")
    date_format = config.get("ask", "answer_filename_date_format", "%Y-%m-%d")
    created = datetime.now().strftime(date_format)
    base = f"{created}-{slugify(question)[:80] or 'question'}"
    path = _unique_path(outputs / f"{base}.md")
    evidence = "[]"
    if evidence_from:
        evidence = json.dumps(json.loads(evidence_from.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)
    escaped_question = question.replace('"', '\\"')
    hermes_session = str(config.get("hermes", "session_name", "syoko") or "syoko")
    content = f"""---
type: question
question: "{escaped_question}"
created: {created}
length: {length}
limit: {limit if limit is not None else config.get("cascade", "stage3_recall_floor", 5)}
status: draft
---

# Question

{question}

# Short answer

Draft pending.

# Main findings

Pending.

# Selected papers

```json
{evidence}
```

# Hermes command

This uses the shared Hermes session lineage rooted at `{hermes_session}`. Hermes may display the current live continuation as `{hermes_session} #N` after context compaction. `syoko digest` opens Terminal.app for real Hermes enrichment by default; this command is the manual equivalent for question work.

```bash
hermes chat --continue {hermes_session} --query "Populate this question draft using the syoko search cascade."
```

# Source evidence read

Pending. During answer composition, read the selected papers' TLDR, paragraphs, and full text as needed, then record the specific cited evidence used.

# Inference vs evidence

- Source-supported: Pending.
- Inferred: Pending.
- Not found in current corpus: Pending.

# Follow-up searches

Pending.
"""
    path.write_text(content, encoding="utf-8")
    return path


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    for idx in range(2, 1000):
        candidate = path.with_name(f"{stem}-{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find available filename for {path}")
