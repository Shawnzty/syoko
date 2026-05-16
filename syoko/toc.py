from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Config
from .scan import read_jsonl, write_jsonl


TOC_RELATIVE_PATH = Path("data/ToC.jsonl")
TOC_ROW_KEYS = ("paper_id", "title", "abstract")


def toc_path(config: Config) -> Path:
    return config.project_root / TOC_RELATIVE_PATH


def toc_display_path() -> str:
    return str(TOC_RELATIVE_PATH)


def read_toc(config: Config) -> list[dict[str, Any]]:
    path = toc_path(config)
    if not path.exists():
        return []
    return read_jsonl(path)


def toc_contains(config: Config, paper_id: str) -> bool:
    return any(_is_current_toc_row(row, paper_id) for row in read_toc(config))


def upsert_toc_from_metadata(config: Config, metadata_path: Path) -> dict[str, Any]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    row = toc_row_from_metadata(metadata)
    path = toc_path(config)
    existing = read_toc(config)
    updated: list[dict[str, Any]] = []
    replaced = False
    for item in existing:
        if item.get("paper_id") == row["paper_id"]:
            updated.append(row)
            replaced = True
        else:
            updated.append(item)
    if not replaced:
        updated.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, updated)
    return row


def toc_row_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    paper_id = metadata["paper_id"]
    return {
        "paper_id": paper_id,
        "title": metadata.get("title") or paper_id,
        "abstract": metadata.get("abstract"),
    }


def _is_current_toc_row(row: dict[str, Any], paper_id: str) -> bool:
    return row.get("paper_id") == paper_id and set(row) == set(TOC_ROW_KEYS)
