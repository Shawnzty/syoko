from __future__ import annotations

import json
import re
from collections import defaultdict

from .config import Config
from .scan import read_jsonl, slugify, write_jsonl


def run_dedupe(config: Config) -> dict[str, int]:
    reports: list[dict] = []
    duplicate_scan = config.storage_path("paper_index").parent / "duplicates.jsonl"
    for row in read_jsonl(duplicate_scan):
        reports.append({"type": "sha256", "key": row["sha256"], "paper_ids": [row["paper_id"]], "paths": [row["original_path"], row["duplicate_path"]]})

    metadata_items = []
    for paper_dir in sorted(path for path in config.storage_path("extracted_dir").iterdir() if path.is_dir()):
        metadata_path = paper_dir / "metadata.json"
        if metadata_path.exists():
            metadata_items.append(json.loads(metadata_path.read_text(encoding="utf-8")))

    doi_groups: dict[str, list[str]] = defaultdict(list)
    fuzzy_groups: dict[str, list[str]] = defaultdict(list)
    for metadata in metadata_items:
        paper_id = metadata["paper_id"]
        doi = metadata.get("doi")
        if doi:
            doi_groups[doi.lower()].append(paper_id)
        fuzzy_key = fuzzy_title_key(metadata)
        if fuzzy_key:
            fuzzy_groups[fuzzy_key].append(paper_id)

    for doi, paper_ids in doi_groups.items():
        if len(paper_ids) > 1:
            reports.append({"type": "doi", "key": doi, "paper_ids": paper_ids})
    for key, paper_ids in fuzzy_groups.items():
        if len(paper_ids) > 1:
            reports.append({"type": "fuzzy_author_year_title", "key": key, "paper_ids": paper_ids})

    report_path = config.storage_path("paper_index").parent / "dedupe_report.jsonl"
    write_jsonl(report_path, reports)
    return {"reports": len(reports)}


def fuzzy_title_key(metadata: dict) -> str | None:
    authors = metadata.get("authors") or []
    title = metadata.get("title")
    year = metadata.get("year")
    if not title or not year:
        return None
    surname = "unknown"
    if authors:
        first = authors[0]
        surname = re.split(r",|\s+", first.strip())[0]
    return f"{slugify(surname)}:{year}:{slugify(title)}"

