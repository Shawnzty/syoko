from __future__ import annotations

import json
from datetime import datetime

from .config import Config
from .digest import read_status
from .scan import read_jsonl


def collect_status(config: Config) -> dict:
    papers = read_jsonl(config.storage_path("paper_index"))
    counts = {
        "papers_in_inventory": len(papers),
        "text_extracted": 0,
        "metadata_done": 0,
        "tldr_done": 0,
        "text_extraction_failures": 0,
        "metadata_failures": 0,
        "tldr_failures": 0,
        "verification_failures": 0,
    }
    for row in papers:
        status = read_status(config, row["paper_id"])
        for key in ("text_extracted", "metadata_done", "tldr_done"):
            if status.get(key, {}).get("done"):
                counts[key] += 1
            if status.get(key, {}).get("error"):
                counts["verification_failures"] += 1
                if key == "text_extracted":
                    counts["text_extraction_failures"] += 1
                elif key == "metadata_done":
                    counts["metadata_failures"] += 1
                elif key == "tldr_done":
                    counts["tldr_failures"] += 1
    failure_log = config.storage_path("extracted_dir") / "_digest_failures.jsonl"
    counts["digest_failures_logged"] = len(read_jsonl(failure_log)) if failure_log.exists() else 0

    db_path = config.storage_path("search_db")
    if db_path.exists():
        stat = db_path.stat()
        counts["search_db_size"] = stat.st_size
        counts["search_db_modified"] = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
    else:
        counts["search_db_size"] = 0
        counts["search_db_modified"] = None
    return counts


def format_status(status: dict) -> str:
    return json.dumps(status, indent=2, sort_keys=True)
