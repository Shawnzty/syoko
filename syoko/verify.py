from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml


CITATION_RE = re.compile(
    r"\(p\.\s*\d+(?:,\s*(?:¶\d+|Fig\.\s*\d+[a-z]?|Table\s*\d+))?"
    r"(?:;\s*p\.\s*\d+(?:,\s*(?:¶\d+|Fig\.\s*\d+[a-z]?|Table\s*\d+))?)*\)"
)
DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Z0-9]+$", re.I)
PLACEHOLDER = "Not clearly identified in extracted text."
DOCUMENT_TYPES = {
    "journal_article",
    "conference_paper",
    "preprint",
    "book",
    "chapter",
    "report",
    "thesis",
    "web",
    "other",
}
ABSTRACT_SOURCES = {"extracted", "summarized", "unavailable"}
TLDR_SECTIONS = [
    "One-sentence takeaway",
    "Context / motivation",
    "Methods summary",
    "Key results",
    "Discussion / interpretation",
    "Limitations",
    "Figures and tables",
    "Concepts",
    "Useful quotes",
    "Open questions",
    "Extraction quality",
]
CLAIM_SECTIONS = {
    "One-sentence takeaway",
    "Methods summary",
    "Key results",
    "Discussion / interpretation",
    "Limitations",
    "Useful quotes",
}


class VerificationError(ValueError):
    pass


def verify_metadata_file(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        verify_metadata(json.load(handle))


def verify_tldr_file(path: Path) -> None:
    verify_tldr(path.read_text(encoding="utf-8"))


def verify_metadata(data: dict[str, Any]) -> None:
    required = {
        "paper_id": str,
        "title": str,
        "authors": list,
        "year": (str, type(None)),
        "document_type": str,
        "abstract": (str, type(None)),
        "abstract_source": str,
        "paths": dict,
        "digest_status": dict,
        "paper_id_source": str,
        "splitter_version": str,
        "file_size": int,
        "modified_time": (int, float),
        "sha256": str,
    }
    for key, expected in required.items():
        if key not in data:
            raise VerificationError(f"metadata missing required field: {key}")
        if not isinstance(data[key], expected):
            raise VerificationError(f"metadata field {key} has wrong type")

    reject_empty_strings(data)
    if not data["paper_id"] or not data["title"]:
        raise VerificationError("metadata paper_id and title must be non-empty")
    if data["year"] is not None and not re.fullmatch(r"\d{4}", data["year"]):
        raise VerificationError("metadata year must be a 4-digit string or null")
    if data["document_type"] not in DOCUMENT_TYPES:
        raise VerificationError("metadata document_type is invalid")
    if data.get("doi") is not None and not DOI_RE.fullmatch(str(data["doi"])):
        raise VerificationError("metadata doi is invalid")
    if not all(isinstance(author, str) and author for author in data["authors"]):
        raise VerificationError("metadata authors must be a list of non-empty strings")
    if data["abstract_source"] not in ABSTRACT_SOURCES:
        raise VerificationError("metadata abstract_source is invalid")
    if data["abstract_source"] == "unavailable" and data["abstract"] is not None:
        raise VerificationError("unavailable abstract_source requires null abstract")
    if data["abstract_source"] != "unavailable" and not data["abstract"]:
        raise VerificationError("available abstract_source requires abstract text")
    for status_key in ("text_extracted", "metadata_done", "tldr_done"):
        if status_key not in data["digest_status"]:
            raise VerificationError(f"metadata digest_status missing {status_key}")


def verify_tldr(markdown: str) -> None:
    frontmatter, body = parse_frontmatter(markdown)
    required_keys = ("type", "paper_id", "title", "year", "authors", "document_type", "paths", "status", "splitter_version", "tags")
    for key in required_keys:
        if key not in frontmatter:
            raise VerificationError(f"tldr frontmatter missing {key}")
    sections = extract_sections(body)
    positions = []
    for heading in TLDR_SECTIONS:
        if heading not in sections:
            raise VerificationError(f"tldr missing section: {heading}")
        positions.append(sections[heading][0])
    if positions != sorted(positions):
        raise VerificationError("tldr sections are out of order")

    for heading in CLAIM_SECTIONS:
        content = sections[heading][1].strip()
        if content == PLACEHOLDER:
            continue
        if heading == "One-sentence takeaway" and not CITATION_RE.search(content):
            raise VerificationError("one-sentence takeaway needs a citation")
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and not CITATION_RE.search(stripped):
                raise VerificationError(f"claim bullet in {heading} missing citation")
            if stripped.startswith(">") and not CITATION_RE.search(stripped):
                raise VerificationError("quote missing citation")

    concepts = sections["Concepts"][1].strip()
    if concepts != PLACEHOLDER:
        for line in concepts.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("- "):
                raise VerificationError("concept entries must be plain Markdown bullets")

    figures = sections["Figures and tables"][1].strip()
    if figures != PLACEHOLDER:
        for line in figures.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and not re.search(r"(Fig\.|Table)\s*\d+[a-z]?, p\.\s*\d+", stripped):
                raise VerificationError("figure/table entries must include canonical anchor and page")


def parse_frontmatter(markdown: str) -> tuple[dict[str, Any], str]:
    if not markdown.startswith("---\n"):
        raise VerificationError("markdown missing YAML frontmatter")
    end = markdown.find("\n---", 4)
    if end == -1:
        raise VerificationError("markdown frontmatter not closed")
    raw = markdown[4:end]
    frontmatter = yaml.safe_load(raw) or {}
    if not isinstance(frontmatter, dict):
        raise VerificationError("frontmatter must parse to a mapping")
    return frontmatter, markdown[end + 4 :]


def extract_sections(body: str) -> dict[str, tuple[int, str]]:
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", body, flags=re.M))
    sections: dict[str, tuple[int, str]] = {}
    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sections[title] = (match.start(), body[start:end].strip())
    return sections


def reject_empty_strings(value: Any, path: str = "$") -> None:
    if isinstance(value, str) and value == "":
        raise VerificationError(f"empty string is not allowed at {path}")
    if isinstance(value, dict):
        for key, child in value.items():
            reject_empty_strings(child, f"{path}.{key}")
    if isinstance(value, list):
        for idx, child in enumerate(value):
            reject_empty_strings(child, f"{path}[{idx}]")
