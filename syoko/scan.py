from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import Config


YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


@dataclass(frozen=True)
class PaperIdInfo:
    paper_id: str
    source: str
    title_guess: str | None
    year: str | None


def scan_papers(config: Config, papers_dir: Path | None = None) -> list[dict]:
    root = papers_dir or config.papers_dir
    root = root.expanduser().resolve()
    config.ensure_storage_dirs()
    index_path = config.storage_path("paper_index")
    duplicates_path = index_path.parent / "duplicates.jsonl"
    index_path.parent.mkdir(parents=True, exist_ok=True)

    seen_sha: dict[str, dict] = {}
    seen_ids: set[str] = set()
    rows: list[dict] = []
    duplicates: list[dict] = []

    for pdf_path in _iter_pdfs(root):
        stat = pdf_path.stat()
        digest = sha256_file(pdf_path)
        relative = pdf_path.relative_to(root)
        if digest in seen_sha:
            duplicates.append(
                {
                    "sha256": digest,
                    "duplicate_path": str(pdf_path),
                    "original_path": seen_sha[digest]["absolute_path"],
                    "paper_id": seen_sha[digest]["paper_id"],
                }
            )
            continue

        id_info = choose_paper_id(pdf_path, digest)
        paper_id = id_info.paper_id
        if paper_id in seen_ids:
            paper_id = f"{paper_id}-{digest[:8]}"
        seen_ids.add(paper_id)

        row = {
            "paper_id": paper_id,
            "absolute_path": str(pdf_path),
            "relative_path": str(relative),
            "filename": pdf_path.name,
            "source_group": relative.parts[0] if len(relative.parts) > 1 else ".",
            "file_size": stat.st_size,
            "modified_time": stat.st_mtime,
            "sha256": digest,
            "title_guess": id_info.title_guess,
            "year": id_info.year,
            "paper_id_source": id_info.source,
            "status": "indexed",
        }
        rows.append(row)
        seen_sha[digest] = row

    write_jsonl(index_path, rows)
    write_jsonl(duplicates_path, duplicates)
    return rows


def choose_paper_id(
    pdf_path: Path,
    file_sha256: str | None = None,
    pdfinfo: dict[str, str] | None = None,
    first_page_text: str | None = None,
) -> PaperIdInfo:
    digest = file_sha256 or sha256_file(pdf_path)
    info = pdfinfo if pdfinfo is not None else read_pdfinfo(pdf_path)
    title = clean_title(info.get("Title")) if info else None
    author = info.get("Author") if info else None
    year = extract_year(" ".join(info.values())) if info else None
    if not year:
        year = extract_year(pdf_path.name)
    surname = first_author_surname(author)
    if title and surname and year:
        return PaperIdInfo(make_slug_id(surname, year, title), "pdfinfo", title, year)

    page_text = first_page_text if first_page_text is not None else read_first_page_text(pdf_path)
    fp_title, fp_author, fp_year = parse_first_page(page_text)
    if fp_title and fp_author and fp_year:
        return PaperIdInfo(make_slug_id(fp_author, fp_year, fp_title), "first_page", fp_title, fp_year)

    stem_slug = slugify(pdf_path.stem) or "paper"
    return PaperIdInfo(f"{stem_slug}-{digest[:8]}", "filename_hash", title or fp_title, year or fp_year)


def read_pdfinfo(pdf_path: Path) -> dict[str, str]:
    try:
        result = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode != 0:
        return {}
    parsed: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value:
            parsed[key.strip()] = value
    return parsed


def read_first_page_text(pdf_path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", "-f", "1", "-l", "1", str(pdf_path), "-"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def parse_first_page(text: str) -> tuple[str | None, str | None, str | None]:
    lines = [normalize_space(line) for line in text.splitlines()]
    lines = [line for line in lines if len(line) >= 3]
    year = extract_year(text)
    title: str | None = None
    author: str | None = None
    for idx, line in enumerate(lines[:12]):
        if len(line) < 12 or YEAR_RE.search(line):
            continue
        if looks_like_boilerplate(line):
            continue
        title = line
        for next_line in lines[idx + 1 : idx + 6]:
            if YEAR_RE.search(next_line) or looks_like_boilerplate(next_line):
                continue
            author = first_author_surname(next_line)
            if author:
                break
        break
    return title, author, year


def make_slug_id(surname: str, year: str, title: str) -> str:
    title_words = slug_words(title)[:3]
    title_part = "-".join(title_words) if title_words else "untitled"
    return "-".join(filter(None, [slugify(surname), year, title_part]))


def clean_title(value: str | None) -> str | None:
    if not value:
        return None
    title = normalize_space(value)
    if not title or title.lower() in {"untitled", "unknown", "none"}:
        return None
    if len(title) < 8:
        return None
    return title


def first_author_surname(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = normalize_space(value)
    if not cleaned:
        return None
    first = re.split(r"\s*(?:;|, and | and |\bet al\.?\b|&)\s*", cleaned, maxsplit=1, flags=re.I)[0]
    if "," in first:
        first = first.split(",", 1)[0]
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'`-]+", first)
    if not words:
        return None
    return words[-1]


def extract_year(value: str | None) -> str | None:
    if not value:
        return None
    match = YEAR_RE.search(value)
    return match.group(0) if match else None


def slug_words(value: str) -> list[str]:
    return [word for word in slugify(value).split("-") if word]


def slugify(value: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    ascii_text = ascii_text.lower()
    ascii_text = re.sub(r"[^a-z0-9]+", "-", ascii_text)
    return ascii_text.strip("-")


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def looks_like_boilerplate(line: str) -> bool:
    lowered = line.lower()
    markers = ("doi", "http", "www.", "copyright", "journal", "vol.", "issn", "arxiv")
    return any(marker in lowered for marker in markers)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_pdfs(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

