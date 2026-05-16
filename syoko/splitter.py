from __future__ import annotations

import re
import subprocess
from pathlib import Path


FIGURE_RE = re.compile(r"\bFig(?:ure)?s?\.?\s*(\d+)([a-z])?(?:\s*[-\u2013]\s*([a-z]))?", re.I)
TABLE_RE = re.compile(r"\bTable\s*(\d+)\b", re.I)
SECTION_NAMES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Background",
    "related work": "Related Work",
    "methods": "Methods",
    "materials and methods": "Materials and Methods",
    "results": "Results",
    "discussion": "Discussion",
    "conclusion": "Conclusion",
    "limitations": "Limitations",
    "references": "References",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
}


def extract_pages(pdf_path: Path, limit_pages: int | None = None) -> list[str]:
    args = ["pdftotext", "-layout"]
    if limit_pages:
        args.extend(["-f", "1", "-l", str(limit_pages)])
    args.extend([str(pdf_path), "-"])
    result = subprocess.run(args, check=False, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"pdftotext failed for {pdf_path}")
    pages = result.stdout.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def split_pdf_to_rows(pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
    pages = extract_pages(pdf_path, limit_pages=limit_pages)
    rows: list[dict] = []
    current_section: str | None = None
    full_text_parts: list[str] = []
    for page_num, page_text in enumerate(pages, start=1):
        page_rows, current_section = split_page(page_text, paper_id, page_num, current_section)
        rows.extend(page_rows)
        if page_rows:
            full_text_parts.append(f"\n\n[Page {page_num}]\n" + "\n\n".join(row["text"] for row in page_rows))
    return rows, "".join(full_text_parts).strip() + ("\n" if full_text_parts else "")


def split_page(
    page_text: str,
    paper_id: str,
    page_num: int,
    current_section: str | None = None,
) -> tuple[list[dict], str | None]:
    repaired = repair_hyphenation(page_text)
    chunks = re.split(r"\n\s*\n+", repaired)
    rows: list[dict] = []
    para_num = 0
    section = current_section
    for chunk in chunks:
        raw = chunk.strip()
        if not raw:
            continue
        detected = detect_section(raw)
        if detected:
            section = detected
        text = normalize_paragraph(raw)
        if len(text) < 20:
            continue
        para_num += 1
        rows.append(
            {
                "paper_id": paper_id,
                "page": page_num,
                "para": para_num,
                "section_guess": section,
                "figure_refs": detect_figure_refs(text),
                "text": text,
            }
        )
    return rows, section


def repair_hyphenation(text: str) -> str:
    return re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)


def normalize_paragraph(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def detect_figure_refs(text: str) -> list[str]:
    refs: list[str] = []
    for match in FIGURE_RE.finditer(text):
        number, letter, end_letter = match.group(1), match.group(2), match.group(3)
        if letter and end_letter:
            start_ord = ord(letter.lower())
            end_ord = ord(end_letter.lower())
            if start_ord <= end_ord and end_ord - start_ord <= 12:
                for code in range(start_ord, end_ord + 1):
                    refs.append(f"Fig. {number}{chr(code)}")
            else:
                refs.append(f"Fig. {number}{letter.lower()}")
        elif letter:
            refs.append(f"Fig. {number}{letter.lower()}")
        else:
            refs.append(f"Fig. {number}")
    for match in TABLE_RE.finditer(text):
        refs.append(f"Table {match.group(1)}")
    return list(dict.fromkeys(refs))


def detect_section(text: str) -> str | None:
    first_line = text.strip().splitlines()[0]
    normalized = re.sub(r"^\d+(?:\.\d+)*\s+", "", first_line.strip())
    normalized = re.sub(r"[:.\-]+$", "", normalized).strip()
    key = normalized.lower()
    if key in SECTION_NAMES:
        return SECTION_NAMES[key]
    for candidate, canonical in SECTION_NAMES.items():
        if key.startswith(candidate + " ") and candidate in {"abstract", "introduction"}:
            return canonical
    return None

