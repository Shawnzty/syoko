from __future__ import annotations

import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .digest import HermesTerminalSession, _hermes_output_mode, run_hermes_step
from .scan import read_jsonl
from .toc import read_toc, toc_display_path, toc_path
from .verify import extract_sections, parse_frontmatter


def build_index(config: Config) -> dict[str, int]:
    config.ensure_storage_dirs()
    db_path = config.storage_path("search_db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    extracted_dir = config.storage_path("extracted_dir")

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            DROP TABLE IF EXISTS papers;
            DROP TABLE IF EXISTS tldr_fts;
            DROP TABLE IF EXISTS paragraphs_fts;

            CREATE TABLE papers (
              paper_id TEXT PRIMARY KEY,
              title TEXT,
              year TEXT,
              authors_json TEXT,
              document_type TEXT,
              venue TEXT,
              doi TEXT,
              source_pdf TEXT,
              metadata_path TEXT,
              tldr_path TEXT,
              paragraphs_path TEXT,
              splitter_version TEXT,
              tldr_done INTEGER,
              metadata_done INTEGER,
              text_extracted INTEGER
            );

            CREATE VIRTUAL TABLE tldr_fts USING fts5(
              paper_id UNINDEXED,
              section UNINDEXED,
              content,
              tokenize = 'porter unicode61'
            );

            CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
              paper_id UNINDEXED,
              page UNINDEXED, para UNINDEXED,
              section_guess UNINDEXED, figure_refs UNINDEXED,
              text,
              tokenize = 'porter unicode61'
            );
            """
        )
        with conn:
            for paper_dir in sorted(path for path in extracted_dir.iterdir() if path.is_dir()):
                metadata_path = paper_dir / "metadata.json"
                if not metadata_path.exists():
                    continue
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                paths = metadata.get("paths", {})
                digest_status = metadata.get("digest_status", {})
                conn.execute(
                    """
                    INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        metadata["paper_id"],
                        metadata.get("title"),
                        metadata.get("year"),
                        json.dumps(metadata.get("authors", []), ensure_ascii=False),
                        metadata.get("document_type"),
                        metadata.get("venue"),
                        metadata.get("doi"),
                        paths.get("source_pdf"),
                        paths.get("metadata"),
                        paths.get("tldr"),
                        paths.get("paragraphs"),
                        metadata.get("splitter_version"),
                        int(bool(digest_status.get("tldr_done", {}).get("done"))),
                        int(bool(digest_status.get("metadata_done", {}).get("done"))),
                        int(bool(digest_status.get("text_extracted", {}).get("done"))),
                    ),
                )
                _index_tldr(conn, metadata["paper_id"], paper_dir / "tldr.md")
                _index_paragraphs(conn, paper_dir / "paragraphs.jsonl")
    finally:
        conn.close()

    return {"papers": _count_papers_with_metadata(extracted_dir)}


def search(
    config: Config,
    query: str,
    layer: str = "paragraph",
    limit: int | None = None,
    paper_id: str | None = None,
) -> list[dict[str, Any]] | dict[str, list[dict[str, Any]]]:
    if layer not in {"metadata", "tldr", "paragraph", "all"}:
        raise ValueError(f"Unknown search layer: {layer}")
    if _hermes_output_mode(config) != "terminal":
        return _search_with_runner(config, query, layer, limit, paper_id, None)

    hermes_runner: HermesTerminalSession | None = None

    def get_hermes_runner() -> HermesTerminalSession:
        nonlocal hermes_runner
        if hermes_runner is None:
            hermes_runner = HermesTerminalSession(config, config.project_root)
        return hermes_runner

    try:
        return _search_with_runner(config, query, layer, limit, paper_id, get_hermes_runner)
    finally:
        if hermes_runner is not None:
            hermes_runner.close()


def _search_with_runner(
    config: Config,
    query: str,
    layer: str,
    limit: int | None,
    paper_id: str | None,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None,
) -> list[dict[str, Any]] | dict[str, list[dict[str, Any]]]:
    if layer == "metadata":
        limit = int(limit or config.get("cascade", "stage1_recall_floor", 50))
        return _search_metadata_with_hermes(config, query, limit, paper_id, hermes_runner_factory)
    if layer == "tldr":
        return _search_until_tldr(config, query, limit, paper_id, hermes_runner_factory)
    if layer in ("paragraph", "all"):
        return _search_until_paragraph(config, query, limit, paper_id, hermes_runner_factory)
    raise AssertionError(f"Unhandled search layer: {layer}")


def sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    return " ".join(tokens)


def _search_metadata_with_hermes(
    config: Config,
    query: str,
    limit: int,
    paper_id: str | None,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None = None,
) -> list[dict[str, Any]]:
    toc = read_toc(config)
    if not toc:
        raise RuntimeError(f"Metadata ToC not found or empty at {toc_path(config)}. Run `syoko digest` first.")
    output_path = config.project_root / "data" / "search" / f"metadata-search-{uuid.uuid4().hex[:12]}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    restriction = f"Only consider paper_id `{paper_id}`." if paper_id else "Consider every paper in the ToC."
    prompt = (
        f"Use `{toc_display_path()}` as the complete metadata table of contents for Syoko's library. "
        f"Select up to {limit} candidate papers for this research question: {json.dumps(query, ensure_ascii=False)}. "
        f"{restriction} Write only a valid JSON array to `{_project_relative(config, output_path)}`. "
        "Each object must include only: paper_id, title, score from 1 to 5, and reason. "
        "Use only paper_id values present in the ToC. Do not write markdown."
    )
    _run_search_hermes_step("search-metadata", prompt, config, hermes_runner_factory)
    if not output_path.exists():
        raise RuntimeError(f"Hermes metadata search did not write {output_path}.")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    return _normalize_metadata_candidates(payload, toc, limit)


def _search_tldr_with_hermes(
    config: Config,
    query: str,
    metadata_candidates: list[dict[str, Any]],
    limit: int,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None = None,
) -> list[dict[str, Any]]:
    if not metadata_candidates:
        return []
    output_path = config.project_root / "data" / "search" / f"tldr-search-{uuid.uuid4().hex[:12]}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_ids = [row["paper_id"] for row in metadata_candidates if row.get("paper_id")]
    prompt = (
        "Use the Stage 1 candidate paper_ids below as the complete candidate set for Syoko Stage 2. "
        f"Research question: {json.dumps(query, ensure_ascii=False)}. "
        f"Candidate paper_ids: {json.dumps(candidate_ids, ensure_ascii=False)}. "
        "Read only each candidate's `data/extracted/{paper_id}/tldr.md`. "
        f"Select up to {limit} candidate papers and write only a valid JSON array to `{_project_relative(config, output_path)}`. "
        "Each object must include only: paper_id, title, score from 1 to 5, and reason. "
        "Use only the provided paper_id values. Do not write markdown."
    )
    _run_search_hermes_step("search-tldr", prompt, config, hermes_runner_factory)
    if not output_path.exists():
        raise RuntimeError(f"Hermes TLDR search did not write {output_path}.")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    return _normalize_tldr_candidates(payload, metadata_candidates, limit)


def _search_until_tldr(
    config: Config,
    query: str,
    limit: int | None,
    paper_id: str | None,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    stage1_limit = int(config.get("cascade", "stage1_recall_floor", 50))
    stage2_limit = int(limit or config.get("cascade", "stage2_recall_floor", 15))
    metadata_candidates = _search_metadata_with_hermes(config, query, stage1_limit, paper_id, hermes_runner_factory)
    tldr_candidates = _search_tldr_with_hermes(config, query, metadata_candidates, stage2_limit, hermes_runner_factory)
    return {
        "metadata_candidates": metadata_candidates,
        "tldr_candidates": tldr_candidates,
    }


def _search_until_paragraph(
    config: Config,
    query: str,
    limit: int | None,
    paper_id: str | None,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    stage3_limit = int(limit or config.get("cascade", "stage3_recall_floor", 5))
    cascade = _search_until_tldr(config, query, None, paper_id, hermes_runner_factory)
    paragraph_candidates = _search_paragraph_candidates_for_papers(config, query, cascade["tldr_candidates"], max(stage3_limit * 5, 20))
    paragraph_candidates = _search_paragraph_with_hermes(
        config,
        query,
        cascade["tldr_candidates"],
        paragraph_candidates,
        stage3_limit,
        hermes_runner_factory,
    )
    return {
        "metadata_candidates": cascade["metadata_candidates"],
        "tldr_candidates": cascade["tldr_candidates"],
        "paragraph_candidates": paragraph_candidates,
    }


def _search_tldr(conn: sqlite3.Connection, query: str, limit: int, paper_id: str | None) -> list[dict[str, Any]]:
    where = "tldr_fts MATCH ?"
    params: list[Any] = [query]
    if paper_id:
        where += " AND tldr_fts.paper_id = ?"
        params.append(paper_id)
    params.append(limit)
    return _rows(
        conn.execute(
            f"""
            SELECT 'tldr' AS layer, tldr_fts.paper_id, NULL AS page, NULL AS para,
                   tldr_fts.section AS section_guess, NULL AS figure_refs, bm25(tldr_fts) AS score,
                   snippet(tldr_fts, 2, '[', ']', '...', 18) AS snippet, papers.title, papers.year
            FROM tldr_fts LEFT JOIN papers ON papers.paper_id = tldr_fts.paper_id
            WHERE {where}
            ORDER BY score
            LIMIT ?
            """,
            params,
        )
    )


def _search_paragraphs(conn: sqlite3.Connection, query: str, limit: int, paper_id: str | None) -> list[dict[str, Any]]:
    where = "paragraphs_fts MATCH ?"
    params: list[Any] = [query]
    if paper_id:
        where += " AND paragraphs_fts.paper_id = ?"
        params.append(paper_id)
    params.append(limit)
    return _rows(
        conn.execute(
            f"""
            SELECT 'paragraph' AS layer, paragraphs_fts.paper_id, paragraphs_fts.page, paragraphs_fts.para,
                   paragraphs_fts.section_guess, paragraphs_fts.figure_refs, bm25(paragraphs_fts) AS score,
                   snippet(paragraphs_fts, 5, '[', ']', '...', 18) AS snippet, papers.title, papers.year
            FROM paragraphs_fts LEFT JOIN papers ON papers.paper_id = paragraphs_fts.paper_id
            WHERE {where}
            ORDER BY score
            LIMIT ?
            """,
            params,
        )
    )


def _search_paragraph_candidates_for_papers(config: Config, query: str, candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    paper_ids = [row["paper_id"] for row in candidates if row.get("paper_id")]
    if not paper_ids:
        return []
    fts_query = sanitize_fts_query(query)
    if not fts_query:
        return []
    db_path = config.storage_path("search_db")
    if not db_path.exists():
        raise RuntimeError("Search DB not found. Run `syoko index` first.")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ", ".join("?" for _ in paper_ids)
        return _rows(
            conn.execute(
                f"""
                SELECT 'paragraph' AS layer, paragraphs_fts.paper_id, paragraphs_fts.page, paragraphs_fts.para,
                       paragraphs_fts.section_guess, paragraphs_fts.figure_refs, bm25(paragraphs_fts) AS score,
                       snippet(paragraphs_fts, 5, '[', ']', '...', 18) AS snippet, papers.title, papers.year
                FROM paragraphs_fts LEFT JOIN papers ON papers.paper_id = paragraphs_fts.paper_id
                WHERE paragraphs_fts MATCH ? AND paragraphs_fts.paper_id IN ({placeholders})
                ORDER BY score
                LIMIT ?
                """,
                [fts_query, *paper_ids, limit],
            )
        )
    finally:
        conn.close()


def _search_paragraph_with_hermes(
    config: Config,
    query: str,
    tldr_candidates: list[dict[str, Any]],
    paragraph_candidates: list[dict[str, Any]],
    limit: int,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None = None,
) -> list[dict[str, Any]]:
    if not tldr_candidates:
        return []
    output_dir = config.project_root / "data" / "search"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = output_dir / f"paragraph-candidates-{uuid.uuid4().hex[:12]}.json"
    output_path = output_dir / f"paragraph-search-{uuid.uuid4().hex[:12]}.json"
    candidates_path.write_text(json.dumps(paragraph_candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    candidate_ids = [row["paper_id"] for row in tldr_candidates if row.get("paper_id")]
    prompt = (
        "Use the Stage 2 paper_ids as the complete candidate set for Syoko Stage 3. "
        f"Research question: {json.dumps(query, ensure_ascii=False)}. "
        f"Stage 2 paper_ids: {json.dumps(candidate_ids, ensure_ascii=False)}. "
        f"Read optional scoped paragraph hints from `{_project_relative(config, candidates_path)}` and, as needed, "
        "`data/extracted/{paper_id}/paragraphs.jsonl` or `data/extracted/{paper_id}/full_text.txt` for those same paper_ids. "
        f"Select up to {limit} final candidate papers and write only a valid JSON array to `{_project_relative(config, output_path)}`. "
        "Each object must include only: paper_id, title, score from 1 to 5, and reason. "
        "Use only the provided paper_id values. Do not write markdown."
    )
    _run_search_hermes_step("search-fullarticle", prompt, config, hermes_runner_factory)
    if not output_path.exists():
        raise RuntimeError(f"Hermes paragraph search did not write {output_path}.")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    return _normalize_stage_candidates(payload, tldr_candidates, "Hermes paragraph search output", limit)


def _run_search_hermes_step(
    skill: str,
    prompt: str,
    config: Config,
    hermes_runner_factory: Callable[[], HermesTerminalSession] | None,
) -> None:
    if hermes_runner_factory is None:
        run_hermes_step(skill, prompt, config.project_root, config)
        return
    run_hermes_step(skill, prompt, config.project_root, config, hermes_runner=hermes_runner_factory())


def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    rows = []
    for row in cursor.fetchall():
        item = dict(row)
        if item.get("figure_refs"):
            try:
                item["figure_refs"] = json.loads(item["figure_refs"])
            except json.JSONDecodeError:
                item["figure_refs"] = []
        rows.append(item)
    return rows


def _index_tldr(conn: sqlite3.Connection, paper_id: str, tldr_path: Path) -> None:
    if not tldr_path.exists():
        return
    try:
        _frontmatter, body = parse_frontmatter(tldr_path.read_text(encoding="utf-8"))
        sections = extract_sections(body)
    except Exception:  # noqa: BLE001 - bad TLDR should not block index rebuild.
        return
    for section, (_pos, content) in sections.items():
        conn.execute("INSERT INTO tldr_fts VALUES (?, ?, ?)", (paper_id, section, content))


def _index_paragraphs(conn: sqlite3.Connection, paragraphs_path: Path) -> None:
    for row in read_jsonl(paragraphs_path):
        conn.execute(
            "INSERT INTO paragraphs_fts VALUES (?, ?, ?, ?, ?, ?)",
            (
                row["paper_id"],
                str(row["page"]),
                str(row["para"]),
                row.get("section_guess") or "",
                json.dumps(row.get("figure_refs", []), ensure_ascii=False),
                row["text"],
            ),
        )


def _normalize_metadata_candidates(payload: Any, toc: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    candidates = _candidate_list(payload)
    if candidates is None:
        raise RuntimeError("Hermes metadata search output must be a JSON array or an object with candidates/results.")
    toc_by_id = {row["paper_id"]: row for row in toc if row.get("paper_id")}
    rows: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        paper_id = item.get("paper_id")
        if not paper_id or paper_id not in toc_by_id:
            continue
        toc_row = toc_by_id[paper_id]
        rows.append(
            {
                "paper_id": paper_id,
                "title": item.get("title") or toc_row.get("title"),
                "score": item.get("score"),
                "reason": _reason(item),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _normalize_tldr_candidates(payload: Any, metadata_candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return _normalize_stage_candidates(payload, metadata_candidates, "Hermes TLDR search output", limit)


def _normalize_stage_candidates(payload: Any, prior_candidates: list[dict[str, Any]], error_prefix: str, limit: int) -> list[dict[str, Any]]:
    candidates = _candidate_list(payload)
    if candidates is None:
        raise RuntimeError(f"{error_prefix} must be a JSON array or an object with candidates/results.")
    candidates_by_id = {row["paper_id"]: row for row in prior_candidates if row.get("paper_id")}
    rows: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        paper_id = item.get("paper_id")
        if not paper_id or paper_id not in candidates_by_id:
            continue
        prior = candidates_by_id[paper_id]
        rows.append(
            {
                "paper_id": paper_id,
                "title": item.get("title") or prior.get("title"),
                "score": item.get("score"),
                "reason": _reason(item),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _candidate_list(payload: Any) -> list[Any] | None:
    candidates = payload.get("candidates", payload.get("results", [])) if isinstance(payload, dict) else payload
    return candidates if isinstance(candidates, list) else None


def _reason(item: dict[str, Any]) -> str:
    return item.get("reason") or item.get("snippet") or item.get("why_relevant") or item.get("justification") or ""


def _project_relative(config: Config, path: Path) -> str:
    try:
        return str(path.relative_to(config.project_root))
    except ValueError:
        return str(path)


def _count_papers_with_metadata(extracted_dir: Path) -> int:
    return sum(1 for paper_dir in extracted_dir.iterdir() if paper_dir.is_dir() and (paper_dir / "metadata.json").exists())
