from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ask import create_question_draft
from .config import ConfigError, load_config
from .dedupe import run_dedupe
from .digest import run_digest
from .reset_data import reset_data
from .scan import scan_papers
from .search_index import build_index, search
from .status import collect_status, format_status
from .termstyle import configure_color, fail_text, ok_text, paint, paper_text, path_text, warn_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="syoko", description="Build and query a local PDF paper research corpus.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="Colorize human-readable output")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser("scan", help="Inventory PDFs and dedupe by file hash")
    scan_parser.add_argument("--papers-dir", default=None, help="Override paths.papers_dir")

    digest_parser = subparsers.add_parser("digest", help="Extract text and run Hermes enrichment")
    digest_parser.add_argument("--limit", type=int, default=None)
    digest_parser.add_argument("--limit-pages", type=int, default=None)
    digest_parser.add_argument("--only", choices=("extract", "metadata", "tldr"), default=None)
    digest_parser.add_argument("--force", action="store_true")
    digest_parser.add_argument("--mock-llm", action="store_true", help=argparse.SUPPRESS)

    subparsers.add_parser("index", help="Rebuild SQLite FTS search index")

    search_parser = subparsers.add_parser("search", help="Run the metadata, TLDR, or paragraph search cascade")
    search_parser.add_argument("query")
    search_parser.add_argument("--layer", choices=("metadata", "tldr", "paragraph", "all"), default="paragraph")
    search_parser.add_argument("--limit", type=int, default=None)
    search_parser.add_argument("--paper-id", default=None, help="Restrict cascade search to one paper_id")
    search_parser.add_argument("--json", action="store_true", dest="as_json")

    ask_parser = subparsers.add_parser("ask", help="Create a local question draft")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--length", choices=("brief", "standard", "deep"), default=None)
    ask_parser.add_argument("--limit", type=int, default=None)
    ask_parser.add_argument("--evidence-from", type=Path, default=None)

    subparsers.add_parser("dedupe", help="Report likely duplicate papers after enrichment")
    reset_parser = subparsers.add_parser("reset-data", help="Erase generated project data under ./data")
    reset_parser.add_argument("--yes", action="store_true", help="Required confirmation")
    subparsers.add_parser("status", help="Show inventory, digest, and search health")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_color(args.color, stream=sys.stderr if args.command == "digest" else sys.stdout)
    try:
        config = load_config(args.config)
        if args.command == "scan":
            papers_dir = Path(args.papers_dir).expanduser().resolve() if args.papers_dir else None
            rows = scan_papers(config, papers_dir=papers_dir)
            print(summary_line("scan", "unique", len(rows), "index", config.storage_path("paper_index")))
        elif args.command == "digest":
            result = run_digest(config, limit=args.limit, limit_pages=args.limit_pages, only=args.only, force=args.force, mock_llm=args.mock_llm)
            if result.get("stopped_early"):
                attempted = result.get("attempted_enrichment", result["processed"])
                print(
                    summary_line(
                        "digest stopped",
                        "attempted",
                        f"{attempted}/{result['processed']}",
                        "failures",
                        result["failures"],
                        status="fail",
                    )
                )
            else:
                status = "success" if not result["failures"] else "warning"
                print(summary_line("digest complete", "papers", result["processed"], "failures", result["failures"], status=status))
            if result["failures"]:
                print(
                    summary_line(
                        "failures",
                        "log",
                        config.storage_path("extracted_dir") / "_digest_failures.jsonl",
                        status="warning",
                    ),
                    file=sys.stderr,
                )
        elif args.command == "index":
            result = build_index(config)
            print(summary_line("index", "papers", result["papers"], "db", config.storage_path("search_db")))
        elif args.command == "search":
            results = search(config, args.query, layer=args.layer, limit=args.limit, paper_id=args.paper_id)
            if args.as_json:
                print(json.dumps(results, ensure_ascii=False, indent=2))
            else:
                print_search_results(results)
        elif args.command == "ask":
            path = create_question_draft(config, args.question, length=args.length, limit=args.limit, evidence_from=args.evidence_from)
            print(summary_line("ask", "draft", path))
        elif args.command == "dedupe":
            result = run_dedupe(config)
            print(summary_line("dedupe", "reports", result["reports"], "file", config.storage_path("paper_index").parent / "dedupe_report.jsonl"))
        elif args.command == "reset-data":
            result = reset_data(config, yes=args.yes)
            print(summary_line("reset-data", "data", result["data_dir"]))
        elif args.command == "status":
            print(format_status(collect_status(config)))
        else:
            parser.error(f"Unknown command: {args.command}")
    except (ConfigError, RuntimeError, ValueError, OSError) as exc:
        print(f"syoko: error: {exc}", file=sys.stderr)
        return 1
    return 0


def summary_line(title: str, *fields: object, status: str = "success") -> str:
    if status == "fail":
        prefix = fail_text("FAIL")
    elif status == "warning":
        prefix = warn_text("WARN")
    else:
        prefix = ok_text("OK")
    parts = [prefix, paint(title, "bold")]
    for idx in range(0, len(fields), 2):
        key = fields[idx]
        value = fields[idx + 1] if idx + 1 < len(fields) else ""
        parts.append(f"{paint(key, 'dim')} {format_value(value)}")
    return " | ".join(parts)


def format_value(value: object) -> str:
    text = str(value)
    if "/" in text:
        return path_text(text)
    if text.isdigit():
        return paint(text, "cyan")
    return paint(text, "cyan")


def print_search_results(results: list[dict] | dict[str, list[dict]]) -> None:
    if isinstance(results, dict):
        print_search_cascade(results)
        return
    if not results:
        print(summary_line("search", "results", 0, status="warning"))
        return
    print_search_rows(results)


def print_search_cascade(results: dict[str, list[dict]]) -> None:
    groups = (
        ("Metadata", results.get("metadata_candidates", [])),
        ("TLDR rerank", results.get("tldr_candidates", [])),
        ("Paragraph candidates", results.get("paragraph_candidates", [])),
    )
    if not any(rows for _label, rows in groups):
        print(summary_line("search cascade", "results", 0, status="warning"))
        return
    for label, rows in groups:
        print(summary_line(label, "results", len(rows)))
        print_search_rows(rows)


def print_search_rows(results: list[dict]) -> None:
    for idx, row in enumerate(results, start=1):
        anchor = ""
        if row.get("page"):
            anchor = f" p. {row['page']}"
            if row.get("para"):
                anchor += f", ¶{row['para']}"
        section = f" [{row['section_guess']}]" if row.get("section_guess") else ""
        refs = f" refs={', '.join(row['figure_refs'])}" if row.get("figure_refs") else ""
        title = row["title"] or row["paper_id"]
        print(f"{paint(str(idx) + '.', 'bold')} {paint(title, 'bold')} ({paper_text(row['paper_id'])}){paint(anchor, 'yellow')}{paint(section, 'magenta')}{paint(refs, 'dim')}")
        print(f"   {row.get('reason') or row.get('snippet') or ''}")


if __name__ == "__main__":
    raise SystemExit(main())
