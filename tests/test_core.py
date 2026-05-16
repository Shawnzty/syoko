from __future__ import annotations

import io
import json
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from syoko import cli as cli_mod
from syoko import digest as digest_mod
from syoko import search_index as search_mod
from syoko.ask import create_question_draft
from syoko.config import load_config
from syoko.dedupe import run_dedupe
from syoko.digest import run_digest, run_hermes_step
from syoko.reset_data import ResetDataError, reset_data
from syoko.scan import choose_paper_id, read_jsonl, scan_papers, write_jsonl
from syoko.search_index import build_index, search
from syoko.status import collect_status
from syoko.splitter import detect_figure_refs, split_page
from syoko.termstyle import configure_color, strip_ansi
from syoko.toc import read_toc, toc_path
from syoko.verify import CITATION_RE, VerificationError, verify_metadata_file, verify_tldr_file


class SyokoCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.papers = self.root / "papers"
        self.papers.mkdir()
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(
            yaml.safe_dump(
                {
                    "paths": {"project_root": str(self.root), "papers_dir": "papers"},
                    "storage": {
                        "paper_index": "data/index/papers.jsonl",
                        "extracted_dir": "data/extracted",
                        "search_db": "data/search/syoko.sqlite",
                        "question_dir": "data/questions",
                    },
                    "digest": {
                        "backend": "pdftotext",
                        "splitter_version": "v1",
                        "preserve_page_numbers": True,
                        "detect_sections": True,
                        "detect_figures_tables": True,
                        "parallel_extract_workers": 2,
                    },
                    "search": {"backend": "sqlite_fts5", "default_limit": 20},
                    "cascade": {"stage1_recall_floor": 50, "stage2_recall_floor": 15, "stage3_recall_floor": 5},
                    "ask": {
                        "save_answer_draft": True,
                        "require_paragraph_citations": True,
                        "default_length": "standard",
                        "answer_filename_date_format": "%Y-%m-%d",
                    },
                    "enrichment": {"metadata_model": None, "tldr_model": None},
                    "hermes": {
                        "session_name": "syoko",
                        "reuse_session": True,
                        "auto_create_session": True,
                        "output_mode": "inline",
                        "terminal_app": "terminal",
                        "terminal_keep_open": True,
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        self.config = load_config(self.config_path)

    def tearDown(self) -> None:
        configure_color("never")
        self.tmp.cleanup()

    def test_config_resolves_relative_paths_under_project_root(self) -> None:
        self.assertEqual(self.config.papers_dir, (self.root / "papers").resolve())
        self.assertEqual(self.config.storage_path("paper_index"), (self.root / "data/index/papers.jsonl").resolve())

    def test_scan_stable_inventory_and_sha_dedupe(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"same-content")
        (self.papers / "two.pdf").write_bytes(b"same-content")
        (self.papers / "notes.txt").write_text("ignore me", encoding="utf-8")
        rows = scan_papers(self.config)
        duplicates = read_jsonl(self.root / "data/index/duplicates.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "indexed")
        self.assertEqual(rows[0]["paper_id_source"], "filename_hash")
        self.assertEqual(len(duplicates), 1)

    def test_paper_id_algorithm_paths(self) -> None:
        pdf = self.papers / "fallback.pdf"
        pdf.write_bytes(b"abc")
        pdfinfo_id = choose_paper_id(
            pdf,
            "a" * 64,
            pdfinfo={"Title": "Noninvasive Deep Brain Stimulation", "Author": "Grossman, N.", "CreationDate": "2017"},
            first_page_text="",
        )
        first_page_id = choose_paper_id(
            pdf,
            "b" * 64,
            pdfinfo={},
            first_page_text="A Better Title For Testing\nAda Lovelace and Others\nPublished 2020",
        )
        fallback_id = choose_paper_id(pdf, "c" * 64, pdfinfo={}, first_page_text="")
        self.assertEqual(pdfinfo_id.source, "pdfinfo")
        self.assertTrue(pdfinfo_id.paper_id.startswith("grossman-2017-noninvasive-deep-brain"))
        self.assertEqual(first_page_id.source, "first_page")
        self.assertTrue(first_page_id.paper_id.startswith("lovelace-2020-a-better-title"))
        self.assertEqual(fallback_id.source, "filename_hash")
        self.assertTrue(fallback_id.paper_id.endswith("-cccccccc"))

    def test_splitter_repairs_hyphenation_sections_and_refs(self) -> None:
        text = "Results\n\nWe investiga-\nted gamma attention in Fig. 2b-d and Table 1 with enough text.\n\n12\n\nshort"
        rows, section = split_page(text, "paper-1", 4)
        self.assertEqual(section, "Results")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["section_guess"], "Results")
        self.assertIn("investigated", rows[0]["text"])
        self.assertEqual(rows[0]["figure_refs"], ["Fig. 2b", "Fig. 2c", "Fig. 2d", "Table 1"])
        self.assertEqual(detect_figure_refs("Figure 3 and Fig. 4a plus Table 2"), ["Fig. 3", "Fig. 4a", "Table 2"])

    def test_digest_verify_index_search_ask_and_dedupe(self) -> None:
        (self.papers / "attention.pdf").write_bytes(b"fake pdf")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]
        mock_rows = [
            {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": ["Fig. 1"],
                "text": "Gamma attention mechanisms are discussed with stimulation evidence in Fig. 1.",
            }
        ]
        with patch("syoko.digest.split_pdf_to_rows", return_value=(mock_rows, mock_rows[0]["text"])):
            result = run_digest(self.config, limit=1, limit_pages=1, mock_llm=True)
        self.assertEqual(result["failures"], 0)

        paper_dir = self.root / "data/extracted" / paper_id
        verify_metadata_file(paper_dir / "metadata.json")
        verify_tldr_file(paper_dir / "tldr.md")
        toc_rows = read_toc(self.config)
        self.assertEqual(len(toc_rows), 1)
        self.assertEqual(toc_rows[0]["paper_id"], paper_id)
        self.assertEqual(set(toc_rows[0]), {"paper_id", "title", "abstract"})

        build_index(self.config)
        with sqlite3.connect(self.config.storage_path("search_db")) as conn:
            table_names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertNotIn("metadata_fts", table_names)
        self.assertIn("tldr_fts", table_names)
        self.assertIn("paragraphs_fts", table_names)
        with sqlite3.connect(self.config.storage_path("search_db")) as conn:
            conn.row_factory = sqlite3.Row
            tldr_results = search_mod._search_tldr(conn, "gamma attention", 5, None)
            paragraph_results = search_mod._search_paragraphs(conn, "gamma attention", 5, None)
        self.assertEqual(paragraph_results[0]["paper_id"], paper_id)
        self.assertEqual(paragraph_results[0]["layer"], "paragraph")
        self.assertEqual(tldr_results[0]["paper_id"], paper_id)

        def fake_metadata_search(_skill: str, prompt: str, _cwd: Path, _config) -> None:
            match = re.search(r"`([^`]*metadata-search-[^`]+\.json)`", prompt)
            self.assertIsNotNone(match)
            output_path = self.root / match.group(1)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    [
                        {
                            "paper_id": paper_id,
                            "title": "Attention",
                            "score": 5,
                            "reason": "Title and abstract match gamma attention.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

        with patch("syoko.search_index.run_hermes_step", side_effect=fake_metadata_search):
            metadata_results = search(self.config, "gamma attention", layer="metadata", limit=5)
        self.assertEqual(metadata_results[0]["paper_id"], paper_id)
        self.assertEqual(metadata_results[0]["reason"], "Title and abstract match gamma attention.")

        evidence_path = self.root / "evidence.json"
        evidence_path.write_text(json.dumps([{"paper_id": paper_id, "page": 1, "para": 1}]), encoding="utf-8")
        draft_path = create_question_draft(self.config, "What about gamma attention?", evidence_from=evidence_path)
        self.assertEqual(draft_path.parent, (self.root / "data/questions").resolve())
        draft_text = draft_path.read_text(encoding="utf-8")
        self.assertIn('"paper_id"', draft_text)
        self.assertIn("# Selected papers", draft_text)
        self.assertIn("# Source evidence read", draft_text)
        self.assertIn("During answer composition", draft_text)
        self.assertIn("shared Hermes session lineage", draft_text)
        self.assertIn("hermes chat --continue syoko", draft_text)

        metadata = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
        metadata["doi"] = "10.1234/ABC.DEF"
        (paper_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        other = self.root / "data/extracted/other-paper"
        other.mkdir()
        metadata["paper_id"] = "other-paper"
        metadata["paths"]["metadata"] = "data/extracted/other-paper/metadata.json"
        metadata["title"] = "Gamma Attention Mechanisms"
        metadata["authors"] = ["Grossman, N."]
        (other / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        dedupe_result = run_dedupe(self.config)
        report = read_jsonl(self.root / "data/index/dedupe_report.jsonl")
        self.assertGreaterEqual(dedupe_result["reports"], 1)
        self.assertTrue(any(row["type"] == "doi" for row in report))

    def test_search_layers_run_until_requested_cascade_stage(self) -> None:
        (self.papers / "alpha.pdf").write_bytes(b"alpha")
        (self.papers / "beta.pdf").write_bytes(b"beta")
        scan_papers(self.config)

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Gamma attention evidence appears in {paper_id}.",
            }
            return [row], row["text"]

        with redirect_stderr(io.StringIO()), patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract):
            self.assertEqual(run_digest(self.config, limit=2, mock_llm=True)["failures"], 0)
        build_index(self.config)
        paper_ids = [row["paper_id"] for row in read_toc(self.config)]
        selected_id = paper_ids[1]
        calls: list[tuple[str, str]] = []

        def fake_hermes_search(skill: str, prompt: str, _cwd: Path, _config) -> None:
            calls.append((skill, prompt))
            if skill == "search-metadata":
                match = re.search(r"`([^`]*metadata-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(match)
                output_path = self.root / match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        [
                            {"paper_id": paper_ids[0], "title": "Alpha", "score": 4, "reason": "Broad metadata match."},
                            {"paper_id": paper_ids[1], "title": "Beta", "score": 5, "reason": "Stronger metadata match."},
                        ]
                    ),
                    encoding="utf-8",
                )
            elif skill == "search-tldr":
                self.assertIn(paper_ids[0], prompt)
                self.assertIn(paper_ids[1], prompt)
                self.assertIn("Read only each candidate", prompt)
                match = re.search(r"`([^`]*tldr-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(match)
                output_path = self.root / match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        {
                            "candidates": [
                                {
                                    "paper_id": selected_id,
                                    "title": "Beta",
                                    "score": 5,
                                    "reason": "TLDR directly supports the question.",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            elif skill == "search-fullarticle":
                self.assertIn(selected_id, prompt)
                self.assertIn("candidate papers", prompt)
                candidates_match = re.search(r"`([^`]*paragraph-candidates-[^`]+\.json)`", prompt)
                self.assertIsNotNone(candidates_match)
                candidates = json.loads((self.root / candidates_match.group(1)).read_text(encoding="utf-8"))
                self.assertEqual({row["paper_id"] for row in candidates}, {selected_id})
                output_match = re.search(r"`([^`]*paragraph-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(output_match)
                output_path = self.root / output_match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        [
                            {
                                "paper_id": selected_id,
                                "title": "Beta",
                                "score": 5,
                                "reason": "Paragraph-level reading confirms this paper should be used.",
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
            else:
                raise AssertionError(f"Unexpected skill: {skill}")

        with patch("syoko.search_index.run_hermes_step", side_effect=fake_hermes_search):
            tldr_only = search(self.config, "gamma attention", layer="tldr")
        self.assertEqual([skill for skill, _prompt in calls], ["search-metadata", "search-tldr"])
        self.assertEqual([row["paper_id"] for row in tldr_only["metadata_candidates"]], paper_ids)
        self.assertEqual([row["paper_id"] for row in tldr_only["tldr_candidates"]], [selected_id])
        self.assertNotIn("paragraph_evidence", tldr_only)

        calls.clear()
        with patch("syoko.search_index.run_hermes_step", side_effect=fake_hermes_search):
            paragraph_results = search(self.config, "gamma attention", layer="paragraph")
        self.assertEqual([skill for skill, _prompt in calls], ["search-metadata", "search-tldr", "search-fullarticle"])
        self.assertEqual([row["paper_id"] for row in paragraph_results["metadata_candidates"]], paper_ids)
        self.assertEqual([row["paper_id"] for row in paragraph_results["tldr_candidates"]], [selected_id])
        self.assertEqual([row["paper_id"] for row in paragraph_results["paragraph_candidates"]], [selected_id])
        self.assertEqual(set(paragraph_results["paragraph_candidates"][0]), {"paper_id", "title", "score", "reason"})
        for forbidden_key in ("page", "para", "citation", "text", "neighbor_context"):
            self.assertNotIn(forbidden_key, paragraph_results["paragraph_candidates"][0])

        calls.clear()
        with patch("syoko.search_index.run_hermes_step", side_effect=fake_hermes_search):
            all_results = search(self.config, "gamma attention", layer="all")
        self.assertEqual(all_results, paragraph_results)

        stdout = io.StringIO()
        with (
            patch("syoko.cli.search", return_value=paragraph_results),
            redirect_stderr(io.StringIO()),
            redirect_stdout(stdout),
        ):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "always", "search", "gamma attention", "--layer", "paragraph", "--json"])
        self.assertEqual(code, 0)
        self.assertNotIn("\x1b[", stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue()), paragraph_results)

        stdout = io.StringIO()
        with (
            patch("syoko.cli.search", return_value=paragraph_results),
            redirect_stderr(io.StringIO()),
            redirect_stdout(stdout),
        ):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "never", "search", "gamma attention"])
        self.assertEqual(code, 0)
        self.assertIn("Metadata", stdout.getvalue())
        self.assertIn("TLDR rerank", stdout.getvalue())
        self.assertIn("Paragraph candidates", stdout.getvalue())

        seen_layers: list[str] = []

        def fake_cli_search(_config, _query, layer="paragraph", **_kwargs):
            seen_layers.append(layer)
            return paragraph_results

        with (
            patch("syoko.cli.search", side_effect=fake_cli_search),
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli_mod.main(["--config", str(self.config_path), "search", "gamma attention"]), 0)
        self.assertEqual(seen_layers, ["paragraph"])

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli_mod.main(["--config", str(self.config_path), "search", "gamma attention", "--layer", "pages"])

    def test_terminal_search_reuses_one_runner_per_search_call(self) -> None:
        (self.papers / "alpha.pdf").write_bytes(b"alpha")
        (self.papers / "beta.pdf").write_bytes(b"beta")
        scan_papers(self.config)

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Gamma attention paragraph evidence appears in {paper_id}.",
            }
            return [row], row["text"]

        with redirect_stderr(io.StringIO()), patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract):
            self.assertEqual(run_digest(self.config, limit=2, mock_llm=True)["failures"], 0)
        build_index(self.config)
        paper_ids = [row["paper_id"] for row in read_toc(self.config)]
        selected_id = paper_ids[0]
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})
        calls: list[tuple[str, object | None]] = []

        class FakeTerminalSession:
            instances: list["FakeTerminalSession"] = []

            def __init__(self, config, cwd: Path) -> None:
                self.config = config
                self.cwd = cwd
                self.closed = False
                FakeTerminalSession.instances.append(self)

            def close(self) -> None:
                self.closed = True

        def fake_hermes_search(skill: str, prompt: str, _cwd: Path, _config, hermes_runner=None) -> None:
            calls.append((skill, hermes_runner))
            if skill == "search-metadata":
                match = re.search(r"`([^`]*metadata-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(match)
                output_path = self.root / match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps([{"paper_id": selected_id, "title": "Alpha", "score": 5, "reason": "Metadata match."}]),
                    encoding="utf-8",
                )
            elif skill == "search-tldr":
                match = re.search(r"`([^`]*tldr-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(match)
                output_path = self.root / match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps([{"paper_id": selected_id, "title": "Alpha", "score": 5, "reason": "TLDR match."}]),
                    encoding="utf-8",
                )
            elif skill == "search-fullarticle":
                match = re.search(r"`([^`]*paragraph-search-[^`]+\.json)`", prompt)
                self.assertIsNotNone(match)
                output_path = self.root / match.group(1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps([{"paper_id": selected_id, "title": "Alpha", "score": 5, "reason": "Paragraph match."}]),
                    encoding="utf-8",
                )
            else:
                raise AssertionError(f"Unexpected skill: {skill}")

        expected_by_layer = {
            "metadata": ["search-metadata"],
            "tldr": ["search-metadata", "search-tldr"],
            "paragraph": ["search-metadata", "search-tldr", "search-fullarticle"],
            "all": ["search-metadata", "search-tldr", "search-fullarticle"],
        }

        with (
            patch("syoko.search_index.HermesTerminalSession", FakeTerminalSession),
            patch("syoko.search_index.run_hermes_step", side_effect=fake_hermes_search),
        ):
            for layer, expected_skills in expected_by_layer.items():
                calls.clear()
                FakeTerminalSession.instances.clear()
                search(terminal_config, "gamma attention", layer=layer)
                self.assertEqual([skill for skill, _runner in calls], expected_skills)
                self.assertEqual(len(FakeTerminalSession.instances), 1)
                self.assertTrue(FakeTerminalSession.instances[0].closed)
                self.assertTrue(all(runner is FakeTerminalSession.instances[0] for _skill, runner in calls))

    def test_digest_toc_upserts_incrementally(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        (self.papers / "two.pdf").write_bytes(b"two")
        scan_papers(self.config)

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Compact ToC abstract for {paper_id}.",
            }
            return [row], row["text"]

        with redirect_stderr(io.StringIO()), patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract):
            self.assertEqual(run_digest(self.config, limit=1, mock_llm=True)["failures"], 0)
            first_rows = read_toc(self.config)
            self.assertEqual(len(first_rows), 1)

            self.assertEqual(run_digest(self.config, limit=2, mock_llm=True)["failures"], 0)
            second_rows = read_toc(self.config)
            self.assertEqual(len(second_rows), 2)

            self.assertEqual(run_digest(self.config, limit=1, only="metadata", force=True, mock_llm=True)["failures"], 0)
            redigested_rows = read_toc(self.config)

        self.assertEqual(len(redigested_rows), 2)
        self.assertEqual(len({row["paper_id"] for row in redigested_rows}), 2)
        for row in redigested_rows:
            self.assertEqual(set(row), {"paper_id", "title", "abstract"})
            self.assertNotIn("keywords", row)
            self.assertNotIn("digest_status", row)

    def test_digest_repairs_missing_toc_for_existing_verified_metadata(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]
        rows = [
            {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": "Existing metadata should seed the ToC without Hermes.",
            }
        ]
        paper_dir = self.root / "data/extracted" / paper_id
        paper_dir.mkdir(parents=True)
        write_jsonl(paper_dir / "paragraphs.jsonl", rows)
        (paper_dir / "full_text.txt").write_text(rows[0]["text"], encoding="utf-8")
        row = read_jsonl(self.config.storage_path("paper_index"))[0]
        metadata = digest_mod.build_mock_metadata(self.config, row)
        (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        (paper_dir / "status.json").write_text(
            json.dumps(
                {
                    "text_extracted": {"done": True, "at": "2026-05-05T00:00:00Z", "error": None},
                    "metadata_done": {"done": True, "at": "2026-05-05T00:00:00Z", "error": None},
                    "tldr_done": {"done": False, "at": None, "error": None},
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(toc_path(self.config).exists())

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.run_hermes_step", side_effect=AssertionError("Hermes should not run")),
        ):
            result = run_digest(self.config, limit=1, only="metadata")

        self.assertEqual(result["failures"], 0)
        repaired_row = read_toc(self.config)[0]
        self.assertEqual(repaired_row["paper_id"], paper_id)
        self.assertEqual(set(repaired_row), {"paper_id", "title", "abstract"})

    def test_digest_repairs_stale_toc_schema_for_existing_verified_metadata(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]
        rows = [
            {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": "Existing metadata should repair stale ToC schema without Hermes.",
            }
        ]
        paper_dir = self.root / "data/extracted" / paper_id
        paper_dir.mkdir(parents=True)
        write_jsonl(paper_dir / "paragraphs.jsonl", rows)
        (paper_dir / "full_text.txt").write_text(rows[0]["text"], encoding="utf-8")
        row = read_jsonl(self.config.storage_path("paper_index"))[0]
        metadata = digest_mod.build_mock_metadata(self.config, row)
        (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        (paper_dir / "status.json").write_text(
            json.dumps(
                {
                    "text_extracted": {"done": True, "at": "2026-05-05T00:00:00Z", "error": None},
                    "metadata_done": {"done": True, "at": "2026-05-05T00:00:00Z", "error": None},
                    "tldr_done": {"done": False, "at": None, "error": None},
                }
            ),
            encoding="utf-8",
        )
        write_jsonl(
            toc_path(self.config),
            [
                {
                    "paper_id": paper_id,
                    "title": metadata["title"],
                    "abstract": metadata["abstract"],
                    "paths": {
                        "metadata": f"data/extracted/{paper_id}/metadata.json",
                        "tldr": f"data/extracted/{paper_id}/tldr.md",
                        "paragraphs": f"data/extracted/{paper_id}/paragraphs.jsonl",
                        "full_text": f"data/extracted/{paper_id}/full_text.txt",
                    },
                }
            ],
        )

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.run_hermes_step", side_effect=AssertionError("Hermes should not run")),
        ):
            result = run_digest(self.config, limit=1, only="metadata")

        self.assertEqual(result["failures"], 0)
        repaired_row = read_toc(self.config)[0]
        self.assertEqual(repaired_row["paper_id"], paper_id)
        self.assertEqual(set(repaired_row), {"paper_id", "title", "abstract"})

    def test_digest_progress_prints_banner_and_stage_updates(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        (self.papers / "two.pdf").write_bytes(b"two")
        scan_papers(self.config)

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Visible progress text for {paper_id} with gamma attention content.",
            }
            return [row], row["text"]

        stderr = io.StringIO()
        with redirect_stderr(stderr), patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract):
            result = run_digest(self.config, limit=2, force=True, mock_llm=True)

        self.assertEqual(result["failures"], 0)
        output = stderr.getvalue()
        self.assertIn("Digest plan: 2 paper(s)", output)
        self.assertIn("Extract", output)
        self.assertIn("step extract", output)
        self.assertIn("Enrich", output)
        self.assertIn("step metadata", output)
        self.assertIn("step tldr", output)
        self.assertIn("using deterministic mock generator", output)

    def test_digest_progress_colorizes_when_forced(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Colorized digest text for {paper_id}.",
            }
            return [row], row["text"]

        stderr = io.StringIO()
        configure_color("always")
        try:
            with redirect_stderr(stderr), patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract):
                result = run_digest(self.config, limit=1, force=True, mock_llm=True)
        finally:
            configure_color("never")

        self.assertEqual(result["failures"], 0)
        self.assertIn("\x1b[", stderr.getvalue())
        self.assertIn("step metadata", strip_ansi(stderr.getvalue()))

    def test_hermes_step_streams_subprocess_output_with_prefix(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdout = io.StringIO("working\nwrote file\n")
                self.stderr = io.StringIO("warning\n")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        stderr = io.StringIO()
        with redirect_stderr(stderr), patch("syoko.digest.subprocess.Popen", return_value=FakeHermesProcess()):
            run_hermes_step("metadata-enrichment", "Do the thing", self.root)

        output = stderr.getvalue()
        self.assertIn("Hermes metadata-enrichment: working", output)
        self.assertIn("Hermes metadata-enrichment: wrote file", output)
        self.assertIn("Hermes metadata-enrichment: warning", output)
        self.assertNotIn("Hermes still running", output)

    def test_hermes_step_prints_heartbeat_only_during_silent_gap(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("")
                self.polls = [None, 0]

            def poll(self) -> int | None:
                return self.polls.pop(0)

            def wait(self) -> int:
                return self.returncode

        stderr = io.StringIO()
        with (
            redirect_stderr(stderr),
            patch("syoko.digest.subprocess.Popen", return_value=FakeHermesProcess()),
            patch("syoko.digest.time.monotonic", side_effect=[0.0, 31.0]),
            patch("syoko.digest.time.sleep", return_value=None),
        ):
            run_hermes_step("metadata-enrichment", "Do the thing", self.root, heartbeat_interval=30.0)

        self.assertIn("Hermes still running: skill=metadata-enrichment, elapsed=31s", stderr.getvalue())

    def test_hermes_step_preserves_captured_output_on_failure(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 2
                self.stdout = io.StringIO("stdout clue\n")
                self.stderr = io.StringIO("stderr failure\n")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        stderr = io.StringIO()
        with redirect_stderr(stderr), patch("syoko.digest.subprocess.Popen", return_value=FakeHermesProcess()):
            with self.assertRaisesRegex(RuntimeError, "stderr failure"):
                run_hermes_step("tldr-enrichment", "Do the thing", self.root)

        output = stderr.getvalue()
        self.assertIn("Hermes tldr-enrichment: stdout clue", output)
        self.assertIn("Hermes tldr-enrichment: stderr failure", output)

    def test_hermes_step_failure_preserves_stdout_when_stderr_has_session_id(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 1
                self.stdout = io.StringIO("API call failed after 3 retries: HTTP 429: The usage limit has been reached\n")
                self.stderr = io.StringIO("session_id: 20260505_tip\n")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        with redirect_stderr(io.StringIO()), patch("syoko.digest.subprocess.Popen", return_value=FakeHermesProcess()):
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                run_hermes_step("metadata-enrichment", "Do the thing", self.root)

    def test_hermes_step_reuses_existing_named_session(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdout = io.StringIO("done\n")
                self.stderr = io.StringIO("")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        commands: list[list[str]] = []

        def fake_run(command: list[str], **_kwargs):
            commands.append(command)
            return FakeCompleted(0, "syoko                  existing preview\n", "")

        def fake_popen(command: list[str], **_kwargs):
            commands.append(command)
            return FakeHermesProcess()

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
            patch("syoko.digest.subprocess.Popen", side_effect=fake_popen),
        ):
            run_hermes_step("metadata-enrichment", "Do the thing", self.root, self.config)

        hermes_chat = [command for command in commands if command[:2] == ["hermes", "chat"]][0]
        self.assertIn("--continue", hermes_chat)
        self.assertIn("syoko", hermes_chat)
        self.assertFalse(any(command[:3] == ["hermes", "sessions", "rename"] for command in commands))

    def test_hermes_command_quiet_only_in_inline_mode(self) -> None:
        def fake_run(command: list[str], **_kwargs):
            return FakeCompleted(0, "syoko                  existing preview\n", "")

        with patch("syoko.digest.subprocess.run", side_effect=fake_run):
            inline_command = digest_mod._hermes_chat_command(self.config, self.root, "prompt", quiet=True)
            terminal_command = digest_mod._hermes_chat_command(self.config, self.root, "prompt", quiet=False)

        self.assertIn("--quiet", inline_command)
        self.assertNotIn("--quiet", terminal_command)
        self.assertIn("--continue", terminal_command)
        self.assertIn("syoko", terminal_command)

    def test_terminal_runner_reads_fake_worker_success(self) -> None:
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})
        session = digest_mod.HermesTerminalSession(terminal_config, self.root, launch=False)

        def fake_worker() -> None:
            request_path = _wait_for_request(session.requests_dir)
            request = json.loads(request_path.read_text(encoding="utf-8"))
            self.assertEqual(request["skill"], "metadata-enrichment")
            self.assertNotIn("--quiet", request["command"])
            result = {
                "id": request["id"],
                "skill": request["skill"],
                "returncode": 0,
                "stdout": "visible Hermes output\nsession_id: 20260505_tip\n",
                "stderr": "",
            }
            (session.results_dir / request_path.name).write_text(json.dumps(result), encoding="utf-8")

        worker = threading.Thread(target=fake_worker)
        worker.start()
        stdout, stderr = session.run_step("metadata-enrichment", "Prompt")
        worker.join(timeout=5)

        self.assertIn("visible Hermes output", stdout)
        self.assertEqual(stderr, "")
        session.close()
        self.assertTrue((session.run_dir / "stop").exists())

    def test_terminal_runner_nonzero_preserves_log_output(self) -> None:
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})
        session = digest_mod.HermesTerminalSession(terminal_config, self.root, launch=False)

        def fake_worker() -> None:
            request_path = _wait_for_request(session.requests_dir)
            result = {
                "id": request_path.stem,
                "skill": "metadata-enrichment",
                "returncode": 1,
                "stdout": "API call failed after 3 retries: HTTP 429: The usage limit has been reached\n",
                "stderr": "",
            }
            (session.results_dir / request_path.name).write_text(json.dumps(result), encoding="utf-8")

        worker = threading.Thread(target=fake_worker)
        worker.start()
        with self.assertRaisesRegex(RuntimeError, "HTTP 429") as caught:
            session.run_step("metadata-enrichment", "Prompt")
        worker.join(timeout=5)
        self.assertTrue(caught.exception.terminal_provider_failure)
        session.close()

    def test_hermes_step_bootstraps_and_renames_missing_session(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdout = io.StringIO("session_id: 20260504_test123\n")
                self.stderr = io.StringIO("")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        commands: list[list[str]] = []

        def fake_run(command: list[str], **_kwargs):
            commands.append(command)
            if command[:3] == ["hermes", "sessions", "list"]:
                return FakeCompleted(0, "Other Session                  preview\n", "")
            if command[:3] == ["hermes", "sessions", "rename"]:
                return FakeCompleted(0, "", "")
            raise AssertionError(f"Unexpected command: {command}")

        def fake_popen(command: list[str], **_kwargs):
            commands.append(command)
            return FakeHermesProcess()

        stderr = io.StringIO()
        with (
            redirect_stderr(stderr),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
            patch("syoko.digest.subprocess.Popen", side_effect=fake_popen),
        ):
            run_hermes_step("metadata-enrichment", "Do the thing", self.root, self.config)

        hermes_chat = [command for command in commands if command[:2] == ["hermes", "chat"]][0]
        self.assertNotIn("--continue", hermes_chat)
        self.assertIn(["hermes", "sessions", "rename", "20260504_test123", "syoko"], commands)
        self.assertIn("Hermes session 'syoko' is ready: 20260504_test123", stderr.getvalue())

    def test_hermes_session_id_parser_accepts_terminal_output_forms(self) -> None:
        self.assertEqual(digest_mod._extract_session_id("session_id: 20260504_test123\n"), "20260504_test123")
        self.assertEqual(
            digest_mod._extract_session_id("Resume this session with:\n  hermes --resume 20260506_000906_1b1fc2\n"),
            "20260506_000906_1b1fc2",
        )
        self.assertEqual(
            digest_mod._extract_session_id("Session:        20260506_001056_8937a4\nDuration: 1m"),
            "20260506_001056_8937a4",
        )

    def test_terminal_mode_bootstrap_then_reuses_named_session(self) -> None:
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})
        session = digest_mod.HermesTerminalSession(terminal_config, self.root, launch=False)
        commands: list[list[str]] = []
        renamed = False

        def fake_run(command: list[str], **_kwargs):
            nonlocal renamed
            commands.append(command)
            if command[:3] == ["hermes", "sessions", "list"]:
                return FakeCompleted(0, "syoko                  existing preview\n" if renamed else "Other Session                  preview\n", "")
            if command[:3] == ["hermes", "sessions", "rename"]:
                renamed = True
                return FakeCompleted(0, "", "")
            raise AssertionError(f"Unexpected command: {command}")

        results = [
            {"returncode": 0, "stdout": "Session:        20260506_000906_1b1fc2\n", "stderr": ""},
            {"returncode": 0, "stdout": "Session:        20260506_001056_8937a4\n", "stderr": ""},
        ]

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
            patch.object(session, "_wait_result", side_effect=results),
        ):
            run_hermes_step("metadata-enrichment", "First", self.root, terminal_config, hermes_runner=session)
            run_hermes_step("metadata-enrichment", "Second", self.root, terminal_config, hermes_runner=session)

        request_commands = [
            json.loads(path.read_text(encoding="utf-8"))["command"]
            for path in sorted(session.requests_dir.glob("*.json"))
        ]
        self.assertNotIn("--continue", request_commands[0])
        self.assertIn("--continue", request_commands[1])
        self.assertIn("syoko", request_commands[1])
        self.assertIn(["hermes", "sessions", "rename", "20260506_000906_1b1fc2", "syoko"], commands)
        session.close()

    def test_mock_digest_does_not_touch_hermes_session_commands(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]
        mock_rows = [
            {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": "Mock digest avoids Hermes session commands while producing enough extracted text.",
            }
        ]
        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.split_pdf_to_rows", return_value=(mock_rows, mock_rows[0]["text"])),
            patch("syoko.digest.subprocess.run") as run_mock,
            patch("syoko.digest.subprocess.Popen") as popen_mock,
        ):
            result = run_digest(self.config, limit=1, force=True, mock_llm=True)

        self.assertEqual(result["failures"], 0)
        run_mock.assert_not_called()
        popen_mock.assert_not_called()

    def test_digest_uses_one_terminal_session_for_multiple_real_hermes_steps(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        (self.papers / "two.pdf").write_bytes(b"two")
        scan_papers(self.config)
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Terminal digest test extracted enough text for {paper_id}.",
            }
            return [row], row["text"]

        class FakeTerminalSession:
            instances: list["FakeTerminalSession"] = []

            def __init__(self, config, cwd):
                self.config = config
                self.cwd = cwd
                self.calls: list[str] = []
                self.closed = False
                FakeTerminalSession.instances.append(self)

            def run_step(self, skill: str, full_prompt: str) -> tuple[str, str]:
                self.calls.append(skill)
                match = re.search(r"paper_id ([A-Za-z0-9_-]+)", full_prompt)
                paper_id = match.group(1) if match else "unknown"
                rows = read_jsonl(self.config.storage_path("paper_index"))
                row = next(item for item in rows if item["paper_id"] == paper_id)
                paper_dir = self.config.storage_path("extracted_dir") / paper_id
                paper_dir.mkdir(parents=True, exist_ok=True)
                if skill == "metadata-enrichment":
                    metadata = digest_mod.build_mock_metadata(self.config, row)
                    (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    (paper_dir / "tldr.md").write_text(digest_mod.build_mock_tldr(self.config, row), encoding="utf-8")
                return "session_id: 20260505_tip\n", ""

            def close(self) -> None:
                self.closed = True

        renamed = False

        def fake_run(command: list[str], **_kwargs):
            nonlocal renamed
            if command[:3] == ["hermes", "sessions", "list"]:
                return FakeCompleted(0, "syoko                  existing preview\n" if renamed else "Other Session                  preview\n", "")
            if command[:3] == ["hermes", "sessions", "rename"]:
                renamed = True
                return FakeCompleted(0, "", "")
            raise AssertionError(f"Unexpected command: {command}")

        stderr = io.StringIO()
        with (
            redirect_stderr(stderr),
            patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract),
            patch("syoko.digest.HermesTerminalSession", FakeTerminalSession),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
        ):
            result = run_digest(terminal_config, limit=2, force=True)

        self.assertEqual(result["failures"], 0)
        self.assertEqual(len(FakeTerminalSession.instances), 1)
        self.assertEqual(
            FakeTerminalSession.instances[0].calls,
            ["metadata-enrichment", "tldr-enrichment", "metadata-enrichment", "tldr-enrichment"],
        )
        self.assertTrue(FakeTerminalSession.instances[0].closed)
        self.assertIn("Hermes uses Terminal.app when enrichment is needed", stderr.getvalue())
        self.assertNotIn("Hermes metadata-enrichment:", stderr.getvalue())

    def test_digest_stops_early_on_terminal_hermes_provider_failure(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        (self.papers / "two.pdf").write_bytes(b"two")
        scan_papers(self.config)
        papers = read_jsonl(self.root / "data/index/papers.jsonl")

        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 1
                self.stdout = io.StringIO("API call failed after 3 retries: HTTP 429: The usage limit has been reached\n")
                self.stderr = io.StringIO("session_id: 20260505_tip\n")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        commands: list[list[str]] = []

        def fake_run(command: list[str], **_kwargs):
            commands.append(command)
            return FakeCompleted(0, "syoko                  existing preview\n", "")

        def fake_popen(command: list[str], **_kwargs):
            commands.append(command)
            return FakeHermesProcess()

        stderr = io.StringIO()
        with (
            redirect_stderr(stderr),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
            patch("syoko.digest.subprocess.Popen", side_effect=fake_popen),
        ):
            result = run_digest(self.config, limit=2, only="metadata", force=True)

        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["attempted_enrichment"], 1)
        self.assertEqual(result["failures"], 1)
        self.assertEqual(len([command for command in commands if command[:2] == ["hermes", "chat"]]), 1)

        first_status = json.loads((self.root / "data/extracted" / papers[0]["paper_id"] / "status.json").read_text(encoding="utf-8"))
        self.assertIn("HTTP 429", first_status["metadata_done"]["error"])
        self.assertFalse((self.root / "data/extracted" / papers[1]["paper_id"] / "status.json").exists())

        failures = read_jsonl(self.root / "data/extracted/_digest_failures.jsonl")
        self.assertEqual(failures[0]["step"], "metadata")
        self.assertEqual(failures[0]["status_key"], "metadata_done")
        self.assertTrue(failures[0]["terminal_provider_failure"])
        self.assertTrue(failures[0]["stopped_early"])
        self.assertIn("usage limit", failures[0]["error"])
        self.assertIn("Digest stopped early", stderr.getvalue())

        status = collect_status(self.config)
        self.assertEqual(status["metadata_failures"], 1)
        self.assertEqual(status["verification_failures"], 1)
        self.assertEqual(status["digest_failures_logged"], 1)

    def test_digest_marks_tldr_failure_on_tldr_status_key(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.run_hermes_step", side_effect=RuntimeError("bad tldr")),
        ):
            result = run_digest(self.config, limit=1, only="tldr", force=True)

        self.assertEqual(result["failures"], 1)
        status = json.loads((self.root / "data/extracted" / paper_id / "status.json").read_text(encoding="utf-8"))
        self.assertIn("bad tldr", status["tldr_done"]["error"])
        self.assertNotIn("enrichment", status)
        self.assertEqual(collect_status(self.config)["tldr_failures"], 1)

    def test_reset_data_deletes_generated_data_and_preserves_papers(self) -> None:
        data_dir = self.root / "data"
        generated_file = data_dir / "extracted" / "paper" / "metadata.json"
        generated_file.parent.mkdir(parents=True)
        generated_file.write_text("generated", encoding="utf-8")
        toc_file = data_dir / "ToC.jsonl"
        toc_file.write_text('{"paper_id":"paper"}\n', encoding="utf-8")
        paper_file = self.papers / "keep.pdf"
        paper_file.write_bytes(b"pdf bytes")

        result = reset_data(self.config, yes=True)

        self.assertEqual(result["data_dir"], str(data_dir.resolve()))
        self.assertFalse(generated_file.exists())
        self.assertFalse(toc_file.exists())
        self.assertTrue(paper_file.exists())
        for child in ("index", "extracted", "search", "questions", "hermes_runs"):
            self.assertTrue((data_dir / child).is_dir())

    def test_reset_data_requires_confirmation_and_refuses_overlap(self) -> None:
        with self.assertRaisesRegex(ResetDataError, "--yes"):
            reset_data(self.config, yes=False)

        overlap_config = self.config.with_overrides({"paths": {"papers_dir": "data/papers"}})
        with self.assertRaisesRegex(ResetDataError, "overlap"):
            reset_data(overlap_config, yes=True)

    def test_cli_color_modes_and_json_boundaries(self) -> None:
        stdout = io.StringIO()
        with redirect_stderr(io.StringIO()), redirect_stdout(stdout):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "always", "reset-data", "--yes"])
        self.assertEqual(code, 0)
        self.assertIn("\x1b[", stdout.getvalue())

        (self.papers / "one.pdf").write_bytes(b"one")
        stdout = io.StringIO()
        with redirect_stderr(io.StringIO()), redirect_stdout(stdout):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "never", "scan"])
        self.assertEqual(code, 0)
        self.assertNotIn("\x1b[", stdout.getvalue())
        self.assertIn("scan", stdout.getvalue())

        stdout = io.StringIO()
        with (
            patch.dict("os.environ", {"NO_COLOR": "1"}),
            redirect_stderr(io.StringIO()),
            redirect_stdout(stdout),
        ):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "auto", "status"])
        self.assertEqual(code, 0)
        self.assertNotIn("\x1b[", stdout.getvalue())
        json.loads(stdout.getvalue())

        stdout = io.StringIO()
        fake_results = [{"paper_id": "p1", "title": "Gamma", "snippet": "attention"}]
        with (
            patch("syoko.cli.search", return_value=fake_results),
            redirect_stderr(io.StringIO()),
            redirect_stdout(stdout),
        ):
            code = cli_mod.main(["--config", str(self.config_path), "--color", "always", "search", "gamma", "--json"])
        self.assertEqual(code, 0)
        self.assertNotIn("\x1b[", stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue()), fake_results)

    def test_hermes_bootstrap_fails_without_session_id(self) -> None:
        class FakeHermesProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdout = io.StringIO("done without id\n")
                self.stderr = io.StringIO("")

            def poll(self) -> int:
                return self.returncode

            def wait(self) -> int:
                return self.returncode

        def fake_run(command: list[str], **_kwargs):
            if command[:3] == ["hermes", "sessions", "list"]:
                return FakeCompleted(0, "Other Session                  preview\n", "")
            raise AssertionError(f"Unexpected command: {command}")

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
            patch("syoko.digest.subprocess.Popen", return_value=FakeHermesProcess()),
        ):
            with self.assertRaisesRegex(RuntimeError, "did not report a session identifier"):
                run_hermes_step("metadata-enrichment", "Do the thing", self.root, self.config)

    def test_digest_stops_early_on_session_bootstrap_failure_without_marking_metadata_failed(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        (self.papers / "two.pdf").write_bytes(b"two")
        scan_papers(self.config)
        papers = read_jsonl(self.root / "data/index/papers.jsonl")
        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})

        def fake_extract(_pdf_path: Path, paper_id: str, limit_pages: int | None = None) -> tuple[list[dict], str]:
            row = {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": f"Bootstrap failure recovery text for {paper_id}.",
            }
            return [row], row["text"]

        class FakeTerminalSession:
            def __init__(self, config, cwd):
                self.config = config
                self.cwd = cwd
                self.closed = False

            def run_step(self, skill: str, full_prompt: str) -> tuple[str, str]:
                match = re.search(r"paper_id ([A-Za-z0-9_-]+)", full_prompt)
                paper_id = match.group(1) if match else "unknown"
                rows = read_jsonl(self.config.storage_path("paper_index"))
                row = next(item for item in rows if item["paper_id"] == paper_id)
                paper_dir = self.config.storage_path("extracted_dir") / paper_id
                paper_dir.mkdir(parents=True, exist_ok=True)
                metadata = digest_mod.build_mock_metadata(self.config, row)
                (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                return "Hermes done without a parseable id\n", ""

            def close(self) -> None:
                self.closed = True

        def fake_run(command: list[str], **_kwargs):
            if command[:3] == ["hermes", "sessions", "list"]:
                return FakeCompleted(0, "Other Session                  preview\n", "")
            raise AssertionError(f"Unexpected command: {command}")

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.split_pdf_to_rows", side_effect=fake_extract),
            patch("syoko.digest.HermesTerminalSession", FakeTerminalSession),
            patch("syoko.digest.subprocess.run", side_effect=fake_run),
        ):
            result = run_digest(terminal_config, limit=2, only="metadata", force=True)

        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["attempted_enrichment"], 1)
        self.assertEqual(result["failures"], 1)

        first_status = json.loads((self.root / "data/extracted" / papers[0]["paper_id"] / "status.json").read_text(encoding="utf-8"))
        self.assertTrue(first_status["metadata_done"]["done"])
        self.assertIsNone(first_status["metadata_done"]["error"])
        self.assertFalse((self.root / "data/extracted" / papers[1]["paper_id"] / "status.json").exists())

        failures = read_jsonl(self.root / "data/extracted/_digest_failures.jsonl")
        self.assertEqual(failures[0]["step"], "session-setup")
        self.assertEqual(failures[0]["status_key"], "session_setup")
        self.assertTrue(failures[0]["stopped_early"])

    def test_digest_recovers_verified_existing_metadata_without_hermes(self) -> None:
        (self.papers / "one.pdf").write_bytes(b"one")
        scan_papers(self.config)
        paper_id = read_jsonl(self.root / "data/index/papers.jsonl")[0]["paper_id"]

        rows = [
            {
                "paper_id": paper_id,
                "page": 1,
                "para": 1,
                "section_guess": "Abstract",
                "figure_refs": [],
                "text": "Recovered metadata should be verified instead of recomputed.",
            }
        ]
        paper_dir = self.root / "data/extracted" / paper_id
        paper_dir.mkdir(parents=True)
        write_jsonl(paper_dir / "paragraphs.jsonl", rows)
        (paper_dir / "full_text.txt").write_text(rows[0]["text"], encoding="utf-8")
        _row = read_jsonl(self.config.storage_path("paper_index"))[0]
        metadata = digest_mod.build_mock_metadata(self.config, _row)
        (paper_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        (paper_dir / "status.json").write_text(
            json.dumps(
                {
                    "text_extracted": {"done": True, "at": "2026-05-05T00:00:00Z", "error": None},
                    "metadata_done": {"done": False, "at": None, "error": "old bootstrap error"},
                }
            ),
            encoding="utf-8",
        )

        terminal_config = self.config.with_overrides({"hermes": {"output_mode": "terminal"}})

        with (
            redirect_stderr(io.StringIO()),
            patch("syoko.digest.run_hermes_step", side_effect=AssertionError("Hermes should not run")),
            patch("syoko.digest.HermesTerminalSession", side_effect=AssertionError("Terminal should not launch")),
        ):
            result = run_digest(terminal_config, limit=1, only="metadata")

        self.assertEqual(result["failures"], 0)
        status = json.loads((paper_dir / "status.json").read_text(encoding="utf-8"))
        self.assertTrue(status["metadata_done"]["done"])
        self.assertIsNone(status["metadata_done"]["error"])

    def test_verifier_rejects_schema_violations_and_citation_regex(self) -> None:
        self.assertRegex("(p. 4, ¶3)", CITATION_RE)
        self.assertRegex("(p. 4, Fig. 2b; p. 5, Table 1)", CITATION_RE)
        self.assertIsNone(CITATION_RE.fullmatch("(page 4)"))

        bad_tldr = """---
type: paper
paper_id: bad
title: Bad
year: "2020"
authors: []
document_type: other
paths: {}
status: reviewed
splitter_version: v1
tags: [paper]
---

## One-sentence takeaway

No citation here.

## Context / motivation

Not clearly identified in extracted text.

## Methods summary

Not clearly identified in extracted text.

## Key results

Not clearly identified in extracted text.

## Discussion / interpretation

Not clearly identified in extracted text.

## Limitations

Not clearly identified in extracted text.

## Figures and tables

Not clearly identified in extracted text.

## Concepts

Not clearly identified in extracted text.

## Useful quotes

Not clearly identified in extracted text.

## Open questions

Pending.

## Extraction quality

Pending.
"""
        bad_path = self.root / "bad_tldr.md"
        bad_path.write_text(bad_tldr, encoding="utf-8")
        with self.assertRaises(VerificationError):
            verify_tldr_file(bad_path)


class FakeCompleted:
    def __init__(self, returncode: int, stdout: str, stderr: str) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _wait_for_request(requests_dir: Path) -> Path:
    deadline = time.time() + 5
    while time.time() < deadline:
        requests = sorted(requests_dir.glob("*.json"))
        if requests:
            return requests[0]
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for terminal runner request")


if __name__ == "__main__":
    unittest.main()
