from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from .config import Config
from .progress import Progress, announce, format_duration
from .scan import read_jsonl, write_jsonl
from .splitter import split_pdf_to_rows
from .toc import toc_contains, upsert_toc_from_metadata
from .verify import PLACEHOLDER, VerificationError, verify_metadata_file, verify_tldr_file


class HermesStepError(RuntimeError):
    def __init__(self, skill: str, returncode: int, stdout: str, stderr: str) -> None:
        self.skill = skill
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.output = _combine_hermes_output(stdout, stderr)
        self.terminal_provider_failure = _is_terminal_provider_failure(self.output)
        message = f"Hermes step failed: {skill} exited with {returncode}"
        if self.output:
            message = f"{message}\n{self.output}"
        super().__init__(message)


class HermesSessionSetupError(RuntimeError):
    pass


def run_digest(
    config: Config,
    limit: int | None = None,
    limit_pages: int | None = None,
    only: str | None = None,
    force: bool = False,
    mock_llm: bool = False,
) -> dict[str, Any]:
    config.ensure_storage_dirs()
    papers = read_jsonl(config.storage_path("paper_index"))
    if not papers:
        raise RuntimeError("No paper inventory found. Run `syoko scan` first.")

    selected = _select_papers(config, papers, limit, only, force)
    _print_digest_banner(config, len(selected), only, force, mock_llm, limit_pages)
    failures: list[dict] = []
    if not selected:
        announce("Digest: nothing to do for the selected filters.")
        return {"processed": 0, "failures": 0}

    if only in (None, "extract"):
        extract_targets = [
            row
            for row in selected
            if force or not read_status(config, row["paper_id"]).get("text_extracted", {}).get("done")
        ]
        if extract_targets:
            extract_progress = Progress("Extracting text", len(extract_targets))
            extract_progress.begin("starting", "extract")
            extract_failures = _run_extract_batch(config, extract_targets, limit_pages, force, extract_progress)
            failures.extend(extract_failures)
        else:
            announce("Text extraction: nothing to do; selected papers already have extracted text.")

    if only in (None, "metadata", "tldr"):
        enrich_progress = Progress("Enriching papers", len(selected))
        enrich_progress.begin("starting", only or "metadata+tldr")
        stopped_early = False
        attempted_enrichment = 0
        hermes_runner: HermesTerminalSession | None = None

        def get_hermes_runner() -> HermesTerminalSession | None:
            nonlocal hermes_runner
            if mock_llm or _hermes_output_mode(config) != "terminal":
                return None
            if hermes_runner is None:
                hermes_runner = HermesTerminalSession(config, config.project_root)
            return hermes_runner

        try:
            for row in selected:
                paper_id = row["paper_id"]
                failed = False
                failure_step = only or "enrichment"
                try:
                    if only in (None, "metadata"):
                        failure_step = "metadata"
                        enrich_progress.render(paper_id, "metadata", _enrichment_note(config, mock_llm))
                        _metadata_step(config, row, force=force, mock_llm=mock_llm, hermes_runner_factory=get_hermes_runner)
                    if only in (None, "tldr"):
                        failure_step = "tldr"
                        enrich_progress.render(paper_id, "tldr", _enrichment_note(config, mock_llm))
                        _tldr_step(config, row, force=force, mock_llm=mock_llm, hermes_runner_factory=get_hermes_runner)
                except Exception as exc:  # noqa: BLE001 - most paper failures are resumable; setup/provider failures are terminal.
                    failed = True
                    error = _exception_text(exc)
                    setup_failure = isinstance(exc, HermesSessionSetupError)
                    status_key = "session_setup" if setup_failure else _status_key_for_step(failure_step)
                    terminal = setup_failure or (isinstance(exc, HermesStepError) and exc.terminal_provider_failure)
                    failure = {
                        "paper_id": paper_id,
                        "step": "session-setup" if setup_failure else failure_step,
                        "status_key": status_key,
                        "error": error,
                        "terminal_provider_failure": isinstance(exc, HermesStepError) and exc.terminal_provider_failure,
                        "stopped_early": terminal,
                    }
                    failures.append(failure)
                    if not setup_failure:
                        _mark_status(config, paper_id, status_key, False, error)
                        _sync_metadata_status(config, paper_id)
                    if terminal:
                        stopped_early = True
                enrich_progress.step(paper_id, only or "enrichment", failed=failed)
                attempted_enrichment += 1
                if stopped_early:
                    announce(
                        "Digest stopped early after a terminal Hermes setup/provider failure. "
                        "Fix the Hermes session, quota, auth, or billing issue, then rerun digest to resume."
                    )
                    break
        finally:
            if hermes_runner is not None:
                hermes_runner.close()

    _append_failures(config, failures)
    result: dict[str, Any] = {"processed": len(selected), "failures": len(failures)}
    if only in (None, "metadata", "tldr"):
        result["attempted_enrichment"] = attempted_enrichment
        result["stopped_early"] = stopped_early
    return result


def _print_digest_banner(
    config: Config,
    selected_count: int,
    only: str | None,
    force: bool,
    mock_llm: bool,
    limit_pages: int | None,
) -> None:
    workers = int(config.get("digest", "parallel_extract_workers", 1) or 1)
    mode = only or "full"
    enrichment = "mock-llm placeholders" if mock_llm else "Hermes enrichment"
    pages = f", first {limit_pages} page(s)" if limit_pages else ""
    force_text = ", force rerun" if force else ""
    announce(
        "Digest plan: "
        f"{selected_count} paper(s), mode={mode}, extract_workers={workers}, "
        f"enrichment={enrichment}{pages}{force_text}."
    )


def _enrichment_note(config: Config, mock_llm: bool) -> str:
    if mock_llm:
        return "using deterministic mock generator"
    if _hermes_output_mode(config) == "terminal":
        return "Hermes uses Terminal.app when enrichment is needed; valid existing artifacts are verified locally"
    return "waiting on Hermes shared session lineage; heartbeat prints every 30s during silent gaps"


def _select_papers(config: Config, papers: list[dict], limit: int | None, only: str | None, force: bool) -> list[dict]:
    selected = []
    for row in papers:
        status = read_status(config, row["paper_id"])
        if force or _needs_work(config, row["paper_id"], status, only):
            selected.append(row)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def _needs_work(config: Config, paper_id: str, status: dict[str, Any], only: str | None) -> bool:
    metadata_missing_from_toc = status.get("metadata_done", {}).get("done") and not toc_contains(config, paper_id)
    if only == "extract":
        return not status.get("text_extracted", {}).get("done")
    if only == "metadata":
        return metadata_missing_from_toc or not status.get("metadata_done", {}).get("done")
    if only == "tldr":
        return not status.get("tldr_done", {}).get("done")
    return not (
        status.get("text_extracted", {}).get("done")
        and status.get("metadata_done", {}).get("done")
        and status.get("tldr_done", {}).get("done")
    ) or metadata_missing_from_toc


def _run_extract_batch(
    config: Config,
    papers: list[dict],
    limit_pages: int | None,
    force: bool,
    progress: Progress,
) -> list[dict]:
    workers = int(config.get("digest", "parallel_extract_workers", 1) or 1)
    failures: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
        futures = {executor.submit(_extract_step, config, row, limit_pages, force): row for row in papers}
        for future in as_completed(futures):
            row = futures[future]
            failed = False
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001
                failed = True
                failures.append({"paper_id": row["paper_id"], "step": "extract", "error": str(exc)})
                _mark_status(config, row["paper_id"], "text_extracted", False, str(exc))
            progress.step(row["paper_id"], "extract", failed=failed)
    return failures


def _extract_step(config: Config, row: dict, limit_pages: int | None, force: bool) -> None:
    paper_id = row["paper_id"]
    status = read_status(config, paper_id)
    if status.get("text_extracted", {}).get("done") and not force:
        return
    paper_dir = paper_dir_for(config, paper_id)
    paper_dir.mkdir(parents=True, exist_ok=True)
    rows, full_text = split_pdf_to_rows(Path(row["absolute_path"]), paper_id, limit_pages=limit_pages)
    write_jsonl(paper_dir / "paragraphs.jsonl", rows)
    (paper_dir / "full_text.txt").write_text(full_text, encoding="utf-8")
    _mark_status(config, paper_id, "text_extracted", True, None)


def _metadata_step(
    config: Config,
    row: dict,
    force: bool,
    mock_llm: bool,
    hermes_runner_factory: Callable[[], "HermesTerminalSession | None"] | None = None,
) -> None:
    paper_id = row["paper_id"]
    status = read_status(config, paper_id)
    metadata_path = paper_dir_for(config, paper_id) / "metadata.json"
    if status.get("metadata_done", {}).get("done") and metadata_path.exists() and not force:
        if not toc_contains(config, paper_id):
            verify_metadata_file(metadata_path)
            upsert_toc_from_metadata(config, metadata_path)
        return
    if metadata_path.exists() and not force:
        try:
            verify_metadata_file(metadata_path)
        except VerificationError:
            pass
        else:
            _complete_metadata_success(config, paper_id, metadata_path)
            return
    if mock_llm:
        metadata = build_mock_metadata(config, row)
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        try:
            run_hermes_step(
                "metadata-enrichment",
                f"Produce or update data/extracted/{paper_id}/metadata.json for paper_id {paper_id}. "
                "Read the extracted full_text.txt and paragraphs.jsonl, obey AGENTS.md and the skill schema, "
                "and write only the requested artifact.",
                config.project_root,
                config,
                hermes_runner=hermes_runner_factory() if hermes_runner_factory else None,
            )
        except HermesSessionSetupError:
            if metadata_path.exists():
                verify_metadata_file(metadata_path)
                _complete_metadata_success(config, paper_id, metadata_path)
            raise
    verify_metadata_file(metadata_path)
    _complete_metadata_success(config, paper_id, metadata_path)


def _tldr_step(
    config: Config,
    row: dict,
    force: bool,
    mock_llm: bool,
    hermes_runner_factory: Callable[[], "HermesTerminalSession | None"] | None = None,
) -> None:
    paper_id = row["paper_id"]
    status = read_status(config, paper_id)
    tldr_path = paper_dir_for(config, paper_id) / "tldr.md"
    if status.get("tldr_done", {}).get("done") and tldr_path.exists() and not force:
        return
    if tldr_path.exists() and not force:
        try:
            verify_tldr_file(tldr_path)
        except VerificationError:
            pass
        else:
            _mark_status(config, paper_id, "tldr_done", True, None)
            _sync_metadata_status(config, paper_id)
            return
    if mock_llm:
        tldr_path.write_text(build_mock_tldr(config, row), encoding="utf-8")
    else:
        try:
            run_hermes_step(
                "tldr-enrichment",
                f"Produce data/extracted/{paper_id}/tldr.md for paper_id {paper_id}. "
                "Read metadata.json and paragraphs.jsonl, obey AGENTS.md and the skill schema, "
                "and write only the requested artifact.",
                config.project_root,
                config,
                hermes_runner=hermes_runner_factory() if hermes_runner_factory else None,
            )
        except HermesSessionSetupError:
            if tldr_path.exists():
                verify_tldr_file(tldr_path)
                _mark_status(config, paper_id, "tldr_done", True, None)
                _sync_metadata_status(config, paper_id)
            raise
    verify_tldr_file(tldr_path)
    _mark_status(config, paper_id, "tldr_done", True, None)
    _sync_metadata_status(config, paper_id)


def _complete_metadata_success(config: Config, paper_id: str, metadata_path: Path) -> None:
    _mark_status(config, paper_id, "metadata_done", True, None)
    _sync_metadata_status(config, paper_id)
    upsert_toc_from_metadata(config, metadata_path)


def build_mock_metadata(config: Config, row: dict) -> dict[str, Any]:
    paper_id = row["paper_id"]
    paper_dir = paper_dir_for(config, paper_id)
    paragraphs = read_jsonl(paper_dir / "paragraphs.jsonl")
    abstract = paragraphs[0]["text"] if paragraphs else None
    paths = artifact_paths(config, row)
    status = read_status(config, paper_id)
    now = timestamp()
    digest_status = {
        "text_extracted": status.get("text_extracted", {"done": True, "at": now, "error": None}),
        "metadata_done": {"done": True, "at": now, "error": None},
        "tldr_done": status.get("tldr_done", {"done": False, "at": None, "error": None}),
    }
    title = row.get("title_guess") or Path(row["filename"]).stem.replace("_", " ")
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": [],
        "year": row.get("year"),
        "document_type": "other",
        "venue": None,
        "doi": None,
        "keywords": [],
        "abstract": abstract,
        "abstract_source": "extracted" if abstract else "unavailable",
        "paths": paths,
        "digest_status": digest_status,
        "paper_id_source": row.get("paper_id_source", "filename_hash"),
        "splitter_version": config.get("digest", "splitter_version", "v1"),
        "enrichment_model": "mock-llm",
        "file_size": int(row["file_size"]),
        "modified_time": row["modified_time"],
        "sha256": row["sha256"],
    }


def build_mock_tldr(config: Config, row: dict) -> str:
    paper_id = row["paper_id"]
    metadata_path = paper_dir_for(config, paper_id) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    paragraphs = read_jsonl(paper_dir_for(config, paper_id) / "paragraphs.jsonl")
    citation = "(p. 1, ¶1)" if paragraphs else "(p. 1)"
    first_text = paragraphs[0]["text"] if paragraphs else PLACEHOLDER
    figures = _mock_figures(paragraphs)
    frontmatter = {
        "type": "paper",
        "paper_id": paper_id,
        "title": metadata["title"],
        "year": metadata["year"],
        "authors": metadata["authors"],
        "document_type": metadata["document_type"],
        "venue": metadata.get("venue"),
        "doi": metadata.get("doi"),
        "paths": metadata["paths"],
        "status": "reviewed",
        "splitter_version": metadata["splitter_version"],
        "tags": ["paper"],
    }
    body = f"""---
{yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()}
---

## One-sentence takeaway

Mock TL;DR generated from deterministic extracted text for plumbing verification. {citation}

## Context / motivation

- {first_text[:240]} {citation}

## Methods summary

- Mock mode did not infer methods beyond extracted text; use real Hermes enrichment for scholarly detail. {citation}

## Key results

- Mock mode found extracted text and preserved a paragraph citation for downstream testing. {citation}

## Discussion / interpretation

- Mock mode does not add interpretation beyond the extracted paragraph. {citation}

## Limitations

- Mock mode is a deterministic placeholder and should be replaced by Hermes review before research use. {citation}

## Figures and tables

{figures}

## Concepts

- Paper

## Useful quotes

> {first_text[:220]} {citation}

## Open questions

- Replace this mock note with Hermes-reviewed synthesis.

## Extraction quality

Characters extracted: {sum(len(row["text"]) for row in paragraphs)} across {len({row["page"] for row in paragraphs}) if paragraphs else 0} page(s).
"""
    return body


def _mock_figures(paragraphs: list[dict]) -> str:
    for row in paragraphs:
        refs = row.get("figure_refs") or []
        if refs:
            return "\n".join(f"- {ref}, p. {row['page']}: detected mention in extracted text." for ref in refs)
    return PLACEHOLDER


def _status_key_for_step(step: str) -> str:
    if step == "extract":
        return "text_extracted"
    if step == "metadata":
        return "metadata_done"
    if step == "tldr":
        return "tldr_done"
    return step


def _exception_text(exc: Exception) -> str:
    if isinstance(exc, HermesStepError):
        return str(exc).strip()
    return str(exc)


def _combine_hermes_output(stdout: str, stderr: str) -> str:
    parts = []
    if stdout.strip():
        parts.append("stdout:\n" + stdout.strip())
    if stderr.strip():
        parts.append("stderr:\n" + stderr.strip())
    return "\n\n".join(parts).strip()


def _is_terminal_provider_failure(text: str) -> bool:
    normalized = text.lower()
    terminal_patterns = (
        r"\bhttp\s*429\b",
        r"\b429\b.*\b(usage|quota|rate limit|limit)\b",
        r"\busage limit\b",
        r"\bquota\b",
        r"\binsufficient[_ -]?quota\b",
        r"\brate limit\b",
        r"\binvalid api key\b",
        r"\binvalid_api_key\b",
        r"\bunauthorized\b",
        r"\bhttp\s*401\b",
        r"\bhttp\s*403\b",
        r"\bbilling\b",
        r"\bcredit\b",
        r"\bcredits\b",
    )
    return any(re.search(pattern, normalized) for pattern in terminal_patterns)


class HermesTerminalSession:
    def __init__(
        self,
        config: Config,
        cwd: Path,
        launch: bool = True,
        ready_timeout: float = 20.0,
    ) -> None:
        self.config = config
        self.cwd = cwd
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        self.run_dir = config.project_root / "data" / "hermes_runs" / run_id
        self.requests_dir = self.run_dir / "requests"
        self.results_dir = self.run_dir / "results"
        self.logs_dir = self.run_dir / "logs"
        for path in (self.requests_dir, self.results_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._counter = 0
        self._closed = False
        if launch:
            self._launch_terminal()
            self._wait_ready(ready_timeout)

    def __enter__(self) -> "HermesTerminalSession":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def run_step(self, skill: str, full_prompt: str) -> tuple[str, str]:
        self._counter += 1
        step_id = f"{self._counter:04d}-{_safe_step_name(skill)}"
        request_path = self.requests_dir / f"{step_id}.json"
        result_path = self.results_dir / f"{step_id}.json"
        command = _hermes_chat_command(self.config, self.cwd, full_prompt, quiet=False)
        request = {"id": step_id, "skill": skill, "command": command}
        _write_json_atomic(request_path, request)
        lineage = _hermes_session_name(self.config) if _hermes_reuse_session(self.config) else "new session"
        announce(f"Hermes running in Terminal.app: skill={skill}, lineage={lineage}, log={self.logs_dir / (step_id + '.log')}")
        result = self._wait_result(result_path)
        stdout = str(result.get("stdout") or "")
        stderr = str(result.get("stderr") or "")
        returncode = int(result.get("returncode", 1))
        if returncode != 0:
            raise HermesStepError(skill, returncode, stdout, stderr)
        return stdout, stderr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            (self.run_dir / "stop").write_text(timestamp() + "\n", encoding="utf-8")
        except OSError:
            pass

    def _launch_terminal(self) -> None:
        terminal_app = str(self.config.get("hermes", "terminal_app", "terminal") or "terminal").lower()
        if terminal_app != "terminal":
            raise RuntimeError("Only hermes.terminal_app: terminal is currently supported. Set hermes.output_mode: inline for headless use.")
        keep_open = _config_bool(self.config, "hermes", "terminal_keep_open", True)
        shell_command = _terminal_worker_shell_command(self.config, self.cwd, self.run_dir, keep_open)
        script = (
            'tell application "Terminal"\n'
            "  activate\n"
            f"  do script {_applescript_string(shell_command)}\n"
            "end tell"
        )
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown osascript failure"
            raise RuntimeError(
                "Could not launch Terminal.app for Hermes output. "
                "Set hermes.output_mode: inline to run inside the current terminal. "
                f"Terminal launch error: {detail}"
            )

    def _wait_ready(self, timeout: float) -> None:
        ready_path = self.run_dir / "ready"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if ready_path.exists():
                return
            time.sleep(0.1)
        raise RuntimeError(
            "Terminal.app launched, but the Hermes terminal worker did not become ready. "
            "Set hermes.output_mode: inline to run inside the current terminal."
        )

    def _wait_result(self, result_path: Path) -> dict[str, Any]:
        while not result_path.exists():
            time.sleep(0.25)
        return json.loads(result_path.read_text(encoding="utf-8"))


def _safe_step_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return safe or "hermes"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _terminal_worker_shell_command(config: Config, cwd: Path, run_dir: Path, keep_open: bool) -> str:
    keep_open_flag = " --keep-open" if keep_open else ""
    return (
        f"cd {shlex.quote(str(cwd))}; "
        f"PYTHONPATH={shlex.quote(str(cwd))}:$PYTHONPATH "
        f"{shlex.quote(sys.executable)} -m syoko.hermes_terminal_worker "
        f"--run-dir {shlex.quote(str(run_dir))} --cwd {shlex.quote(str(cwd))}{keep_open_flag}"
    )


def _applescript_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _hermes_output_mode(config: Config | None) -> str:
    if config is None:
        return "inline"
    mode = str(config.get("hermes", "output_mode", "terminal") or "terminal").lower()
    if mode not in {"terminal", "inline"}:
        raise RuntimeError("Unsupported hermes.output_mode. Use 'terminal' or 'inline'.")
    return mode


def _config_bool(config: Config, section: str, key: str, default: bool) -> bool:
    value = config.get(section, key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def run_hermes_step(
    skill: str,
    prompt: str,
    cwd: Path,
    config: Config | None = None,
    heartbeat_interval: float = 30.0,
    poll_interval: float = 1.0,
    hermes_runner: HermesTerminalSession | None = None,
) -> None:
    full_prompt = (
        f"Read AGENTS.md and .hermes/skills/{skill}/SKILL.md first. "
        f"Then complete this task exactly:\n\n{prompt}"
    )
    if hermes_runner is not None:
        stdout, stderr = hermes_runner.run_step(skill, full_prompt)
        _rename_bootstrapped_session(config, cwd, stdout, stderr)
        return
    if _hermes_output_mode(config) == "terminal":
        with HermesTerminalSession(config, cwd) as runner:
            stdout, stderr = runner.run_step(skill, full_prompt)
            _rename_bootstrapped_session(config, cwd, stdout, stderr)
        return
    process = subprocess.Popen(
        _hermes_chat_command(config, cwd, full_prompt, quiet=True),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    started_at = time.monotonic()
    state = {"last_output_at": started_at}
    state_lock = threading.Lock()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    readers = [
        threading.Thread(
            target=_stream_hermes_pipe,
            args=(process.stdout, skill, stdout_lines, state, state_lock),
            daemon=True,
        ),
        threading.Thread(
            target=_stream_hermes_pipe,
            args=(process.stderr, skill, stderr_lines, state, state_lock),
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()

    last_heartbeat_at = started_at
    while process.poll() is None:
        now = time.monotonic()
        with state_lock:
            last_output_at = state["last_output_at"]
        if now - last_output_at >= heartbeat_interval and now - last_heartbeat_at >= heartbeat_interval:
            announce(f"Hermes still running: skill={skill}, elapsed={format_duration(now - started_at)}")
            last_heartbeat_at = now
        time.sleep(max(min(poll_interval, heartbeat_interval), 0.01))
    process.wait()
    for reader in readers:
        reader.join()
    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_lines)
    if process.returncode != 0:
        raise HermesStepError(skill, process.returncode, stdout, stderr)
    _rename_bootstrapped_session(config, cwd, stdout, stderr)


def _hermes_chat_command(config: Config | None, cwd: Path, prompt: str, quiet: bool = True) -> list[str]:
    command = ["hermes", "chat"]
    if quiet:
        command.append("--quiet")
    command.append("--yolo")
    if _hermes_reuse_session(config):
        session_name = _hermes_session_name(config)
        if _hermes_session_exists(session_name, cwd):
            command.extend(["--continue", session_name])
        elif _hermes_auto_create_session(config):
            announce(f"Hermes session '{session_name}' not found; bootstrapping and naming the first run.")
        else:
            raise RuntimeError(
                f"Hermes session '{session_name}' does not exist. "
                f"Create it with `hermes chat --continue {session_name}` or enable hermes.auto_create_session."
            )
    command.extend(["--query", prompt])
    return command


def _hermes_reuse_session(config: Config | None) -> bool:
    if config is None:
        return False
    return bool(config.get("hermes", "reuse_session", True))


def _hermes_auto_create_session(config: Config | None) -> bool:
    if config is None:
        return False
    return bool(config.get("hermes", "auto_create_session", True))


def _hermes_session_name(config: Config | None) -> str:
    if config is None:
        return "syoko"
    return str(config.get("hermes", "session_name", "syoko") or "syoko")


def _hermes_session_exists(session_name: str, cwd: Path) -> bool:
    result = subprocess.run(
        ["hermes", "sessions", "list"],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Could not list Hermes sessions.")
    return any(line.startswith(session_name + " ") or line.strip() == session_name for line in result.stdout.splitlines())


def _rename_bootstrapped_session(config: Config | None, cwd: Path, stdout: str, stderr: str) -> None:
    if not (_hermes_reuse_session(config) and _hermes_auto_create_session(config)):
        return
    session_name = _hermes_session_name(config)
    if _hermes_session_exists(session_name, cwd):
        return
    session_id = _extract_session_id(stdout + "\n" + stderr)
    if not session_id:
        raise HermesSessionSetupError(
            "Hermes finished but did not report a session identifier, so Syoko could not name the shared "
            f"Hermes session '{session_name}'. Create/rename the session manually or disable hermes.reuse_session."
        )
    result = subprocess.run(
        ["hermes", "sessions", "rename", session_id, session_name],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise HermesSessionSetupError(result.stderr.strip() or result.stdout.strip() or f"Could not rename Hermes session {session_id}.")
    announce(f"Hermes session '{session_name}' is ready: {session_id}")


def _extract_session_id(text: str) -> str | None:
    patterns = (
        r"\bsession_id:\s*([A-Za-z0-9_-]+)",
        r"\bhermes\s+--resume\s+([A-Za-z0-9_-]+)",
        r"(?m)^\s*Session:\s*([A-Za-z0-9_-]+)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def _stream_hermes_pipe(
    pipe: Any,
    skill: str,
    captured: list[str],
    state: dict[str, float],
    state_lock: threading.Lock,
) -> None:
    if pipe is None:
        return
    for line in iter(pipe.readline, ""):
        captured.append(line)
        text = line.rstrip()
        if not text:
            continue
        with state_lock:
            state["last_output_at"] = time.monotonic()
        announce(f"Hermes {skill}: {text}")
    close = getattr(pipe, "close", None)
    if callable(close):
        close()


def paper_dir_for(config: Config, paper_id: str) -> Path:
    return config.storage_path("extracted_dir") / paper_id


def artifact_paths(config: Config, row: dict) -> dict[str, str]:
    paper_id = row["paper_id"]
    return {
        "metadata": f"data/extracted/{paper_id}/metadata.json",
        "tldr": f"data/extracted/{paper_id}/tldr.md",
        "paragraphs": f"data/extracted/{paper_id}/paragraphs.jsonl",
        "full_text": f"data/extracted/{paper_id}/full_text.txt",
        "source_pdf": row["absolute_path"],
    }


def read_status(config: Config, paper_id: str) -> dict[str, Any]:
    path = paper_dir_for(config, paper_id) / "status.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _mark_status(config: Config, paper_id: str, step: str, done: bool, error: str | None) -> None:
    paper_dir = paper_dir_for(config, paper_id)
    paper_dir.mkdir(parents=True, exist_ok=True)
    status = read_status(config, paper_id)
    status[step] = {"done": done, "at": timestamp() if done else None, "error": error}
    (paper_dir / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sync_metadata_status(config: Config, paper_id: str) -> None:
    metadata_path = paper_dir_for(config, paper_id) / "metadata.json"
    if not metadata_path.exists():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    status = read_status(config, paper_id)
    metadata["digest_status"] = {
        "text_extracted": status.get("text_extracted", {"done": False, "at": None, "error": None}),
        "metadata_done": status.get("metadata_done", {"done": False, "at": None, "error": None}),
        "tldr_done": status.get("tldr_done", {"done": False, "at": None, "error": None}),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_failures(config: Config, failures: list[dict]) -> None:
    if not failures:
        return
    path = config.storage_path("extracted_dir") / "_digest_failures.jsonl"
    existing = read_jsonl(path)
    write_jsonl(path, existing + failures)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
