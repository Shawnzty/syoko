from __future__ import annotations

import sys
import time
from collections import deque

from .termstyle import fail_text, ok_text, paint, paper_text, path_text, warn_text


class Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = max(total, 0)
        self.started_at = time.time()
        self.done = 0
        self.failures = 0
        self.rates: deque[float] = deque(maxlen=20)
        self.header_printed = False

    def step(self, current: str, stage: str, failed: bool = False) -> None:
        now = time.time()
        self.done += 1
        if failed:
            self.failures += 1
        self.rates.append(now)
        self.render(current, stage)

    def begin(self, current: str, stage: str) -> None:
        self.render(current, stage)

    def render(self, current: str, stage: str, note: str | None = None) -> None:
        if not self.header_printed:
            print(stage_header(self.label, self.total), file=sys.stderr, flush=True)
            self.header_printed = True
        elapsed = time.time() - self.started_at
        pct = int((self.done / self.total) * 100) if self.total else 100
        avg = elapsed / self.done if self.done else 0
        remaining = max(self.total - self.done, 0) * avg
        status = fail_text("FAIL") if self.failures else ok_text("OK")
        fields = [
            f"{paint(f'{self.done}/{self.total}', 'bold')} {paint(f'{pct:3d}%', 'blue')}",
            f"elapsed {paint(format_duration(elapsed), 'dim')}",
            f"eta {paint(format_duration(remaining), 'dim')}",
            f"fail {fail_text(self.failures) if self.failures else paint(self.failures, 'green')}",
            f"step {paint(stage, 'magenta')}",
            f"paper {paper_text(current)}",
            status,
        ]
        message = "  " + " | ".join(fields)
        if note:
            message += f" | {paint_note(note)}"
        print(message, file=sys.stderr, flush=True)


def stage_header(label: str, total: int) -> str:
    short_label = {
        "Extracting text": "Extract",
        "Enriching papers": "Enrich",
    }.get(label, label)
    return f"\n{paint(short_label, 'bold', 'cyan')} {paint(f'{total} item(s)', 'dim')}"


def paint_note(note: str) -> str:
    lowered = note.lower()
    if "terminal.app" in lowered or "hermes" in lowered:
        return warn_text(note)
    return paint(note, "dim")


def announce(message: str, level: str = "info") -> None:
    print(format_announcement(message, level), file=sys.stderr, flush=True)


def format_announcement(message: str, level: str = "info") -> str:
    if level == "success":
        prefix = ok_text("OK")
    elif level == "warning":
        prefix = warn_text("WARN")
    elif level == "error":
        prefix = fail_text("FAIL")
    else:
        prefix = paint("INFO", "blue", "bold")
    return f"{prefix} {style_message(message)}"


def style_message(message: str) -> str:
    if "log=" in message:
        head, tail = message.split("log=", 1)
        return head + "log=" + path_text(tail)
    if " in " in message and "/" in message:
        head, tail = message.rsplit(" in ", 1)
        if "/" in tail:
            return head + " in " + path_text(tail)
    if " at " in message and "/" in message:
        head, tail = message.rsplit(" at ", 1)
        if "/" in tail:
            return head + " at " + path_text(tail)
    return message


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
