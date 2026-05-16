from __future__ import annotations

import argparse
import json
import os
import pty
import select
import subprocess
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visible Terminal worker for syoko Hermes calls.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--keep-open", action="store_true")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    requests_dir = run_dir / "requests"
    results_dir = run_dir / "results"
    logs_dir = run_dir / "logs"
    for path in (requests_dir, results_dir, logs_dir):
        path.mkdir(parents=True, exist_ok=True)

    (run_dir / "ready").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    print(f"Syoko Hermes terminal worker ready: {run_dir}", flush=True)

    try:
        while not (run_dir / "stop").exists():
            request = _next_request(requests_dir, results_dir)
            if request is None:
                time.sleep(0.25)
                continue
            _run_request(request, results_dir, logs_dir, Path(args.cwd))
    finally:
        print("Syoko Hermes terminal worker finished.", flush=True)
        if args.keep_open:
            print("You can close this Terminal window when you are done reviewing Hermes output.", flush=True)
            try:
                input("Press Enter to close this worker...")
            except EOFError:
                pass
    return 0


def _next_request(requests_dir: Path, results_dir: Path) -> Path | None:
    for request in sorted(requests_dir.glob("*.json")):
        if not (results_dir / request.name).exists():
            return request
    return None


def _run_request(request_path: Path, results_dir: Path, logs_dir: Path, cwd: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    step_id = request_path.stem
    skill = request.get("skill", "hermes")
    command = request["command"]
    log_path = logs_dir / f"{step_id}.log"
    result_path = results_dir / request_path.name

    print("\n" + "=" * 80, flush=True)
    print(f"Syoko Hermes step: {skill}", flush=True)
    print("Command: " + " ".join(command), flush=True)
    print("=" * 80, flush=True)

    returncode, output = _run_pty(command, cwd, log_path)
    result = {
        "id": step_id,
        "skill": skill,
        "returncode": returncode,
        "stdout": output,
        "stderr": "",
        "log_path": str(log_path),
    }
    tmp = result_path.with_suffix(result_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(result_path)
    print(f"Syoko Hermes step finished: {skill} exit={returncode}", flush=True)


def _run_pty(command: list[str], cwd: Path, log_path: Path) -> tuple[int, str]:
    master_fd, slave_fd = pty.openpty()
    output_chunks: list[bytes] = []
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
    )
    os.close(slave_fd)
    try:
        with log_path.open("wb") as log_handle:
            while True:
                ready, _, _ = select.select([master_fd], [], [], 0.25)
                if master_fd in ready:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        chunk = b""
                    if chunk:
                        output_chunks.append(chunk)
                        log_handle.write(chunk)
                        log_handle.flush()
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    elif process.poll() is not None:
                        break
                if process.poll() is not None:
                    while True:
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            chunk = b""
                        if not chunk:
                            break
                        output_chunks.append(chunk)
                        log_handle.write(chunk)
                        sys.stdout.buffer.write(chunk)
                    log_handle.flush()
                    sys.stdout.buffer.flush()
                    break
    finally:
        os.close(master_fd)
    return process.wait(), b"".join(output_chunks).decode("utf-8", errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
