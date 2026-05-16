from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config


class ResetDataError(RuntimeError):
    pass


def reset_data(config: Config, yes: bool = False) -> dict[str, str]:
    if not yes:
        raise ResetDataError("Refusing to reset data without --yes.")

    project_root = config.project_root.resolve()
    data_dir = project_root / "data"
    expected_text = str(data_dir)
    if str(data_dir) != expected_text or data_dir.name != "data" or data_dir.parent != project_root:
        raise ResetDataError(f"Refusing suspicious data path: {data_dir}")

    papers_dir = config.papers_dir.resolve()
    if data_dir == papers_dir or data_dir in papers_dir.parents or papers_dir in data_dir.parents:
        raise ResetDataError(f"Refusing to reset because data_dir and papers_dir overlap: {data_dir} / {papers_dir}")

    if data_dir.exists():
        if data_dir.is_symlink():
            raise ResetDataError(f"Refusing to reset symlinked data directory: {data_dir}")
        if not data_dir.is_dir():
            raise ResetDataError(f"Refusing to reset non-directory data path: {data_dir}")
        shutil.rmtree(data_dir)

    for child in ("index", "extracted", "search", "questions", "hermes_runs"):
        (data_dir / child).mkdir(parents=True, exist_ok=True)
    return {"data_dir": str(data_dir)}
