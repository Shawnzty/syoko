from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = "config.yaml"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    config_path: Path

    @property
    def project_root(self) -> Path:
        return self._resolve_path(self.raw["paths"]["project_root"], self.config_path.parent)

    @property
    def papers_dir(self) -> Path:
        return self._resolve_path(self.raw["paths"]["papers_dir"], self.project_root)

    def storage_path(self, key: str) -> Path:
        return self._resolve_path(self.raw["storage"][key], self.project_root)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        value = self.raw.get(section, {}).get(key, default)
        return value

    def with_overrides(self, overrides: dict[str, dict[str, Any]] | None) -> "Config":
        if not overrides:
            return self
        merged = _deep_copy(self.raw)
        for section, values in overrides.items():
            merged.setdefault(section, {})
            for key, value in values.items():
                if value is not None:
                    merged[section][key] = value
        return Config(merged, self.config_path)

    def ensure_storage_dirs(self) -> None:
        for key in ("paper_index", "search_db", "question_dir"):
            self.storage_path(key).parent.mkdir(parents=True, exist_ok=True)
        self.storage_path("extracted_dir").mkdir(parents=True, exist_ok=True)
        self.storage_path("question_dir").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _resolve_path(value: str | Path, base: Path) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        return (base / path).resolve()


def load_config(path: str | Path | None = None, overrides: dict[str, dict[str, Any]] | None = None) -> Config:
    config_path = Path(path or DEFAULT_CONFIG).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    _validate_minimal_config(raw, config_path)
    return Config(raw, config_path).with_overrides(overrides)


def _validate_minimal_config(raw: dict[str, Any], config_path: Path) -> None:
    required = {
        "paths": ("project_root", "papers_dir"),
        "storage": ("paper_index", "extracted_dir", "search_db", "question_dir"),
        "digest": ("splitter_version",),
        "search": ("default_limit",),
        "ask": ("default_length", "answer_filename_date_format"),
    }
    for section, keys in required.items():
        if not isinstance(raw.get(section), dict):
            raise ConfigError(f"{config_path}: missing section {section!r}")
        for key in keys:
            if key not in raw[section]:
                raise ConfigError(f"{config_path}: missing {section}.{key}")


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _deep_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deep_copy(v) for v in value]
    return value
