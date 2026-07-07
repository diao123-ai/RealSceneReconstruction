"""Configuration support for the legacy/global upgrade pipeline."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigError
from .utils import PROJECT_ROOT, ensure_parent, resolve_project_path, write_json


REQUIRED_SECTIONS = {
    "paths",
    "frame_extraction",
    "keyframe_selection",
    "colmap",
    "matching",
    "mapping",
    "openmvs",
    "logging",
}


@dataclass(frozen=True)
class UpgradeConfig:
    """Validated YAML data with project-relative path helpers."""

    source_file: Path
    root: Path
    raw: dict[str, Any]

    def path(self, dotted: str, default: str | Path | None = None) -> Path:
        value = get_nested(self.raw, dotted, default)
        if value is None:
            raise ConfigError(f"Missing required path config field: {dotted}")
        return resolve_project_path(value, self.root)

    @property
    def reports_dir(self) -> Path:
        return self.path("paths.reports_dir", "outputs/reports")

    @property
    def logs_dir(self) -> Path:
        return self.path("paths.logs_dir", "outputs/logs")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge two mappings without mutating either input."""

    result = copy.deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_nested(data: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def load_upgrade_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> UpgradeConfig:
    """Load, merge, and validate a YAML config for the upgraded pipeline."""

    source = resolve_project_path(config_path)
    data = _load_yaml(source)
    if overrides:
        data = deep_merge(data, overrides)
    validate_upgrade_config(data)
    return UpgradeConfig(source_file=source, root=PROJECT_ROOT, raw=data)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML parse error in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Top-level YAML value must be a mapping: {path}")
    parent = data.get("extends")
    if parent:
        parent_path = resolve_project_path(parent, path.parent)
        return deep_merge(_load_yaml(parent_path), data)
    return data


def validate_upgrade_config(data: dict[str, Any]) -> None:
    missing = sorted(section for section in REQUIRED_SECTIONS if section not in data)
    if missing:
        raise ConfigError(f"Missing required config sections: {', '.join(missing)}")
    for field in [
        "paths.keyframes_dir",
        "paths.reconstruction_dir",
        "paths.reports_dir",
        "paths.logs_dir",
        "keyframe_selection.blur_threshold",
        "keyframe_selection.min_time_gap",
        "keyframe_selection.max_time_gap",
        "colmap.camera_model",
        "matching.strategy",
        "mapping.allow_incremental_fallback",
    ]:
        if get_nested(data, field) is None:
            raise ConfigError(f"Missing required config field: {field}")
    if get_nested(data, "colmap.camera_model") not in {"OPENCV", "SIMPLE_RADIAL", "PINHOLE", "OPENCV_FISHEYE"}:
        raise ConfigError("Config field colmap.camera_model must be OPENCV, SIMPLE_RADIAL, PINHOLE, or OPENCV_FISHEYE")
    if get_nested(data, "matching.strategy") not in {"sequential", "spatial", "exhaustive"}:
        raise ConfigError("Config field matching.strategy must be sequential, spatial, or exhaustive")


def save_config_snapshot(config: UpgradeConfig, run_dir: Path) -> Path:
    """Persist the exact loaded configuration under a run directory."""

    snapshot = run_dir / "config_snapshot.json"
    ensure_parent(snapshot)
    write_json(snapshot, config.raw)
    return snapshot
