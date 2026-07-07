"""YAML configuration loading and validation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigError
from .utils import PROJECT_ROOT, resolve_project_path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        elif key != "extends":
            result[key] = copy.deepcopy(value)
    return result


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    scene_name: str


@dataclass(frozen=True)
class PathConfig:
    input_video: Path
    frames_dir: Path
    selected_frames_dir: Path
    colmap_images_dir: Path | None
    rejected_frames_dir: Path
    colmap_workspace: Path
    openmvs_workspace: Path
    outputs_dir: Path


@dataclass(frozen=True)
class ToolConfig:
    ffmpeg: str
    ffprobe: str
    colmap: str
    openmvs_bin_dir: str
    blender: str


@dataclass(frozen=True)
class VideoConfig:
    target_fps: float
    start_time: float
    end_time: float | None
    max_frames: int
    resize_max_width: int
    image_format: str
    jpeg_quality: int


@dataclass(frozen=True)
class QualityConfig:
    enabled: bool
    blur_threshold: float
    brightness_min: float
    brightness_max: float
    dark_pixel_threshold: int
    bright_pixel_threshold: int
    max_dark_ratio: float
    max_bright_ratio: float
    duplicate_similarity_threshold: float
    duplicate_neighbor_window: int
    minimum_selected_frames: int


@dataclass(frozen=True)
class ColmapConfig:
    database_path: Path
    camera_model: str
    single_camera: bool
    matcher: str
    use_gpu: bool
    sequential_overlap: int
    loop_detection: bool
    minimum_registration_rate: float
    warning_registration_rate: float


@dataclass(frozen=True)
class DenseConfig:
    max_image_size: int
    geom_consistency: bool


@dataclass(frozen=True)
class MeshConfig:
    preferred_method: str
    fallback_method: str
    remove_small_components: bool
    simplify_enabled: bool
    target_triangle_count: int


@dataclass(frozen=True)
class ReportConfig:
    generate_json: bool
    generate_html: bool
    generate_csv: bool


@dataclass(frozen=True)
class RuntimeConfig:
    resume: bool
    dry_run: bool
    keep_intermediate_files: bool


@dataclass(frozen=True)
class AppConfig:
    root: Path
    source_file: Path
    project: ProjectConfig
    paths: PathConfig
    tools: ToolConfig
    video: VideoConfig
    quality_filter: QualityConfig
    colmap: ColmapConfig
    dense: DenseConfig
    mesh: MeshConfig
    report: ReportConfig
    runtime: RuntimeConfig
    raw: dict[str, Any]

    @property
    def reports_dir(self) -> Path:
        return self.paths.outputs_dir / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.reports_dir / "logs"


def load_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> AppConfig:
    path = resolve_project_path(config_path)
    data = _load_yaml_with_extends(path)
    if overrides:
        data = _deep_merge(data, overrides)
    return _build_config(path, data)


def _load_yaml_with_extends(path: Path) -> dict[str, Any]:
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
        parent_data = _load_yaml_with_extends(parent_path)
        return _deep_merge(parent_data, data)
    return data


def _require(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ConfigError(f"Missing required config field: {dotted}")
        cur = cur[part]
    return cur


def _range(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ConfigError(f"Config field {name} must be between {low} and {high}, got {value}")


def _build_config(source: Path, data: dict[str, Any]) -> AppConfig:
    root = PROJECT_ROOT
    paths = PathConfig(
        input_video=resolve_project_path(_require(data, "paths.input_video"), root),
        frames_dir=resolve_project_path(_require(data, "paths.frames_dir"), root),
        selected_frames_dir=resolve_project_path(_require(data, "paths.selected_frames_dir"), root),
        colmap_images_dir=resolve_project_path(data["paths"]["colmap_images_dir"], root) if data.get("paths", {}).get("colmap_images_dir") else None,
        rejected_frames_dir=resolve_project_path(_require(data, "paths.rejected_frames_dir"), root),
        colmap_workspace=resolve_project_path(_require(data, "paths.colmap_workspace"), root),
        openmvs_workspace=resolve_project_path(_require(data, "paths.openmvs_workspace"), root),
        outputs_dir=resolve_project_path(_require(data, "paths.outputs_dir"), root),
    )
    colmap_database = resolve_project_path(_require(data, "colmap.database_path"), root)
    video = VideoConfig(**_require(data, "video"))
    quality = QualityConfig(**_require(data, "quality_filter"))
    colmap = ColmapConfig(database_path=colmap_database, **{k: v for k, v in _require(data, "colmap").items() if k != "database_path"})
    _range("video.target_fps", video.target_fps, 0.01, 240)
    _range("video.jpeg_quality", video.jpeg_quality, 1, 100)
    _range("quality_filter.max_dark_ratio", quality.max_dark_ratio, 0, 1)
    _range("quality_filter.max_bright_ratio", quality.max_bright_ratio, 0, 1)
    _range("quality_filter.duplicate_similarity_threshold", quality.duplicate_similarity_threshold, 0, 1)
    _range("colmap.minimum_registration_rate", colmap.minimum_registration_rate, 0, 1)
    _range("colmap.warning_registration_rate", colmap.warning_registration_rate, 0, 1)
    if video.end_time is not None and video.end_time <= video.start_time:
        raise ConfigError("Config field video.end_time must be greater than video.start_time")
    if colmap.camera_model not in {"OPENCV", "SIMPLE_RADIAL", "PINHOLE"}:
        raise ConfigError("Config field colmap.camera_model must be OPENCV, SIMPLE_RADIAL, or PINHOLE")
    if colmap.matcher not in {"sequential", "exhaustive"}:
        raise ConfigError("Config field colmap.matcher must be sequential or exhaustive")
    return AppConfig(
        root=root,
        source_file=source,
        project=ProjectConfig(**_require(data, "project")),
        paths=paths,
        tools=ToolConfig(**_require(data, "tools")),
        video=video,
        quality_filter=quality,
        colmap=colmap,
        dense=DenseConfig(**_require(data, "dense")),
        mesh=MeshConfig(**_require(data, "mesh")),
        report=ReportConfig(**_require(data, "report")),
        runtime=RuntimeConfig(**_require(data, "runtime")),
        raw=data,
    )
