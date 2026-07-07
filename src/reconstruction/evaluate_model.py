"""Sparse model metrics and legacy/global comparison reports."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from .global_config import UpgradeConfig
from .utils import ensure_parent, read_json, write_json


METRIC_ROWS = [
    ("Input images", "input_image_count"),
    ("Registered images", "registered_images"),
    ("Registration rate", "registration_rate"),
    ("3D points", "number_of_points3D"),
    ("Mean track length", "mean_track_length"),
    ("Mean reprojection error", "mean_reprojection_error"),
    ("Feature extraction time", "feature_extraction_time"),
    ("Matching time", "matching_time"),
    ("Mapping time", "mapping_time"),
    ("Total time", "total_time"),
]


def evaluate_sparse_model(scene: str, mode: str, model_dir: Path, config: UpgradeConfig, run_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract available sparse model metrics without inventing missing values."""

    images_txt = model_dir / "images.txt"
    points_txt = model_dir / "points3D.txt"
    input_count = int((run_status or {}).get("input_image_count", 0))
    registered = _registered_images(images_txt) if images_txt.exists() else "unavailable"
    points = _points(points_txt) if points_txt.exists() else "unavailable"
    reprojection = _mean_reprojection_error(points_txt) if points_txt.exists() else "unavailable"
    track = _mean_track_length(points_txt) if points_txt.exists() else "unavailable"
    timings = (run_status or {}).get("timings", {})
    metrics = {
        "scene": scene,
        "mode": mode,
        "model_dir": str(model_dir),
        "input_image_count": input_count,
        "selected_keyframe_count": input_count if mode == "global" else "unavailable",
        "total_images": input_count,
        "registered_images": registered,
        "registration_rate": round(registered / input_count, 6) if isinstance(registered, int) and input_count else "unavailable",
        "number_of_points3D": points,
        "number_of_observations": _observations(points_txt) if points_txt.exists() else "unavailable",
        "mean_track_length": track,
        "mean_observations_per_image": round(_observations(points_txt) / registered, 6) if points_txt.exists() and isinstance(registered, int) and registered else "unavailable",
        "mean_reprojection_error": reprojection,
        "feature_extraction_time": timings.get("feature_extraction_time", "unavailable"),
        "matching_time": timings.get("matching_time", "unavailable"),
        "mapping_time": timings.get("mapping_time", "unavailable"),
        "total_time": round(sum(v for v in timings.values() if isinstance(v, (int, float))), 3) if timings else "unavailable",
    }
    write_json(config.reports_dir / f"{scene}_{mode}_metrics.json", metrics)
    return metrics


def write_comparison(scene: str, config: UpgradeConfig) -> dict[str, str]:
    legacy = read_json(config.reports_dir / f"{scene}_legacy_metrics.json", {})
    global_metrics = read_json(config.reports_dir / f"{scene}_global_metrics.json", {})
    csv_path = config.reports_dir / f"{scene}_comparison.csv"
    md_path = config.reports_dir / f"{scene}_comparison.md"
    ensure_parent(csv_path)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Metric", "Legacy", "Global", "Change"])
        for label, key in METRIC_ROWS:
            old = legacy.get(key, "unavailable")
            new = global_metrics.get(key, "unavailable")
            writer.writerow([label, old, new, _change(old, new)])
    lines = ["| 指标 | Legacy | Global | 变化 |", "| --- | --- | --- | --- |"]
    for label, key in METRIC_ROWS:
        old = legacy.get(key, "unavailable")
        new = global_metrics.get(key, "unavailable")
        lines.append(f"| {label} | {old} | {new} | {_change(old, new)} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"markdown": str(md_path), "csv": str(csv_path)}


def _registered_images(path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#") and re.match(r"^\d+\s", line):
            count += 1
    return count


def _points(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#"))


def _observations(path: Path) -> int:
    total = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            total += max(0, (len(parts) - 8) // 2)
    return total


def _mean_track_length(path: Path) -> float | str:
    point_count = _points(path)
    return round(_observations(path) / point_count, 6) if point_count else "unavailable"


def _mean_reprojection_error(path: Path) -> float | str:
    errors = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            if len(parts) > 7:
                try:
                    errors.append(float(parts[7]))
                except ValueError:
                    pass
    return round(sum(errors) / len(errors), 6) if errors else "unavailable"


def _change(old: Any, new: Any) -> Any:
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return round(new - old, 6)
    return "unavailable"
