"""Preview and model summary generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AppConfig
from .mesh_processing import pointcloud_stats
from .utils import ensure_dir, write_json


def generate_preview(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    ensure_dir(config.paths.outputs_dir / "previews")
    dense = config.paths.outputs_dir / "pointcloud" / "fused.ply"
    mesh_stats_file = config.paths.outputs_dir / "mesh" / "mesh_stats.json"
    summary: dict[str, Any] = {
        "sparse_model": str(config.paths.outputs_dir / "sparse"),
        "dense_pointcloud": pointcloud_stats(dense),
        "mesh_stats_file": str(mesh_stats_file),
        "preview_png": None,
        "message": "No fake preview generated when no real model exists.",
    }
    write_json(config.paths.outputs_dir / "previews" / "model_summary.json", summary)
    write_json(config.paths.outputs_dir / "previews" / "camera_trajectory.json", {"cameras": [], "message": "Camera export waits for real COLMAP output."})
    ply = config.paths.outputs_dir / "previews" / "camera_trajectory.ply"
    if not dry_run:
        ply.write_text("ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n", encoding="utf-8")
    return {"status": "dry-run" if dry_run else "ok", **summary}
