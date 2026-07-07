"""Open3D mesh cleanup and statistics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppConfig
from .utils import ensure_dir, write_json

try:
    import open3d as o3d
except ImportError:  # pragma: no cover
    o3d = None  # type: ignore[assignment]


def mesh_stats(mesh: Any) -> dict[str, Any]:
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(triangles)),
        "bbox_min": [float(x) for x in bbox.min_bound],
        "bbox_max": [float(x) for x in bbox.max_bound],
        "size": [float(x) for x in extent],
    }


def clean_mesh(config: AppConfig, input_mesh: Path | None = None, dry_run: bool = False, reference_distance: float | None = None, point_a: list[float] | None = None, point_b: list[float] | None = None) -> dict[str, Any]:
    scene = config.project.scene_name
    mesh_path = input_mesh or _find_mesh(config)
    if mesh_path is None:
        return {"status": "skipped", "reason": "No mesh found. No fake mesh was generated."}
    cleaned = config.paths.outputs_dir / "mesh" / f"{scene}_cleaned.ply"
    simplified = config.paths.outputs_dir / "mesh" / f"{scene}_simplified.ply"
    scaled = config.paths.outputs_dir / "mesh" / f"{scene}_scaled.ply"
    ensure_dir(cleaned.parent)
    if dry_run:
        return {"status": "dry-run", "input": str(mesh_path), "outputs": [str(cleaned), str(simplified)]}
    if o3d is None:
        return {"status": "skipped", "reason": "Open3D is not installed."}
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        return {"status": "failed", "reason": f"Mesh could not be read or is empty: {mesh_path}"}
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(cleaned), mesh)
    result = {"status": "ok", "input": str(mesh_path), "cleaned": str(cleaned), "stats": mesh_stats(mesh)}
    if config.mesh.simplify_enabled and len(mesh.triangles) > config.mesh.target_triangle_count:
        simp = mesh.simplify_quadric_decimation(config.mesh.target_triangle_count)
        simp.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(simplified), simp)
        result["simplified"] = str(simplified)
        result["simplified_stats"] = mesh_stats(simp)
    if reference_distance and point_a and point_b:
        dist = math.dist(point_a, point_b)
        if dist > 0:
            scale = reference_distance / dist
            mesh.scale(scale, center=(0, 0, 0))
            o3d.io.write_triangle_mesh(str(scaled), mesh)
            result["scaled"] = str(scaled)
            result["scale"] = scale
    write_json(config.paths.outputs_dir / "mesh" / "mesh_stats.json", result)
    return result


def pointcloud_stats(path: Path) -> dict[str, Any]:
    if not path.exists() or o3d is None:
        return {"exists": path.exists(), "points": 0}
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return {"exists": True, "points": 0}
    bbox = pcd.get_axis_aligned_bounding_box()
    return {"exists": True, "points": int(len(pts)), "bbox_min": [float(x) for x in bbox.min_bound], "bbox_max": [float(x) for x in bbox.max_bound]}


def _find_mesh(config: AppConfig) -> Path | None:
    candidates = [
        config.paths.outputs_dir / "mesh" / f"{config.project.scene_name}_refined.ply",
        config.paths.outputs_dir / "mesh" / f"{config.project.scene_name}_raw.ply",
        config.paths.outputs_dir / "mesh" / f"{config.project.scene_name}_poisson.ply",
    ]
    return next((p for p in candidates if p.exists()), None)
