"""COLMAP sparse and dense reconstruction stages."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .command_runner import CommandRunner
from .config import AppConfig
from .environment import resolve_executable
from .exceptions import ToolMissingError
from .utils import copy_file, ensure_dir, write_json


def _colmap(config: AppConfig) -> str:
    exe = resolve_executable(config.tools.colmap, "colmap")
    if not exe:
        raise ToolMissingError("COLMAP was not found. Install COLMAP or set tools.colmap in YAML.")
    return exe


def _reconstruction_image_dir(config: AppConfig) -> Path:
    image_dir = config.paths.colmap_images_dir
    if image_dir and image_dir.exists() and any(image_dir.glob("*.*")):
        return image_dir
    return config.paths.selected_frames_dir


def _dense_fusion_paths(config: AppConfig) -> tuple[Path, Path, Path, Path]:
    dense_fused = config.paths.outputs_dir / "dense" / "fused.ply"
    dense_vis = Path(str(dense_fused) + ".vis")
    pointcloud_fused = config.paths.outputs_dir / "pointcloud" / "fused.ply"
    pointcloud_vis = Path(str(pointcloud_fused) + ".vis")
    return dense_fused, dense_vis, pointcloud_fused, pointcloud_vis


def run_sparse(config: AppConfig, dry_run: bool = False, force_dense: bool = False) -> dict[str, Any]:
    colmap = _colmap(config) if not dry_run else (resolve_executable(config.tools.colmap, "colmap") or "colmap")
    ensure_dir(config.paths.colmap_workspace)
    sparse_dir = config.paths.colmap_workspace / "sparse"
    ensure_dir(sparse_dir)
    image_dir = _reconstruction_image_dir(config)
    runner = CommandRunner(dry_run=dry_run)
    gpu = "1" if config.colmap.use_gpu else "0"
    matcher_cmd = [
        colmap, "sequential_matcher",
        "--database_path", str(config.colmap.database_path),
        "--SequentialMatching.overlap", str(config.colmap.sequential_overlap),
        "--SequentialMatching.loop_detection", "1" if config.colmap.loop_detection else "0",
        "--FeatureMatching.use_gpu", gpu,
    ]
    if config.colmap.matcher == "exhaustive":
        matcher_cmd = [
            colmap, "exhaustive_matcher",
            "--database_path", str(config.colmap.database_path),
            "--FeatureMatching.use_gpu", gpu,
        ]
    cmds = [
        ("04_colmap_feature_extractor.log", [
            colmap, "feature_extractor",
            "--database_path", str(config.colmap.database_path),
            "--image_path", str(image_dir),
            "--ImageReader.single_camera", "1" if config.colmap.single_camera else "0",
            "--ImageReader.camera_model", config.colmap.camera_model,
            "--FeatureExtraction.use_gpu", gpu,
        ]),
        ("05_colmap_matcher.log", matcher_cmd),
        ("06_colmap_mapper.log", [
            colmap, "mapper",
            "--database_path", str(config.colmap.database_path),
            "--image_path", str(image_dir),
            "--output_path", str(sparse_dir),
        ]),
    ]
    results = [runner.run(cmd, log_file=config.logs_dir / log) for log, cmd in cmds]
    if not dry_run and any(not r.ok for r in results):
        failed = [r.log_file for r in results if not r.ok][0]
        raise RuntimeError(f"COLMAP sparse reconstruction failed. See {failed}")
    model = None if dry_run else find_best_sparse_model(sparse_dir)
    if model:
        ensure_dir(config.paths.outputs_dir / "sparse")
        copy_tree(model, config.paths.outputs_dir / "sparse")
        runner.run([colmap, "model_analyzer", "--path", str(model)], log_file=config.logs_dir / "07_colmap_model_analyzer.log")
        runner.run([colmap, "model_converter", "--input_path", str(model), "--output_path", str(config.paths.outputs_dir / "sparse"), "--output_type", "TXT"], log_file=config.logs_dir / "07_colmap_model_converter.log")
    stats = analyze_sparse_outputs(config.paths.outputs_dir / "sparse", len(list(image_dir.glob("*.*"))))
    stats["reconstruction_image_source"] = "colmap_frames" if image_dir == config.paths.colmap_images_dir else "selected_frames"
    stats["image_dir"] = str(image_dir)
    if stats["registration_rate"] < config.colmap.minimum_registration_rate and not force_dense:
        stats["continue_dense"] = False
        stats["warning"] = "Registration rate is below the dense reconstruction threshold. Use --force-dense to continue."
    write_json(config.reports_dir / "sparse_summary.json", stats)
    return {"status": "dry-run" if dry_run else "ok", "commands": [cmd for _, cmd in cmds], **stats}


def find_best_sparse_model(sparse_dir: Path) -> Path | None:
    candidates = [p for p in sparse_dir.iterdir() if p.is_dir()] if sparse_dir.exists() else []
    if not candidates:
        return None
    def score(path: Path) -> int:
        images = path / "images.txt"
        if images.exists():
            return parse_registered_images(images)
        bin_file = path / "images.bin"
        return bin_file.stat().st_size if bin_file.exists() else 0
    return max(candidates, key=score)


def parse_registered_images(images_txt: Path) -> int:
    count = 0
    for line in images_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#") and re.match(r"^\d+\s", line):
            count += 1
    return count


def analyze_sparse_outputs(model_dir: Path, input_count: int) -> dict[str, Any]:
    registered = parse_registered_images(model_dir / "images.txt") if (model_dir / "images.txt").exists() else 0
    rate = registered / input_count if input_count else 0.0
    points = 0
    pts = model_dir / "points3D.txt"
    if pts.exists():
        points = sum(1 for line in pts.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#"))
    return {"input_images": input_count, "registered_images": registered, "registration_rate": round(rate, 4), "sparse_points": points, "continue_dense": rate >= 0.5}


def run_dense(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    colmap = _colmap(config) if not dry_run else (resolve_executable(config.tools.colmap, "colmap") or "colmap")
    sparse = config.paths.outputs_dir / "sparse"
    dense = config.paths.outputs_dir / "dense"
    dense_fused, dense_vis, pointcloud_fused, pointcloud_vis = _dense_fusion_paths(config)
    ensure_dir(dense)
    ensure_dir(pointcloud_fused.parent)
    runner = CommandRunner(dry_run=dry_run)
    if not sparse.exists() and not dry_run:
        raise RuntimeError(f"Sparse model not found: {sparse}")
    image_dir = _reconstruction_image_dir(config)
    cmds = [
        ("08_colmap_undistorter.log", [colmap, "image_undistorter", "--image_path", str(image_dir), "--input_path", str(sparse), "--output_path", str(dense), "--max_image_size", str(config.dense.max_image_size)]),
        ("09_colmap_patch_match.log", [colmap, "patch_match_stereo", "--workspace_path", str(dense), "--PatchMatchStereo.geom_consistency", "1" if config.dense.geom_consistency else "0", "--PatchMatchStereo.gpu_index", "0" if config.colmap.use_gpu else "-1"]),
        ("10_colmap_fusion.log", [colmap, "stereo_fusion", "--workspace_path", str(dense), "--input_type", "geometric" if config.dense.geom_consistency else "photometric", "--output_path", str(dense_fused)]),
    ]
    results = [runner.run(cmd, log_file=config.logs_dir / log) for log, cmd in cmds]
    if not dry_run and any(not r.ok for r in results):
        failed = [r.log_file for r in results if not r.ok][0]
        raise RuntimeError(f"COLMAP dense reconstruction failed. See {failed}")
    visibility_file_generated = False
    if not dry_run:
        if not dense_fused.exists():
            raise RuntimeError(f"COLMAP stereo_fusion did not produce dense point cloud: {dense_fused}")
        copy_file(dense_fused, pointcloud_fused)
        if dense_vis.exists():
            copy_file(dense_vis, pointcloud_vis)
            visibility_file_generated = True
    return {
        "status": "dry-run" if dry_run else "ok",
        "pointcloud": str(pointcloud_fused),
        "dense_pointcloud": str(dense_fused),
        "visibility_file": str(pointcloud_vis),
        "dense_visibility_file": str(dense_vis),
        "visibility_file_generated": visibility_file_generated,
        "commands": [cmd for _, cmd in cmds],
    }


def run_poisson_fallback(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    colmap = _colmap(config) if not dry_run else (resolve_executable(config.tools.colmap, "colmap") or "colmap")
    input_ply = config.paths.outputs_dir / "pointcloud" / "fused.ply"
    output_ply = config.paths.outputs_dir / "mesh" / f"{config.project.scene_name}_poisson.ply"
    ensure_dir(output_ply.parent)
    cmd = [colmap, "poisson_mesher", "--input_path", str(input_ply), "--output_path", str(output_ply)]
    support = check_colmap_poisson_support(config)
    if not support["supported"]:
        return {"status": "skipped", "reason": support["reason"], "command": cmd}
    if not dry_run and not input_ply.exists():
        return {"status": "skipped", "reason": f"Dense point cloud not found: {input_ply}. Run the dense stage first.", "command": cmd}
    result = CommandRunner(dry_run=dry_run).run(cmd, log_file=config.logs_dir / "11_colmap_poisson.log")
    if not dry_run and not result.ok:
        return {"status": "failed", "reason": f"COLMAP poisson_mesher failed. See {result.log_file}"}
    return {
        "status": "dry-run" if dry_run else "ok",
        "mesh": str(output_ply),
        "mesh_method": "colmap_poisson",
        "textured_mesh_generated": False,
        "command": cmd,
    }


def check_colmap_poisson_support(config: AppConfig) -> dict[str, Any]:
    colmap = resolve_executable(config.tools.colmap, "colmap")
    if not colmap:
        return {"supported": False, "reason": "COLMAP executable was not found."}
    cmd = [colmap, "poisson_mesher", "--help"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"supported": False, "reason": f"Could not check COLMAP poisson_mesher support: {exc}", "command": cmd}
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    supported = ("--input_path" in output and "--output_path" in output) or "PoissonMeshing" in output
    reason = "COLMAP poisson_mesher is available." if supported else "COLMAP poisson_mesher help output did not include the expected options."
    return {"supported": supported, "reason": reason, "command": cmd, "returncode": proc.returncode}


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
