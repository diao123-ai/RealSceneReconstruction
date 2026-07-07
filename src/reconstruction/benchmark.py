"""Real-scene sparse reconstruction benchmark helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2

from .global_config import UpgradeConfig, get_nested, save_config_snapshot
from .keyframes import calculate_blur_score, calculate_exposure, list_image_frames, thumbnail_similarity
from .tooling import get_colmap_commands, resolve_tool, run_logged_command
from .utils import ensure_dir, ensure_parent, write_json
from .vggt_pipeline import VGGTReconstructor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
COLMAP_TEXT_FILES = ("cameras.txt", "images.txt", "points3D.txt")
BENCHMARK_PIPELINES = ("legacy", "incremental_4_1", "global_4_1_sift", "global", "vggt")


@dataclass
class SceneInventory:
    scene_name: str
    source_type: str
    video_path: str
    image_directory: str
    keyframe_directory: str
    image_count: int
    video_duration: str
    image_resolution: str
    existing_colmap_model: str
    existing_vggt_output: str
    data_complete: bool
    recommended_scene: bool
    recommendation_reason: str


def inventory_real_scenes(config: UpgradeConfig) -> dict[str, Any]:
    """Find real project scenes and write inventory reports."""

    explicit = _configured_image_directory(config)
    if explicit and bool(get_nested(config.raw, "scene.use_explicit_directory", False) or get_nested(config.raw, "benchmark.disable_auto_scene_selection", False)):
        scene_name = _benchmark_scene_name(config, "explicit_scene")
        images = _natural_image_frames(explicit)
        row = SceneInventory(
            scene_name=scene_name,
            source_type="explicit_image_directory",
            video_path="",
            image_directory=str(explicit),
            keyframe_directory=str(explicit),
            image_count=len(images),
            video_duration="unavailable",
            image_resolution=_image_resolution(images[0]) if images else "unavailable",
            existing_colmap_model="",
            existing_vggt_output=_find_existing_vggt_output(config.root, scene_name),
            data_complete=len(images) >= int(get_nested(config.raw, "scene_discovery.min_images", 20)),
            recommended_scene=True,
            recommendation_reason="Explicit image directory from config; auto scene selection is disabled.",
        )
        reports = _write_inventory_reports(config, [row])
        return {"status": "ok" if row.data_complete else "no_real_scene_found", "benchmark_scene": scene_name, "selected_image_directory": str(explicit), "reports": reports, "scenes": [asdict(row)]}

    roots = [config.root / "data", config.root / "workspace", config.root / "reconstruction"]
    rows: list[SceneInventory] = []
    seen_dirs: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for image_dir in sorted({p.parent for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}):
            resolved = image_dir.resolve()
            if resolved in seen_dirs or _is_excluded_scene_dir(image_dir):
                continue
            seen_dirs.add(resolved)
            images = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
            if not images:
                continue
            scene_name = _scene_name_for_dir(image_dir)
            rows.append(
                SceneInventory(
                    scene_name=scene_name,
                    source_type="image_directory",
                    video_path=_matching_video(config.root / "data", scene_name),
                    image_directory=str(image_dir),
                    keyframe_directory=str(image_dir) if "keyframe" in str(image_dir).lower() or "selected" in image_dir.name.lower() else "",
                    image_count=len(images),
                    video_duration="unavailable",
                    image_resolution=_image_resolution(images[0]),
                    existing_colmap_model=_find_existing_colmap_model(config.root, scene_name),
                    existing_vggt_output=_find_existing_vggt_output(config.root, scene_name),
                    data_complete=len(images) >= int(get_nested(config.raw, "scene_discovery.min_images", 20)),
                    recommended_scene=False,
                    recommendation_reason="",
                )
            )
    selected = _choose_inventory_row(rows)
    for row in rows:
        if selected and row is selected:
            row.recommended_scene = True
            row.recommendation_reason = "Selected complete non-smoke real scene with the strongest available image set."
        elif not row.recommendation_reason:
            row.recommendation_reason = "Not selected for this benchmark run."
    reports = _write_inventory_reports(config, rows)
    return {
        "status": "ok" if selected else "no_real_scene_found",
        "benchmark_scene": selected.scene_name if selected else "",
        "selected_image_directory": selected.image_directory if selected else "",
        "reports": reports,
        "scenes": [asdict(row) for row in rows],
    }


def prepare_benchmark_keyframes(scene: str, config: UpgradeConfig, image_dir: Path | None = None) -> dict[str, Any]:
    source_dir = _resolve_benchmark_image_dir(config, image_dir)
    return build_benchmark_manifests(scene, config, source_dir)


def inspect_benchmark_dataset(scene: str, config: UpgradeConfig, image_dir: Path | None = None) -> dict[str, Any]:
    source_dir = _resolve_benchmark_image_dir(config, image_dir)
    rows: list[dict[str, Any]] = []
    previous_image = None
    for path in sorted(source_dir.iterdir(), key=lambda p: _natural_key(p.name)):
        suffix = path.suffix.lower()
        is_image_ext = suffix in IMAGE_EXTENSIONS
        stat = path.stat()
        row: dict[str, Any] = {
            "filename": path.name,
            "absolute_path": str(path.resolve()),
            "width": 0,
            "height": 0,
            "file_size": stat.st_size,
            "sha256": _sha256(path) if path.is_file() and stat.st_size > 0 else "",
            "blur_score": "unavailable",
            "mean_brightness": "unavailable",
            "dark_ratio": "unavailable",
            "bright_ratio": "unavailable",
            "duplicate_score": "unavailable",
            "exif_orientation": "unavailable",
            "valid": False,
            "reject_reason": "",
        }
        reject: list[str] = []
        if not path.is_file():
            reject.append("not_file")
        if not is_image_ext:
            reject.append("non_image_file")
        if stat.st_size == 0:
            reject.append("empty_file")
        image = cv2.imread(str(path)) if is_image_ext and stat.st_size > 0 else None
        if is_image_ext and image is None:
            reject.append("corrupt_or_unreadable_image")
        if image is not None:
            h, w = image.shape[:2]
            exposure = calculate_exposure(image)
            aspect = w / h if h else 0
            if aspect > 4.0 or aspect < 0.25:
                reject.append("extreme_aspect_ratio")
            row.update(
                {
                    "width": int(w),
                    "height": int(h),
                    "blur_score": round(calculate_blur_score(image), 3),
                    "mean_brightness": round(float(exposure["mean_brightness"]), 3),
                    "dark_ratio": round(float(exposure["dark_ratio"]), 6),
                    "bright_ratio": round(float(exposure["bright_ratio"]), 6),
                    "duplicate_score": round(thumbnail_similarity(image, previous_image), 6) if previous_image is not None else 0.0,
                    "exif_orientation": _exif_orientation(path),
                }
            )
            previous_image = image
        row["valid"] = len(reject) == 0
        row["reject_reason"] = ";".join(reject)
        rows.append(row)
    reports = _write_dataset_inventory_reports(config, scene, rows)
    valid_rows = [row for row in rows if row["valid"]]
    resolutions = sorted({f"{row['width']}x{row['height']}" for row in valid_rows})
    return {
        "scene": scene,
        "image_directory": str(source_dir),
        "total_files": len(rows),
        "valid_image_count": len(valid_rows),
        "invalid_count": len(rows) - len(valid_rows),
        "resolutions": resolutions,
        "reports": reports,
        "rows": rows,
    }


def build_benchmark_manifests(scene: str, config: UpgradeConfig, image_dir: Path | None = None) -> dict[str, Any]:
    source_dir = _resolve_benchmark_image_dir(config, image_dir)
    existing_manifest = get_nested(config.raw, "benchmark.manifest_path")
    if existing_manifest and bool(get_nested(config.raw, "benchmark.reuse_existing_manifest", False)):
        manifest_path = config.path("benchmark.manifest_path")
        if manifest_path.exists():
            expected_sha = str(get_nested(config.raw, "benchmark.manifest_sha256", ""))
            actual_sha = _sha256(manifest_path)
            if expected_sha and actual_sha.lower() != expected_sha.lower():
                raise RuntimeError(f"Configured benchmark manifest SHA256 mismatch: {manifest_path}")
            _verify_manifest_files(manifest_path)
            rows = json.loads(manifest_path.read_text(encoding="utf-8"))
            image_dirs = sorted({str(Path(row["absolute_path"]).parent) for row in rows})
            if len(image_dirs) != 1:
                raise RuntimeError("Configured benchmark manifest must point to one shared image directory.")
            return {
                "scene": scene,
                "run_id": time.strftime("%Y%m%d_%H%M%S"),
                "source_dir": str(source_dir),
                "keyframe_dir": image_dirs[0],
                "full_image_count": len(rows),
                "image_count": len(rows),
                "full_manifest": str(config.reports_dir / f"{scene}_full_manifest.json"),
                "manifest": str(manifest_path),
                "benchmark_manifest": str(manifest_path),
                "benchmark_manifest_csv": str(config.reports_dir / f"{scene}_benchmark_manifest.csv"),
                "manifest_hash": actual_sha,
                "selection_strategy": "reused_existing_manifest",
            }
    inventory = inspect_benchmark_dataset(scene, config, source_dir)
    valid_rows = [row for row in inventory["rows"] if row["valid"]]
    if not valid_rows:
        raise RuntimeError(f"No valid images found for benchmark: {source_dir}")
    use_all_limit = int(get_nested(config.raw, "benchmark.use_all_images_if_count_below", get_nested(config.raw, "benchmark.max_images", 180)))
    subset_size = int(get_nested(config.raw, "benchmark.fallback_subset_size", get_nested(config.raw, "benchmark.max_images", 180)))
    selected_source_indices = set(range(len(valid_rows))) if len(valid_rows) <= use_all_limit else set(_uniform_indices(len(valid_rows), subset_size))
    run_id = time.strftime("%Y%m%d_%H%M%S")
    fixed_input_dir = config.root / "data" / "keyframes" / scene / run_id
    ensure_dir(fixed_input_dir)
    full_manifest: list[dict[str, Any]] = []
    benchmark_manifest: list[dict[str, Any]] = []
    for source_index, row in enumerate(valid_rows):
        selected = source_index in selected_source_indices
        full_manifest.append(
            {
                "index": source_index,
                "filename": row["filename"],
                "absolute_path": row["absolute_path"],
                "relative_path": str(Path(row["absolute_path"]).resolve().relative_to(config.root)) if _is_relative_to(Path(row["absolute_path"]).resolve(), config.root) else row["filename"],
                "width": row["width"],
                "height": row["height"],
                "sha256": row["sha256"],
                "source_index": source_index,
                "selected": selected,
                "selection_reason": "all_valid_images" if len(valid_rows) <= use_all_limit else ("uniform_subset" if selected else "not_selected_for_first_subset"),
            }
        )
        if selected:
            src = Path(row["absolute_path"])
            dst = fixed_input_dir / row["filename"]
            if not dst.exists():
                shutil.copy2(src, dst)
            copied_sha = _sha256(dst)
            if copied_sha != row["sha256"]:
                raise RuntimeError(f"SHA256 mismatch while preparing benchmark input: {src}")
            benchmark_manifest.append(
                {
                    "index": len(benchmark_manifest),
                    "filename": row["filename"],
                    "absolute_path": str(dst.resolve()),
                    "relative_path": str(dst.resolve().relative_to(config.root)) if _is_relative_to(dst.resolve(), config.root) else row["filename"],
                    "width": row["width"],
                    "height": row["height"],
                    "sha256": copied_sha,
                    "source_index": source_index,
                    "selected": True,
                    "selection_reason": "all_valid_images" if len(valid_rows) <= use_all_limit else "uniform_subset",
                }
            )
    paths = _write_manifest_reports(config, scene, full_manifest, benchmark_manifest)
    return {
        "scene": scene,
        "run_id": run_id,
        "source_dir": str(source_dir),
        "keyframe_dir": str(fixed_input_dir),
        "full_image_count": len(full_manifest),
        "image_count": len(benchmark_manifest),
        "full_manifest": paths["full_json"],
        "manifest": paths["benchmark_json"],
        "benchmark_manifest": paths["benchmark_json"],
        "benchmark_manifest_csv": paths["benchmark_csv"],
        "manifest_hash": _sha256(Path(paths["benchmark_json"])),
        "selection_strategy": "all_valid_images" if len(valid_rows) <= use_all_limit else "uniform_subset",
    }


def check_global_backend(config: UpgradeConfig) -> dict[str, Any]:
    colmap = resolve_tool(config, "paths.colmap_path", "COLMAP_PATH", "colmap")
    if not colmap:
        return {"status": "not_configured", "reason": "COLMAP executable not found.", "commands": []}
    commands = sorted(get_colmap_commands(colmap))
    has_global = "global_mapper" in commands
    has_glomap = bool(shutil.which("glomap"))
    return {
        "status": "available" if has_global or has_glomap else "backend_unavailable",
        "colmap_path": colmap,
        "supports_global_mapper": has_global,
        "supports_glomap": has_glomap,
        "commands": commands,
        "reason": "" if has_global or has_glomap else "This COLMAP installation does not expose global_mapper and no glomap executable was found.",
    }


def check_vggt_backend(config: UpgradeConfig, scene: str, image_dir: Path) -> dict[str, Any]:
    env = VGGTReconstructor(config, scene, image_dir).check_environment()
    if env.get("ready"):
        return {"status": "available", **env}
    return {"status": "not_configured", "reason": env.get("message", "VGGT is not configured."), **env}


def run_benchmark_stage(scene: str, stage: str, config: UpgradeConfig, input_path: Path | None = None, requested_mode: str | None = None) -> dict[str, Any]:
    """Run the real-scene benchmark orchestration stages."""

    if stage == "inventory-real-scenes":
        return inventory_real_scenes(config)
    if stage == "sparse":
        pipelines = [requested_mode] if requested_mode in BENCHMARK_PIPELINES else list(BENCHMARK_PIPELINES)
        return run_benchmark_sparse(scene, config, input_path, pipelines=pipelines)
    if stage in {"evaluate", "compare"}:
        return run_benchmark_evaluate(scene, config, input_path)
    if stage == "all":
        sparse = run_benchmark_sparse(scene, config, input_path, pipelines=list(BENCHMARK_PIPELINES))
        evaluated = run_benchmark_evaluate(scene, config, input_path)
        return {"stage": "all", "sparse": sparse, "evaluate": evaluated}
    raise ValueError(f"Unsupported benchmark stage: {stage}")


def run_benchmark_sparse(scene: str, config: UpgradeConfig, input_path: Path | None = None, pipelines: list[str] | None = None) -> dict[str, Any]:
    """Prepare fixed real-scene input and optionally execute configured sparse routes."""

    inventory = inventory_real_scenes(config)
    image_dir = _resolve_benchmark_image_dir(config, input_path or Path(str(inventory.get("selected_image_directory") or "")))
    keyframes = prepare_benchmark_keyframes(scene, config, image_dir)
    fixed_input = Path(str(keyframes["keyframe_dir"]))
    run_id = str(keyframes["run_id"])
    run_root = _benchmark_root(config, scene)
    ensure_dir(run_root)
    save_config_snapshot(config, run_root)
    requested = [p for p in (pipelines or list(BENCHMARK_PIPELINES)) if p in BENCHMARK_PIPELINES]
    backends = {
        "global": check_global_backend(config),
        "vggt": check_vggt_backend(config, scene, fixed_input),
    }
    if not bool(get_nested(config.raw, "benchmark.execute_reconstruction", False)):
        status = {
            "stage": "sparse",
            "scene": scene,
            "run_id": run_id,
            "input_keyframes": keyframes,
            "run_root": str(run_root),
            "route_status": {
                "legacy": {"status": "prepared", "reason": "Set benchmark.execute_reconstruction=true to run COLMAP legacy reconstruction."} if "legacy" in requested else {"status": "not_requested"},
                "global": backends["global"] if "global" in requested else {"status": "not_requested"},
                "vggt": backends["vggt"] if "vggt" in requested else {"status": "not_requested"},
            },
        }
        write_json(config.reports_dir / f"{scene}_benchmark_sparse_status.json", status)
        return status
    return _execute_benchmark_routes(scene, config, fixed_input, run_root, run_id, backends, keyframes, requested)


def run_benchmark_evaluate(scene: str, config: UpgradeConfig, input_path: Path | None = None) -> dict[str, Any]:
    """Evaluate available benchmark outputs and write the A/B/C comparison report."""

    inventory = inventory_real_scenes(config)
    image_dir = _resolve_benchmark_image_dir(config, input_path or Path(str(inventory.get("selected_image_directory") or "")))
    if not image_dir.exists():
        raise RuntimeError("No real-scene image directory is available for benchmark evaluation.")
    eval_root = _benchmark_root(config, scene) / "evaluation"
    ensure_dir(eval_root)
    metrics = {pipeline: _evaluate_available_pipeline(scene, pipeline, config, image_dir, eval_root) for pipeline in BENCHMARK_PIPELINES}
    result = score_pipelines(scene, config, metrics)
    selected = write_selected_model(scene, result, config)
    return {"stage": "evaluate", "scene": scene, "metrics": metrics, "benchmark": result, "selected": selected}


def _execute_benchmark_routes(scene: str, config: UpgradeConfig, fixed_input: Path, run_root: Path, run_id: str, backends: dict[str, Any], keyframes: dict[str, Any], pipelines: list[str]) -> dict[str, Any]:
    from .vggt_pipeline import run_vggt_pipeline

    route_status: dict[str, Any] = {}
    colmap_routes = [
        ("legacy", "legacy", "paths.colmap_path"),
        ("incremental_4_1", "legacy", "paths.colmap_modern_path"),
        ("global_4_1_sift", "global", "paths.colmap_modern_path"),
        ("global", "global", "paths.colmap_path"),
    ]
    for pipeline, mode, colmap_config_key in colmap_routes:
        if pipeline not in pipelines:
            route_status[pipeline] = {"status": "not_requested"}
            continue
        if mode == "global" and pipeline == "global" and backends["global"].get("status") != "available":
            route_status[pipeline] = backends["global"]
            continue
        start = time.perf_counter()
        try:
            status = _run_colmap_benchmark_route(scene, pipeline, mode, fixed_input, run_root / pipeline / run_id, config, Path(str(keyframes["benchmark_manifest"])), colmap_config_key)
            status["benchmark_run_id"] = run_id
            status["total_time"] = round(time.perf_counter() - start, 3)
            route_status[pipeline] = status
        except Exception as exc:  # external tools need a durable status record
            route_status[pipeline] = {"status": "failed", "failure_stage": "reconstruction", "error": str(exc), "total_time": round(time.perf_counter() - start, 3)}
    if "vggt" not in pipelines:
        route_status["vggt"] = {"status": "not_requested"}
    elif backends["vggt"].get("status") == "available":
        start = time.perf_counter()
        try:
            status = run_vggt_pipeline(scene, fixed_input, config)
            status["benchmark_run_id"] = run_id
            status["total_time"] = round(time.perf_counter() - start, 3)
            route_status["vggt"] = status
        except Exception as exc:
            route_status["vggt"] = {"status": "failed", "failure_stage": "vggt_reconstruction", "error": str(exc), "total_time": round(time.perf_counter() - start, 3)}
    else:
        route_status["vggt"] = backends["vggt"]
    status = {"stage": "sparse", "scene": scene, "run_id": run_id, "input_keyframes": keyframes, "run_root": str(run_root), "route_status": route_status}
    write_json(config.reports_dir / f"{scene}_benchmark_sparse_status.json", status)
    return status


def _run_colmap_benchmark_route(scene: str, pipeline: str, mode: str, image_dir: Path, route_dir: Path, config: UpgradeConfig, manifest_path: Path, colmap_config_key: str = "paths.colmap_path") -> dict[str, Any]:
    from .colmap_global import _build_matcher_command, find_best_sparse_model

    colmap = resolve_tool(config, colmap_config_key, "COLMAP_PATH", "colmap")
    if not colmap:
        return {"status": "not_configured", "failure_stage": "tool_resolution", "reason": "COLMAP executable not found."}
    commands = get_colmap_commands(colmap)
    if mode == "global" and "global_mapper" not in commands:
        status = {"status": "backend_unavailable", "failure_stage": "mapper_selection", "reason": "global_mapper is not available; incremental mapper is not used as a Global substitute."}
        write_json(route_dir / "metrics.json", _failed_metrics(scene, pipeline, "global_backend_unavailable"))
        return status
    ensure_dir(route_dir)
    logs_dir = ensure_dir(route_dir / "logs")
    sparse_dir = ensure_dir(route_dir / "sparse")
    commands_dir = ensure_dir(route_dir / "commands")
    shutil.copy2(manifest_path, route_dir / "input_manifest.json")
    _verify_manifest_files(manifest_path)
    db_path = route_dir / "database.db"
    gpu = "1" if bool(get_nested(config.raw, "colmap.use_gpu", False)) else "0"
    camera_model = str(get_nested(config.raw, "colmap.camera_model", "OPENCV"))
    single_camera = "1" if bool(get_nested(config.raw, "colmap.single_camera", True)) else "0"
    feature_cmd = [
        colmap,
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(image_dir),
        "--ImageReader.camera_model",
        camera_model,
        "--ImageReader.single_camera",
        single_camera,
        "--FeatureExtraction.use_gpu",
        gpu,
        "--SiftExtraction.max_num_features",
        str(get_nested(config.raw, "colmap.max_num_features", 8192)),
    ]
    matcher_cmd = _build_matcher_command(colmap, db_path, config, commands, gpu)
    matcher_help = _command_help(colmap, "sequential_matcher")
    if "SIFT_BRUTEFORCE" in matcher_help:
        matcher_cmd = ["SIFT_BRUTEFORCE" if part == "SIFT" else part for part in matcher_cmd]
    calibrator_cmd = [colmap, "view_graph_calibrator", "--database_path", str(db_path)] if mode == "global" and "view_graph_calibrator" in commands and bool(get_nested(config.raw, "global.use_view_graph_calibrator", True)) else None
    mapper_name = "mapper" if mode == "legacy" else "global_mapper"
    mapper_cmd = [colmap, mapper_name, "--database_path", str(db_path), "--image_path", str(image_dir), "--output_path", str(sparse_dir)]
    command_plan = {"feature_extraction": feature_cmd, "matching": matcher_cmd}
    if calibrator_cmd:
        command_plan["view_graph_calibration"] = calibrator_cmd
    command_plan["mapping"] = mapper_cmd
    write_json(commands_dir / "commands.json", command_plan)
    timings: dict[str, float] = {}
    for step, cmd in command_plan.items():
        started = time.perf_counter()
        run_logged_command(cmd, logs_dir / f"{step}.log", check=True)
        timings[f"{step}_time"] = round(time.perf_counter() - started, 3)
    best_model = find_best_sparse_model(sparse_dir)
    if not best_model:
        metrics = _failed_metrics(scene, mode, "model_missing")
        write_json(route_dir / "metrics.json", metrics)
        return {"status": "failed", "failure_stage": "model_missing", "database_path": str(db_path), "sparse_path": str(sparse_dir)}
    model_for_export = best_model
    if "bundle_adjuster" in commands:
        ba_dir = ensure_dir(route_dir / "sparse_ba")
        ba_cmd = [colmap, "bundle_adjuster", "--input_path", str(best_model), "--output_path", str(ba_dir)]
        started = time.perf_counter()
        ba_result = run_logged_command(ba_cmd, logs_dir / "bundle_adjustment.log", check=False)
        timings["bundle_adjustment_time"] = round(time.perf_counter() - started, 3)
        if ba_result.ok:
            model_for_export = ba_dir
    model_txt = ensure_dir(route_dir / "model_txt")
    converter_cmd = [colmap, "model_converter", "--input_path", str(model_for_export), "--output_path", str(model_txt), "--output_type", "TXT"]
    run_logged_command(converter_cmd, logs_dir / "model_converter.log", check=True)
    if "model_analyzer" in commands:
        run_logged_command([colmap, "model_analyzer", "--path", str(model_for_export)], logs_dir / "model_analyzer.log", check=False)
    metrics = evaluate_colmap_text_model(scene, pipeline, model_txt, image_dir, route_dir, timings)
    _verify_manifest_files(manifest_path)
    return {
        "status": "ok",
        "mode": mode,
        "database_path": str(db_path),
        "image_path": str(image_dir),
        "sparse_path": str(sparse_dir),
        "best_model_path": str(best_model),
        "converted_model_path": str(model_txt),
        "metrics_path": str(route_dir / "metrics.json"),
        "input_manifest": str(route_dir / "input_manifest.json"),
        **timings,
        "metrics": metrics,
    }


def evaluate_colmap_text_model(scene: str, pipeline: str, model_dir: Path, image_dir: Path, output_dir: Path, timings: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_dir(output_dir)
    if not all((model_dir / name).exists() for name in COLMAP_TEXT_FILES):
        metrics = _failed_metrics(scene, pipeline, "model_missing")
        write_json(output_dir / "metrics.json", metrics)
        return metrics
    image_names = [p.name for p in list_image_frames(image_dir)] if image_dir.exists() else []
    registered = _registered_image_names(model_dir / "images.txt")
    points = _parse_points3d(model_dir / "points3D.txt")
    camera_centers = _camera_centers(model_dir / "images.txt")
    metrics = {
        "scene": scene,
        "pipeline": pipeline,
        "input_image_count": len(image_names),
        "registered_image_count": len(registered),
        "registration_rate": round(len(registered) / len(image_names), 6) if image_names else "unavailable",
        "unregistered_image_count": max(0, len(set(image_names) - set(registered))),
        "camera_count": _count_rows(model_dir / "cameras.txt"),
        "points3D_count": len(points),
        "observations_count": sum(p["track_length"] for p in points),
        "mean_track_length": round(sum(p["track_length"] for p in points) / len(points), 6) if points else "unavailable",
        "mean_observations_per_image": round(sum(p["track_length"] for p in points) / len(registered), 6) if registered else "unavailable",
        "mean_reprojection_error": _mean([p["error"] for p in points]),
        "median_reprojection_error": _median([p["error"] for p in points]),
        "feature_extraction_time": (timings or {}).get("feature_extraction_time", "unavailable"),
        "matching_time": (timings or {}).get("matching_time", "unavailable"),
        "initialization_time": (timings or {}).get("initialization_time", "unavailable"),
        "mapping_time": (timings or {}).get("mapping_time", "unavailable"),
        "bundle_adjustment_time": (timings or {}).get("bundle_adjustment_time", "unavailable"),
        "total_time": (timings or {}).get("total_time", _sum_timing(timings or {})),
        "peak_memory": "unavailable",
        "peak_gpu_memory": "unavailable",
        "command_success": True,
        "failure_stage": "",
        "trajectory_stability": trajectory_stability(camera_centers),
        "abnormal_camera_count": abnormal_camera_count(camera_centers),
        "model_dir": str(model_dir),
    }
    diagnostics = make_diagnostics(scene, pipeline, model_dir, image_names, registered, points, camera_centers, output_dir)
    metrics["diagnostics"] = diagnostics
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def _evaluate_available_pipeline(scene: str, pipeline: str, config: UpgradeConfig, image_dir: Path, eval_root: Path) -> dict[str, Any]:
    output_dir = eval_root / pipeline
    ensure_dir(output_dir)
    model_dir = _candidate_model_dir(config.root, scene, pipeline)
    if model_dir and (model_dir.parent / "metrics.json").exists():
        metrics = json.loads((model_dir.parent / "metrics.json").read_text(encoding="utf-8"))
        write_json(output_dir / "metrics.json", metrics)
        return metrics
    if model_dir and all((model_dir / name).exists() for name in COLMAP_TEXT_FILES):
        return evaluate_colmap_text_model(scene, pipeline, model_dir, image_dir, output_dir)
    if model_dir and all((model_dir / name).exists() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        converted = output_dir / "model_txt"
        conversion = _convert_colmap_model(config, model_dir, converted)
        if conversion.get("status") == "ok":
            metrics = evaluate_colmap_text_model(scene, pipeline, converted, image_dir, output_dir)
            metrics["conversion"] = conversion
            write_json(output_dir / "metrics.json", metrics)
            return metrics
        metrics = _failed_metrics(scene, pipeline, "model_conversion_failed")
        metrics["conversion"] = conversion
        write_json(output_dir / "metrics.json", metrics)
        return metrics
    metrics = _failed_metrics(scene, pipeline, _missing_pipeline_reason(config, pipeline, image_dir))
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def _candidate_model_dir(root: Path, scene: str, pipeline: str) -> Path | None:
    candidates: list[Path] = []
    if pipeline == "legacy":
        candidates = _benchmark_pipeline_model_candidates(root, scene, "legacy")
    elif pipeline == "global":
        candidates = _benchmark_pipeline_model_candidates(root, scene, "global")
    elif pipeline == "vggt":
        candidates = _benchmark_pipeline_model_candidates(root, scene, "vggt")
    else:
        candidates = _benchmark_pipeline_model_candidates(root, scene, pipeline)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _benchmark_pipeline_model_candidates(root: Path, scene: str, pipeline: str) -> list[Path]:
    pipeline_root = root / "reconstruction" / "benchmark" / scene / pipeline
    if not pipeline_root.exists():
        return []
    candidates: list[Path] = []
    for run in sorted([p for p in pipeline_root.iterdir() if p.is_dir()], key=lambda p: _natural_key(p.name), reverse=True):
        candidates.extend([run / "model_txt", run / "colmap_refined", run / "vggt_initial"])
    return candidates


def _convert_colmap_model(config: UpgradeConfig, input_dir: Path, output_dir: Path) -> dict[str, Any]:
    colmap = resolve_tool(config, "paths.colmap_path", "COLMAP_PATH", "colmap")
    if not colmap:
        return {"status": "failed", "reason": "COLMAP executable not found."}
    ensure_dir(output_dir)
    log_path = config.logs_dir / "benchmark_model_converter.json"
    result = run_logged_command(
        [colmap, "model_converter", "--input_path", str(input_dir), "--output_path", str(output_dir), "--output_type", "TXT"],
        log_path,
    )
    return {"status": "ok" if result.returncode == 0 else "failed", "returncode": result.returncode, "log": str(log_path), "input_dir": str(input_dir), "output_dir": str(output_dir)}


def _missing_pipeline_reason(config: UpgradeConfig, pipeline: str, image_dir: Path) -> str:
    if pipeline == "global":
        backend = check_global_backend(config)
        return "global_backend_unavailable" if backend.get("status") != "available" else "model_missing"
    if pipeline == "vggt":
        backend = check_vggt_backend(config, "benchmark", image_dir)
        return "vggt_not_configured" if backend.get("status") != "available" else "model_missing"
    return "model_missing"


def make_diagnostics(scene: str, pipeline: str, model_dir: Path, image_names: list[str], registered: list[str], points: list[dict[str, Any]], camera_centers: list[list[float]], output_dir: Path) -> dict[str, Any]:
    ensure_dir(output_dir)
    trajectory_json = output_dir / "camera_trajectory.json"
    camera_ply = output_dir / "camera_centers.ply"
    sparse_ply = output_dir / "sparse_points.ply"
    write_json(trajectory_json, [{"index": i, "center": c} for i, c in enumerate(camera_centers)])
    _write_ply(camera_ply, camera_centers)
    _write_ply(sparse_ply, [p["xyz"] for p in points])
    unregistered = sorted(set(image_names) - set(registered))
    high_error = sorted(points, key=lambda p: p["error"], reverse=True)[:20]
    bbox = _bbox([p["xyz"] for p in points])
    result = {
        "trajectory_json": str(trajectory_json),
        "camera_centers_ply": str(camera_ply),
        "sparse_points_ply": str(sparse_ply),
        "unregistered_images": unregistered,
        "high_reprojection_error_points": high_error,
        "trajectory_jump_count": trajectory_jump_count(camera_centers),
        "abnormal_camera_count": abnormal_camera_count(camera_centers),
        "outlier_point_ratio": outlier_point_ratio([p["xyz"] for p in points]),
        "pointcloud_bbox": bbox,
        "connected_components": "unavailable",
        "camera_point_relation": camera_point_relation(camera_centers, bbox),
    }
    md = output_dir / f"{scene}_{pipeline}_diagnostics.md"
    md.write_text(_diagnostics_markdown(scene, pipeline, result), encoding="utf-8")
    return result


def score_pipelines(scene: str, config: UpgradeConfig, metrics_by_pipeline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    weights = get_nested(
        config.raw,
        "benchmark.weights",
        {
            "registration_rate": 0.30,
            "reprojection_error": 0.20,
            "track_length": 0.10,
            "points3D": 0.10,
            "trajectory_stability": 0.10,
            "total_time": 0.20,
        },
    )
    valid = {k: v for k, v in metrics_by_pipeline.items() if v.get("command_success")}
    scores = {}
    legacy = metrics_by_pipeline.get("legacy", {})
    for pipeline, metrics in metrics_by_pipeline.items():
        if pipeline not in valid:
            scores[pipeline] = {"valid": False, "score": 0.0, "confidence": "low", "reason": metrics.get("failure_stage", "command_failed")}
            continue
        eligible, gate_reason = _selection_gate(pipeline, metrics, legacy)
        scores[pipeline] = {
            "valid": True,
            "eligible_for_selection": eligible,
            "score": round(_weighted_score(metrics, valid, weights), 6),
            "confidence": _confidence(metrics),
            "reason": gate_reason,
        }
    eligible = {k: v for k, v in valid.items() if scores[k].get("eligible_for_selection", False)}
    ranking_pool = eligible or valid
    provisional_pipeline = max(ranking_pool, key=lambda k: scores[k]["score"]) if ranking_pool else ""
    selection_status = "final" if len(valid) >= 2 and provisional_pipeline in eligible else "provisional_single_valid_pipeline" if len(valid) == 1 else "no_valid_pipeline"
    selected_pipeline = provisional_pipeline if selection_status == "final" else ""
    selected_metrics = metrics_by_pipeline.get(selected_pipeline or provisional_pipeline, {})
    provisional_model_path = selected_metrics.get("model_dir", "") if provisional_pipeline else ""
    result = {
        "scene": scene,
        "input_directory": str(_configured_image_directory(config) or ""),
        "input_manifest_path": str(config.reports_dir / f"{scene}_benchmark_manifest.json"),
        "input_manifest_hash": _sha256(config.reports_dir / f"{scene}_benchmark_manifest.json") if (config.reports_dir / f"{scene}_benchmark_manifest.json").exists() else "",
        "input_image_count": _manifest_count(config.reports_dir / f"{scene}_benchmark_manifest.json"),
        "pipelines": metrics_by_pipeline,
        "scores": scores,
        "selection_status": selection_status,
        "selected_pipeline": selected_pipeline,
        "provisional_pipeline": provisional_pipeline if selection_status == "provisional_single_valid_pipeline" else "",
        "selected_model_path": selected_metrics.get("model_dir", "") if selection_status == "final" else "",
        "provisional_model_path": provisional_model_path if selection_status == "provisional_single_valid_pipeline" else "",
        "selection_score": scores.get(selected_pipeline, {}).get("score", 0.0),
        "provisional_score": scores.get(provisional_pipeline, {}).get("score", 0.0) if selection_status == "provisional_single_valid_pipeline" else 0.0,
        "selection_reason": _selection_reason(selection_status, selected_pipeline, provisional_pipeline),
        "speed_improvement_vs_legacy": _relative_improvement(legacy.get("total_time"), selected_metrics.get("total_time"), lower_is_better=True),
        "registration_improvement_vs_legacy": _relative_improvement(legacy.get("registration_rate"), selected_metrics.get("registration_rate")),
        "reprojection_error_change_vs_legacy": _relative_improvement(legacy.get("mean_reprojection_error"), selected_metrics.get("mean_reprojection_error"), lower_is_better=True),
        "confidence_level": scores.get(selected_pipeline, {}).get("confidence", "low"),
        "known_limitations": _known_limitations(metrics_by_pipeline),
    }
    _write_benchmark_reports(config, scene, result)
    return result


def _selection_gate(pipeline: str, metrics: dict[str, Any], legacy: dict[str, Any]) -> tuple[bool, str]:
    reasons = []
    registration_rate = metrics.get("registration_rate")
    if isinstance(registration_rate, (int, float)) and registration_rate < 0.98:
        reasons.append("registration_rate_below_0.98")
    abnormal = metrics.get("abnormal_camera_count")
    legacy_abnormal = legacy.get("abnormal_camera_count")
    if pipeline != "legacy" and isinstance(abnormal, (int, float)) and isinstance(legacy_abnormal, (int, float)) and abnormal > legacy_abnormal:
        reasons.append("abnormal_camera_count_increased_vs_legacy")
    reprojection = metrics.get("mean_reprojection_error")
    legacy_reprojection = legacy.get("mean_reprojection_error")
    if pipeline != "legacy" and isinstance(reprojection, (int, float)) and isinstance(legacy_reprojection, (int, float)) and legacy_reprojection > 0:
        if (reprojection - legacy_reprojection) / legacy_reprojection > 0.25:
            reasons.append("reprojection_error_worse_than_legacy_by_more_than_25_percent")
    if reasons:
        return False, "Ineligible for final selection: " + ", ".join(reasons) + "."
    return True, "Eligible and scored from registration, reprojection, track, point, stability, and timing metrics."


def write_selected_model(scene: str, benchmark: dict[str, Any], config: UpgradeConfig) -> dict[str, Any]:
    selected_path = Path(str(benchmark.get("selected_model_path") or benchmark.get("provisional_model_path") or ""))
    out = config.root / "reconstruction" / "selected" / scene
    ensure_dir(out)
    manifest = {
        "scene": scene,
        "selected_pipeline": benchmark.get("selected_pipeline", ""),
        "selection_status": benchmark.get("selection_status", ""),
        "provisional_pipeline": benchmark.get("provisional_pipeline", ""),
        "source_run_id": selected_path.name if selected_path.exists() else "",
        "source_model_path": str(selected_path),
        "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "metrics": (benchmark.get("pipelines", {}) or {}).get(benchmark.get("selected_pipeline", ""), {}),
        "score": benchmark.get("selection_score", 0.0),
        "relative_scale": True,
        "ready_for_dense_reconstruction": bool(selected_path.exists()) and benchmark.get("selection_status") == "final",
        "ready_for_gaussian_training": bool(selected_path.exists()) and benchmark.get("selection_status") == "final",
    }
    if selected_path.exists() and benchmark.get("selection_status") == "final":
        model_txt = out / "selected_model_txt"
        ensure_dir(model_txt)
        for name in COLMAP_TEXT_FILES:
            if (selected_path / name).exists():
                shutil.copy2(selected_path / name, model_txt / name)
        manifest["selected_model"] = str(model_txt)
        ply = selected_path.parent / "sparse_points.ply"
        if ply.exists():
            shutil.copy2(ply, out / "selected_sparse_points.ply")
    write_json(out / "selection_manifest.json", manifest)
    return manifest


def _benchmark_scene_name(config: UpgradeConfig, fallback: str) -> str:
    return str(get_nested(config.raw, "scene.name", get_nested(config.raw, "benchmark.scene_name", fallback)))


def _configured_image_directory(config: UpgradeConfig) -> Path | None:
    value = get_nested(config.raw, "scene.image_directory", get_nested(config.raw, "benchmark.explicit_image_directory"))
    return config.path("scene.image_directory", value) if value else None


def _resolve_benchmark_image_dir(config: UpgradeConfig, image_dir: Path | None = None) -> Path:
    explicit = _configured_image_directory(config)
    chosen = explicit or image_dir
    if chosen is None:
        inventory = inventory_real_scenes(config)
        chosen = Path(str(inventory.get("selected_image_directory") or ""))
    chosen = chosen if chosen.is_absolute() else (config.root / chosen)
    if not chosen.exists():
        raise RuntimeError(f"Benchmark image directory does not exist: {chosen}")
    return chosen.resolve()


def _benchmark_root(config: UpgradeConfig, scene: str) -> Path:
    configured = get_nested(config.raw, "paths.benchmark_dir")
    if configured:
        return config.path("paths.benchmark_dir")
    return config.root / "reconstruction" / "benchmark" / scene


def _natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def _natural_image_frames(path: Path) -> list[Path]:
    return sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), key=lambda p: _natural_key(p.name))


def _uniform_indices(count: int, max_count: int) -> list[int]:
    if count <= max_count:
        return list(range(count))
    return sorted({round(i * (count - 1) / (max_count - 1)) for i in range(max_count)})


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _exif_orientation(path: Path) -> str:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return str((image.getexif() or {}).get(274, "unavailable"))
    except Exception:
        return "unavailable"


def _write_dataset_inventory_reports(config: UpgradeConfig, scene: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    base = config.reports_dir / f"{scene}_dataset_inventory"
    json_path = base.with_suffix(".json")
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    write_json(json_path, rows)
    _write_csv(csv_path, rows)
    valid_count = sum(1 for row in rows if row["valid"])
    lines = [
        f"# {scene} Dataset Inventory",
        "",
        f"- Total files: {len(rows)}",
        f"- Valid images: {valid_count}",
        f"- Invalid files: {len(rows) - valid_count}",
        "",
        "| filename | width | height | valid | reject_reason | blur_score | mean_brightness | duplicate_score |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['filename']} | {row['width']} | {row['height']} | {row['valid']} | {row['reject_reason']} | {row['blur_score']} | {row['mean_brightness']} | {row['duplicate_score']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def _write_manifest_reports(config: UpgradeConfig, scene: str, full_manifest: list[dict[str, Any]], benchmark_manifest: list[dict[str, Any]]) -> dict[str, str]:
    full_json = config.reports_dir / f"{scene}_full_manifest.json"
    benchmark_json = config.reports_dir / f"{scene}_benchmark_manifest.json"
    benchmark_csv = config.reports_dir / f"{scene}_benchmark_manifest.csv"
    write_json(full_json, full_manifest)
    write_json(benchmark_json, benchmark_manifest)
    _write_csv(benchmark_csv, benchmark_manifest)
    return {"full_json": str(full_json), "benchmark_json": str(benchmark_json), "benchmark_csv": str(benchmark_csv)}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    fieldnames = list(rows[0].keys()) if rows else ["index"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _verify_manifest_files(manifest_path: Path) -> None:
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in rows:
        path = Path(row["absolute_path"])
        if not path.exists():
            raise RuntimeError(f"Manifest image is missing: {path}")
        if _sha256(path) != row["sha256"]:
            raise RuntimeError(f"Manifest SHA256 mismatch: {path}")


def _command_help(executable: str, command: str) -> str:
    import subprocess

    try:
        proc = subprocess.run([executable, command, "-h"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "") + "\n" + (proc.stderr or "")


def _write_inventory_reports(config: UpgradeConfig, rows: list[SceneInventory]) -> dict[str, str]:
    json_path = config.reports_dir / "real_scene_inventory.json"
    md_path = config.reports_dir / "real_scene_inventory.md"
    write_json(json_path, [asdict(row) for row in rows])
    lines = ["| scene_name | source_type | image_count | image_directory | recommended | reason |", "| --- | --- | ---: | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row.scene_name} | {row.source_type} | {row.image_count} | {row.image_directory} | {row.recommended_scene} | {row.recommendation_reason} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def _is_excluded_scene_dir(path: Path) -> bool:
    text = str(path).lower()
    if any(token in text for token in ["smoke_global", "smoke_vggt_missing"]):
        return True
    name = path.name.lower()
    return name.startswith("pytest-") or name.startswith("test_")


def _scene_name_for_dir(path: Path) -> str:
    if "ignatius" in [part.lower() for part in path.parts]:
        return "ignatius"
    if path.name in {"selected_frames", "colmap_frames", "frames"}:
        return "real_scene"
    return path.name.replace(" ", "_").lower()


def _matching_video(data_root: Path, scene_name: str) -> str:
    if not data_root.exists():
        return ""
    for video in data_root.rglob("*"):
        if video.suffix.lower() in VIDEO_EXTENSIONS:
            if scene_name in video.stem.lower() or scene_name == "real_scene":
                return str(video)
    return ""


def _find_existing_colmap_model(root: Path, scene_name: str) -> str:
    for model in [root / "workspace" / "colmap" / "sparse" / "2", root / "outputs" / "sparse"]:
        if all((model / f).exists() for f in ("cameras.bin", "images.bin", "points3D.bin")) or all((model / f).exists() for f in COLMAP_TEXT_FILES):
            return str(model)
    return ""


def _find_existing_vggt_output(root: Path, scene_name: str) -> str:
    vggt_root = root / "reconstruction" / "vggt" / scene_name
    return str(vggt_root) if vggt_root.exists() else ""


def _choose_inventory_row(rows: list[SceneInventory]) -> SceneInventory | None:
    complete = [row for row in rows if row.data_complete]
    if not complete:
        return None
    return sorted(complete, key=lambda row: (row.scene_name != "real_scene", -row.image_count))[0]


def _image_resolution(path: Path) -> str:
    image = cv2.imread(str(path))
    if image is None:
        return "unavailable"
    h, w = image.shape[:2]
    return f"{w}x{h}"


def _uniform_subset(items: list[Path], max_count: int) -> list[Path]:
    if len(items) <= max_count:
        return items
    return [items[round(i * (len(items) - 1) / (max_count - 1))] for i in range(max_count)]


def _orb_feature_count(image: Any) -> int:
    if image is None:
        return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return len(cv2.ORB_create(nfeatures=2000).detect(gray, None) or [])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_keyframe_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["index"])
        writer.writeheader()
        writer.writerows(rows)


def _write_keyframe_md(path: Path, rows: list[dict[str, Any]], source_dir: Path, keyframe_dir: Path) -> None:
    lines = ["# Benchmark Keyframe Manifest", "", f"- Source: `{source_dir}`", f"- Fixed input: `{keyframe_dir}`", f"- Selected frames: {len(rows)}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _registered_image_names(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 10 and parts[0].isdigit():
                names.append(parts[9])
    return names


def _parse_points3d(path: Path) -> list[dict[str, Any]]:
    points = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            points.append({"xyz": [float(parts[1]), float(parts[2]), float(parts[3])], "error": float(parts[7]), "track_length": max(0, (len(parts) - 8) // 2)})
        except ValueError:
            continue
    return points


def _camera_centers(path: Path) -> list[list[float]]:
    centers = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 9 and parts[0].isdigit():
                try:
                    centers.append([-float(parts[5]), -float(parts[6]), -float(parts[7])])
                except ValueError:
                    pass
    return centers


def _count_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#"))


def _mean(values: list[float]) -> float | str:
    return round(sum(values) / len(values), 6) if values else "unavailable"


def _median(values: list[float]) -> float | str:
    if not values:
        return "unavailable"
    values = sorted(values)
    mid = len(values) // 2
    return round(values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2, 6)


def _sum_timing(timings: dict[str, Any]) -> float | str:
    values = [v for v in timings.values() if isinstance(v, (int, float))]
    return round(sum(values), 3) if values else "unavailable"


def _write_ply(path: Path, points: list[list[float]]) -> None:
    ensure_parent(path)
    lines = ["ply", "format ascii 1.0", f"element vertex {len(points)}", "property float x", "property float y", "property float z", "end_header"]
    lines += [f"{p[0]} {p[1]} {p[2]}" for p in points]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bbox(points: list[list[float]]) -> dict[str, Any]:
    if not points:
        return {"min": [], "max": []}
    return {"min": [min(p[i] for p in points) for i in range(3)], "max": [max(p[i] for p in points) for i in range(3)]}


def trajectory_jump_count(centers: list[list[float]]) -> int:
    if len(centers) < 3:
        return 0
    dists = [math.dist(centers[i], centers[i - 1]) for i in range(1, len(centers))]
    med = sorted(dists)[len(dists) // 2] if dists else 0.0
    return sum(1 for d in dists if med > 0 and d > 4 * med)


def trajectory_stability(centers: list[list[float]]) -> float | str:
    if len(centers) < 3:
        return "unavailable"
    jumps = trajectory_jump_count(centers)
    return round(max(0.0, 1.0 - jumps / max(1, len(centers) - 1)), 6)


def abnormal_camera_count(centers: list[list[float]]) -> int:
    if len(centers) < 3:
        return 0
    bbox = _bbox(centers)
    diag = math.dist(bbox["min"], bbox["max"])
    if diag <= 0:
        return 0
    mean = [sum(c[i] for c in centers) / len(centers) for i in range(3)]
    return sum(1 for c in centers if math.dist(c, mean) > 2.5 * diag)


def outlier_point_ratio(points: list[list[float]]) -> float | str:
    if len(points) < 10:
        return "unavailable"
    bbox = _bbox(points)
    diag = math.dist(bbox["min"], bbox["max"])
    if diag <= 0:
        return "unavailable"
    center = [(bbox["min"][i] + bbox["max"][i]) / 2 for i in range(3)]
    outliers = sum(1 for p in points if math.dist(p, center) > diag)
    return round(outliers / len(points), 6)


def camera_point_relation(centers: list[list[float]], bbox: dict[str, Any]) -> str:
    if not centers or not bbox.get("min"):
        return "unavailable"
    return "available"


def _diagnostics_markdown(scene: str, pipeline: str, result: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {scene} {pipeline} Diagnostics",
            "",
            f"- Trajectory jumps: {result['trajectory_jump_count']}",
            f"- Abnormal cameras: {result['abnormal_camera_count']}",
            f"- Outlier point ratio: {result['outlier_point_ratio']}",
            f"- Unregistered images: {len(result['unregistered_images'])}",
            f"- Camera trajectory: `{result['trajectory_json']}`",
            f"- Sparse points PLY: `{result['sparse_points_ply']}`",
        ]
    ) + "\n"


def _failed_metrics(scene: str, pipeline: str, stage: str) -> dict[str, Any]:
    return {"scene": scene, "pipeline": pipeline, "command_success": False, "failure_stage": stage}


def _weighted_score(metrics: dict[str, Any], all_metrics: dict[str, dict[str, Any]], weights: dict[str, float]) -> float:
    score = 0.0
    score += float(weights.get("registration_rate", 0.0)) * _as_unit(metrics.get("registration_rate"))
    score += float(weights.get("reprojection_error", 0.0)) * _inverse_norm(metrics.get("mean_reprojection_error"), [m.get("mean_reprojection_error") for m in all_metrics.values()])
    score += float(weights.get("track_length", 0.0)) * _norm(metrics.get("mean_track_length"), [m.get("mean_track_length") for m in all_metrics.values()])
    score += float(weights.get("points3D", 0.0)) * _norm(metrics.get("points3D_count"), [m.get("points3D_count") for m in all_metrics.values()])
    score += float(weights.get("trajectory_stability", 0.0)) * _as_unit(metrics.get("trajectory_stability"))
    score += float(weights.get("total_time", 0.0)) * _inverse_norm(metrics.get("total_time"), [m.get("total_time") for m in all_metrics.values()])
    return score


def _as_unit(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def _norm(value: Any, values: list[Any]) -> float:
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    if not isinstance(value, (int, float)) or not nums:
        return 0.0
    hi = max(nums)
    return float(value) / hi if hi else 0.0


def _inverse_norm(value: Any, values: list[Any]) -> float:
    nums = [float(v) for v in values if isinstance(v, (int, float)) and float(v) >= 0]
    if not isinstance(value, (int, float)) or not nums:
        return 0.0
    lo, hi = min(nums), max(nums)
    if hi == lo:
        return 1.0
    return 1.0 - ((float(value) - lo) / (hi - lo))


def _confidence(metrics: dict[str, Any]) -> str:
    required = ["registration_rate", "mean_reprojection_error", "mean_track_length", "total_time"]
    available = sum(1 for key in required if isinstance(metrics.get(key), (int, float)))
    return "high" if available == len(required) else "medium" if available >= 2 else "low"


def _relative_improvement(base: Any, new: Any, lower_is_better: bool = False) -> Any:
    if not isinstance(base, (int, float)) or not isinstance(new, (int, float)) or base == 0:
        return "unavailable"
    return round((base - new) / base, 6) if lower_is_better else round((new - base) / base, 6)


def _known_limitations(metrics_by_pipeline: dict[str, dict[str, Any]]) -> list[str]:
    out = []
    for name, metrics in metrics_by_pipeline.items():
        if not metrics.get("command_success"):
            out.append(f"{name}: {metrics.get('failure_stage', 'failed')}")
    return out


def _selection_reason(selection_status: str, selected_pipeline: str, provisional_pipeline: str) -> str:
    if selection_status == "final":
        return f"Selected {selected_pipeline} after at least two benchmark pipelines completed on the shared manifest."
    if selection_status == "provisional_single_valid_pipeline":
        return f"Only {provisional_pipeline} completed on the shared manifest; result is provisional and not a formal winner."
    return "No benchmark pipeline completed successfully on the shared manifest."


def _write_benchmark_reports(config: UpgradeConfig, scene: str, result: dict[str, Any]) -> None:
    json_path = config.reports_dir / f"{scene}_benchmark.json"
    csv_path = config.reports_dir / f"{scene}_benchmark.csv"
    md_path = config.reports_dir / f"{scene}_benchmark.md"
    write_json(json_path, result)
    fields = [
        ("Input images", "input_image_count"),
        ("Registered images", "registered_image_count"),
        ("Registration rate", "registration_rate"),
        ("3D points", "points3D_count"),
        ("Mean track length", "mean_track_length"),
        ("Mean reprojection error", "mean_reprojection_error"),
        ("Feature extraction time", "feature_extraction_time"),
        ("Matching time", "matching_time"),
        ("Mapping time", "mapping_time"),
        ("VGGT inference time", "vggt_inference_time"),
        ("BA time", "bundle_adjustment_time"),
        ("Total time", "total_time"),
    ]
    names = list(result["pipelines"].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Metric"] + names)
        for label, key in fields:
            writer.writerow([label] + [result["pipelines"].get(name, {}).get(key, "unavailable") for name in names])
        writer.writerow(["Score"] + [result["scores"].get(name, {}).get("score", "unavailable") for name in names])
    lines = ["| 指标 | Legacy | Global | VGGT Refined |", "| --- | --- | --- | --- |"]
    for label, key in fields:
        lines.append("| " + " | ".join([label] + [str(result["pipelines"].get(name, {}).get(key, "unavailable")) for name in names]) + " |")
    lines.append("| 综合评分 | " + " | ".join(str(result["scores"].get(name, {}).get("score", "unavailable")) for name in names) + " |")
    lines += ["", f"selected_pipeline: {result['selected_pipeline']}", f"selected_model_path: {result['selected_model_path']}", f"confidence_level: {result['confidence_level']}"]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _manifest_count(path: Path) -> int | str:
    if not path.exists():
        return "unavailable"
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        return "unavailable"


def _nested_metric(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return "unavailable"
        cur = cur[part]
    return cur


def _write_benchmark_reports(config: UpgradeConfig, scene: str, result: dict[str, Any]) -> None:
    json_path = config.reports_dir / f"{scene}_benchmark.json"
    csv_path = config.reports_dir / f"{scene}_benchmark.csv"
    md_path = config.reports_dir / f"{scene}_benchmark.md"
    write_json(json_path, result)
    fields = [
        ("Input images", "input_image_count"),
        ("Registered images", "registered_image_count"),
        ("Registration rate", "registration_rate"),
        ("3D points", "points3D_count"),
        ("Mean track length", "mean_track_length"),
        ("Mean reprojection error", "mean_reprojection_error"),
        ("Feature extraction time", "feature_extraction_time"),
        ("Matching time", "matching_time"),
        ("Mapping time", "mapping_time"),
        ("BA time", "bundle_adjustment_time"),
        ("VGGT inference time", "vggt_inference_time"),
        ("Total time", "total_time"),
        ("Outlier point ratio", "diagnostics.outlier_point_ratio"),
        ("Abnormal cameras", "abnormal_camera_count"),
    ]
    names = list(result["pipelines"].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Metric"] + names)
        for label, key in fields:
            writer.writerow([label] + [_nested_metric(result["pipelines"].get(name, {}), key) for name in names])
        writer.writerow(["Score"] + [result["scores"].get(name, {}).get("score", "unavailable") for name in names])
    lines = ["| Metric | " + " | ".join(names) + " |", "| --- | " + " | ".join(["---"] * len(names)) + " |"]
    for label, key in fields:
        lines.append("| " + " | ".join([label] + [str(_nested_metric(result["pipelines"].get(name, {}), key)) for name in names]) + " |")
    lines.append("| Overall score | " + " | ".join(str(result["scores"].get(name, {}).get("score", "unavailable")) for name in names) + " |")
    lines += [
        "",
        f"input_directory: {result.get('input_directory', '')}",
        f"input_manifest_path: {result.get('input_manifest_path', '')}",
        f"input_manifest_hash: {result.get('input_manifest_hash', '')}",
        f"input_image_count: {result.get('input_image_count', '')}",
        f"selection_status: {result['selection_status']}",
        f"selected_pipeline: {result['selected_pipeline']}",
        f"provisional_pipeline: {result.get('provisional_pipeline', '')}",
        f"selected_model_path: {result['selected_model_path']}",
        f"provisional_model_path: {result.get('provisional_model_path', '')}",
        f"confidence_level: {result['confidence_level']}",
        f"known_limitations: {result['known_limitations']}",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
