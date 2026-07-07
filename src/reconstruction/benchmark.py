"""Real-scene sparse reconstruction benchmark helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
    inventory = inventory_real_scenes(config)
    source_dir = image_dir or Path(inventory.get("selected_image_directory") or "")
    if not source_dir.exists():
        raise RuntimeError("No complete real-scene image directory is available for benchmark keyframes.")
    images = list_image_frames(source_dir)
    max_images = int(get_nested(config.raw, "benchmark.max_images", 180))
    selected = _uniform_subset(images, max_images)
    manifest = []
    previous = None
    run_id = time.strftime("%Y%m%d_%H%M%S")
    keyframe_dir = config.root / "data" / "keyframes" / scene / run_id
    ensure_dir(keyframe_dir)
    for idx, src in enumerate(selected):
        dst = keyframe_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        image = cv2.imread(str(src))
        exposure = calculate_exposure(image) if image is not None else {"mean_brightness": 0.0, "dark_ratio": 0.0, "bright_ratio": 0.0}
        manifest.append(
            {
                "index": idx,
                "filename": dst.name,
                "source_path": str(src),
                "source_timestamp": src.stat().st_mtime,
                "width": int(image.shape[1]) if image is not None else 0,
                "height": int(image.shape[0]) if image is not None else 0,
                "blur_score": round(calculate_blur_score(image), 3) if image is not None else 0.0,
                "brightness": round(float(exposure["mean_brightness"]), 3),
                "duplicate_score": round(thumbnail_similarity(image, previous), 6) if image is not None else 0.0,
                "feature_count": _orb_feature_count(image),
                "selected": True,
                "reject_reason": "",
                "sha256": _sha256(src),
            }
        )
        previous = image
    report_base = config.reports_dir / f"{scene}_keyframe_manifest"
    write_json(report_base.with_suffix(".json"), manifest)
    _write_keyframe_csv(config.reports_dir / f"{scene}_keyframe_metrics.csv", manifest)
    _write_keyframe_md(config.reports_dir / f"{scene}_keyframe_metrics.md", manifest, source_dir, keyframe_dir)
    return {"scene": scene, "run_id": run_id, "keyframe_dir": str(keyframe_dir), "image_count": len(manifest), "manifest": str(report_base.with_suffix(".json"))}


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


def run_benchmark_stage(scene: str, stage: str, config: UpgradeConfig, input_path: Path | None = None) -> dict[str, Any]:
    """Run the real-scene benchmark orchestration stages."""

    if stage == "inventory-real-scenes":
        return inventory_real_scenes(config)
    if stage == "sparse":
        return run_benchmark_sparse(scene, config, input_path)
    if stage in {"evaluate", "compare"}:
        return run_benchmark_evaluate(scene, config, input_path)
    if stage == "all":
        sparse = run_benchmark_sparse(scene, config, input_path)
        evaluated = run_benchmark_evaluate(scene, config, input_path)
        return {"stage": "all", "sparse": sparse, "evaluate": evaluated}
    raise ValueError(f"Unsupported benchmark stage: {stage}")


def run_benchmark_sparse(scene: str, config: UpgradeConfig, input_path: Path | None = None) -> dict[str, Any]:
    """Prepare fixed real-scene input and optionally execute configured sparse routes."""

    inventory = inventory_real_scenes(config)
    image_dir = input_path or Path(str(inventory.get("selected_image_directory") or ""))
    keyframes = prepare_benchmark_keyframes(scene, config, image_dir)
    fixed_input = Path(str(keyframes["keyframe_dir"]))
    run_id = str(keyframes["run_id"])
    run_root = config.root / "reconstruction" / "benchmark" / scene / run_id
    ensure_dir(run_root)
    save_config_snapshot(config, run_root)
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
                "legacy": {"status": "prepared", "reason": "Set benchmark.execute_reconstruction=true to run COLMAP legacy reconstruction."},
                "global": backends["global"],
                "vggt": backends["vggt"],
            },
        }
        write_json(config.reports_dir / f"{scene}_benchmark_sparse_status.json", status)
        return status
    return _execute_benchmark_routes(scene, config, fixed_input, run_root, run_id, backends)


def run_benchmark_evaluate(scene: str, config: UpgradeConfig, input_path: Path | None = None) -> dict[str, Any]:
    """Evaluate available benchmark outputs and write the A/B/C comparison report."""

    inventory = inventory_real_scenes(config)
    image_dir = input_path or Path(str(inventory.get("selected_image_directory") or ""))
    if not image_dir.exists():
        raise RuntimeError("No real-scene image directory is available for benchmark evaluation.")
    eval_root = config.root / "reconstruction" / "benchmark" / scene / "evaluation"
    ensure_dir(eval_root)
    metrics = {
        "legacy": _evaluate_available_pipeline(scene, "legacy", config, image_dir, eval_root),
        "global": _evaluate_available_pipeline(scene, "global", config, image_dir, eval_root),
        "vggt": _evaluate_available_pipeline(scene, "vggt", config, image_dir, eval_root),
    }
    result = score_pipelines(scene, config, metrics)
    selected = write_selected_model(scene, result, config)
    return {"stage": "evaluate", "scene": scene, "metrics": metrics, "benchmark": result, "selected": selected}


def _execute_benchmark_routes(scene: str, config: UpgradeConfig, fixed_input: Path, run_root: Path, run_id: str, backends: dict[str, Any]) -> dict[str, Any]:
    from .colmap_global import run_colmap_mode
    from .vggt_pipeline import run_vggt_pipeline

    route_status: dict[str, Any] = {}
    for pipeline, mode in [("legacy", "legacy"), ("global", "global")]:
        start = time.perf_counter()
        try:
            status = run_colmap_mode(mode, fixed_input, scene, config)
            status["benchmark_run_id"] = run_id
            status["total_time"] = round(time.perf_counter() - start, 3)
            route_status[pipeline] = status
        except Exception as exc:  # external tools need a durable status record
            route_status[pipeline] = {"status": "failed", "failure_stage": "reconstruction", "error": str(exc), "total_time": round(time.perf_counter() - start, 3)}
    if backends["vggt"].get("status") == "available":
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
    status = {"stage": "sparse", "scene": scene, "run_id": run_id, "input_keyframes": str(fixed_input), "run_root": str(run_root), "route_status": route_status}
    write_json(config.reports_dir / f"{scene}_benchmark_sparse_status.json", status)
    return status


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
        candidates = [
            root / "reconstruction" / "legacy" / scene / "model_txt",
            root / "outputs" / "sparse",
            root / "workspace" / "colmap" / "sparse" / "2",
            root / "workspace" / "colmap" / "sparse" / "1",
            root / "workspace" / "colmap" / "sparse" / "0",
        ]
    elif pipeline == "global":
        candidates = [root / "reconstruction" / "colmap_global" / scene / "model_txt"]
    elif pipeline == "vggt":
        vggt_scene = root / "reconstruction" / "vggt" / scene
        if vggt_scene.exists():
            for run in sorted(vggt_scene.iterdir(), reverse=True):
                candidates.extend([run / "colmap" / "refined", run / "colmap" / "initial"])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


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
    for pipeline, metrics in metrics_by_pipeline.items():
        if pipeline not in valid:
            scores[pipeline] = {"valid": False, "score": 0.0, "confidence": "low", "reason": metrics.get("failure_stage", "command_failed")}
            continue
        scores[pipeline] = {
            "valid": True,
            "score": round(_weighted_score(metrics, valid, weights), 6),
            "confidence": _confidence(metrics),
            "reason": "Scored from available registration, reprojection, track, point, stability, and timing metrics.",
        }
    selected_pipeline = max(valid, key=lambda k: scores[k]["score"]) if valid else ""
    legacy = metrics_by_pipeline.get("legacy", {})
    selected_metrics = metrics_by_pipeline.get(selected_pipeline, {})
    result = {
        "scene": scene,
        "pipelines": metrics_by_pipeline,
        "scores": scores,
        "selected_pipeline": selected_pipeline,
        "selected_model_path": selected_metrics.get("model_dir", ""),
        "selection_score": scores.get(selected_pipeline, {}).get("score", 0.0),
        "selection_reason": scores.get(selected_pipeline, {}).get("reason", ""),
        "speed_improvement_vs_legacy": _relative_improvement(legacy.get("total_time"), selected_metrics.get("total_time"), lower_is_better=True),
        "registration_improvement_vs_legacy": _relative_improvement(legacy.get("registration_rate"), selected_metrics.get("registration_rate")),
        "reprojection_error_change_vs_legacy": _relative_improvement(legacy.get("mean_reprojection_error"), selected_metrics.get("mean_reprojection_error"), lower_is_better=True),
        "confidence_level": scores.get(selected_pipeline, {}).get("confidence", "low"),
        "known_limitations": _known_limitations(metrics_by_pipeline),
    }
    _write_benchmark_reports(config, scene, result)
    return result


def write_selected_model(scene: str, benchmark: dict[str, Any], config: UpgradeConfig) -> dict[str, Any]:
    selected_path = Path(str(benchmark.get("selected_model_path") or ""))
    out = config.root / "reconstruction" / "selected" / scene
    ensure_dir(out)
    manifest = {
        "scene": scene,
        "selected_pipeline": benchmark.get("selected_pipeline", ""),
        "source_run_id": selected_path.name if selected_path.exists() else "",
        "source_model_path": str(selected_path),
        "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "metrics": (benchmark.get("pipelines", {}) or {}).get(benchmark.get("selected_pipeline", ""), {}),
        "score": benchmark.get("selection_score", 0.0),
        "relative_scale": True,
        "ready_for_dense_reconstruction": bool(selected_path.exists()),
        "ready_for_gaussian_training": bool(selected_path.exists()),
    }
    if selected_path.exists():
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
    if any(token in text for token in ["smoke_global", "smoke_vggt_missing", "ignatius"]):
        return True
    name = path.name.lower()
    return name.startswith("pytest-") or name.startswith("test_")


def _scene_name_for_dir(path: Path) -> str:
    if path.name in {"selected_frames", "colmap_frames", "frames"}:
        return "real_scene"
    return path.name.replace(" ", "_").lower()


def _matching_video(data_root: Path, scene_name: str) -> str:
    if not data_root.exists():
        return ""
    for video in data_root.rglob("*"):
        if video.suffix.lower() in VIDEO_EXTENSIONS and "ignatius" not in video.name.lower():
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
    names = ["legacy", "global", "vggt"]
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
