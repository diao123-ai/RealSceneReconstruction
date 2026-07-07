"""VGGT bootstrap pipeline with isolated subprocess execution."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .evaluate_model import evaluate_sparse_model
from .geometry import camera_to_world_to_colmap, rotation_matrix_to_quaternion_wxyz
from .geometry import known_distance_scale
from .global_config import UpgradeConfig, get_nested, save_config_snapshot
from .tooling import command_version, get_colmap_commands, resolve_tool, run_logged_command
from .utils import ensure_dir, ensure_parent, write_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class VGGTPaths:
    run_dir: Path
    colmap_initial: Path
    colmap_refined: Path
    logs_dir: Path


def natural_sort_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def vggt_run_dir(config: UpgradeConfig, scene: str) -> Path:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    return config.path("paths.reconstruction_dir") / "vggt" / scene / run_id


def resolve_vggt_python(config: UpgradeConfig) -> str:
    configured = get_nested(config.raw, "vggt.python_path", "")
    if configured:
        return str(configured)
    return os.environ.get("VGGT_PYTHON") or sys.executable


def resolve_vggt_repo(config: UpgradeConfig) -> str:
    return str(get_nested(config.raw, "vggt.repo_path", "") or os.environ.get("VGGT_REPO") or "third_party/vggt")


def resolve_vggt_checkpoint(config: UpgradeConfig) -> str:
    return str(get_nested(config.raw, "vggt.checkpoint_path", "") or os.environ.get("VGGT_CHECKPOINT") or "")


class VGGTReconstructor:
    """Adapter that keeps VGGT-specific execution outside the main process."""

    def __init__(self, config: UpgradeConfig, scene: str, image_dir: Path, run_dir: Path | None = None) -> None:
        self.config = config
        self.scene = scene
        self.image_dir = image_dir
        base = run_dir or vggt_run_dir(config, scene)
        self.paths = VGGTPaths(base, base / "colmap" / "initial", base / "colmap" / "refined", base / "logs")

    def check_environment(self) -> dict[str, Any]:
        python_path = resolve_vggt_python(self.config)
        repo_path = resolve_vggt_repo(self.config)
        checkpoint_path = resolve_vggt_checkpoint(self.config)
        backend = get_nested(self.config.raw, "vggt.backend", "real")
        status = {
            "enabled": bool(get_nested(self.config.raw, "vggt.enabled", True)),
            "backend": backend,
            "execution_mode": get_nested(self.config.raw, "vggt.execution_mode", "subprocess"),
            "python_path": python_path,
            "python_exists": Path(python_path).exists() if "\\" in python_path or "/" in python_path else shutil.which(python_path) is not None,
            "repo_path": repo_path,
            "repo_exists": Path(repo_path).exists(),
            "checkpoint_path": checkpoint_path,
            "checkpoint_exists": bool(checkpoint_path and Path(checkpoint_path).exists()),
            "allow_model_download": bool(get_nested(self.config.raw, "vggt.allow_model_download", False)),
            "device": get_nested(self.config.raw, "vggt.device", "cuda"),
            "torch": command_version([python_path, "-c", "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"]),
        }
        if backend != "fake" and not status["checkpoint_exists"] and not status["allow_model_download"]:
            status["ready"] = False
            status["message"] = "VGGT checkpoint is missing. Set vggt.checkpoint_path or VGGT_CHECKPOINT, or explicitly set allow_model_download: true."
        else:
            status["ready"] = bool(status["python_exists"])
            status["message"] = "VGGT environment is ready." if status["ready"] else "VGGT Python interpreter was not found."
        write_json(self.config.reports_dir / f"{self.scene}_vggt_environment.json", status)
        return status

    def prepare_images(self) -> list[dict[str, Any]]:
        ensure_dir(self.paths.run_dir)
        images = sorted((p for p in self.image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS), key=natural_sort_key)
        manifest: list[dict[str, Any]] = []
        seen_sizes: set[tuple[int, int]] = set()
        for index, image_path in enumerate(images):
            row: dict[str, Any] = {
                "index": index,
                "image_name": image_path.name,
                "source_path": str(image_path),
                "width": 0,
                "height": 0,
                "timestamp": image_path.stat().st_mtime,
                "used": False,
                "reject_reason": "",
            }
            image = cv2.imread(str(image_path))
            if image is None:
                row["reject_reason"] = "invalid_image"
            else:
                h, w = image.shape[:2]
                row["width"] = w
                row["height"] = h
                seen_sizes.add((w, h))
                ratio = max(w / max(1, h), h / max(1, w))
                if ratio > float(get_nested(self.config.raw, "vggt.max_aspect_ratio", 4.0)):
                    row["reject_reason"] = "extreme_aspect_ratio"
                else:
                    row["used"] = True
            manifest.append(row)
        if len(seen_sizes) > 1:
            widths = [w for w, _ in seen_sizes]
            heights = [h for _, h in seen_sizes]
            if max(widths) / max(1, min(widths)) > 2 or max(heights) / max(1, min(heights)) > 2:
                for row in manifest:
                    if row["used"]:
                        row["used"] = False
                        row["reject_reason"] = "resolution_mismatch"
        write_json(self.paths.run_dir / "images_manifest.json", manifest)
        write_json(self.config.reports_dir / f"{self.scene}_vggt_image_manifest.json", manifest)
        return manifest

    def run_inference(self, manifest: list[dict[str, Any]]) -> dict[str, Any]:
        env = self.check_environment()
        if not env.get("ready"):
            raise RuntimeError(f"{env.get('message')} Report: {self.config.reports_dir / f'{self.scene}_vggt_environment.json'}")
        ensure_dir(self.paths.run_dir)
        save_config_snapshot(self.config, self.paths.run_dir)
        (self.paths.run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(self.config.raw, sort_keys=False), encoding="utf-8")
        worker = Path(__file__).resolve().parents[2] / "scripts" / "vggt_adapter.py"
        request = {
            "backend": get_nested(self.config.raw, "vggt.backend", "real"),
            "image_dir": str(self.image_dir),
            "run_dir": str(self.paths.run_dir),
            "manifest_path": str(self.paths.run_dir / "images_manifest.json"),
            "checkpoint_path": resolve_vggt_checkpoint(self.config),
            "repo_path": resolve_vggt_repo(self.config),
            "device": get_nested(self.config.raw, "vggt.device", "cuda"),
            "max_images_per_batch": get_nested(self.config.raw, "vggt.max_images_per_batch", 32),
            "allow_model_download": get_nested(self.config.raw, "vggt.allow_model_download", False),
        }
        request_path = self.paths.run_dir / "vggt_request.json"
        write_json(request_path, request)
        python_path = resolve_vggt_python(self.config)
        started = time.perf_counter()
        run_logged_command([python_path, str(worker), "--request", str(request_path)], self.paths.logs_dir / "vggt_inference.log", check=True)
        result_path = self.paths.run_dir / "predictions.json"
        if not result_path.exists():
            raise RuntimeError(f"VGGT worker finished without predictions: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["vggt_inference_time"] = round(time.perf_counter() - started, 3)
        write_json(self.paths.run_dir / "predictions.json", result)
        return result

    def export_colmap_model(self, predictions: dict[str, Any], manifest: list[dict[str, Any]]) -> Path:
        ensure_dir(self.paths.colmap_initial)
        cameras = predictions.get("cameras", [])
        points = predictions.get("points3D", [])
        camera_lines = ["# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
        image_lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "# POINTS2D[] as X Y POINT3D_ID"]
        for idx, camera in enumerate(cameras, start=1):
            manifest_row = manifest[idx - 1]
            width = int(manifest_row["width"])
            height = int(manifest_row["height"])
            intrinsics = np.asarray(camera["intrinsics"], dtype=float)
            fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
            camera_lines.append(f"{idx} PINHOLE {width} {height} {fx:.9f} {fy:.9f} {cx:.9f} {cy:.9f}")
            rotation, translation = camera_to_world_to_colmap(np.asarray(camera["camera_to_world"], dtype=float))
            qw, qx, qy, qz = rotation_matrix_to_quaternion_wxyz(rotation)
            image_lines.append(
                f"{idx} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} {translation[0]:.12f} {translation[1]:.12f} {translation[2]:.12f} {idx} {manifest_row['image_name']}"
            )
            image_lines.append("")
        point_lines = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
        for idx, point in enumerate(points, start=1):
            xyz = point.get("xyz", [0, 0, 0])
            rgb = point.get("rgb", [255, 255, 255])
            point_lines.append(f"{idx} {xyz[0]:.9f} {xyz[1]:.9f} {xyz[2]:.9f} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} 0.0")
        (self.paths.colmap_initial / "cameras.txt").write_text("\n".join(camera_lines) + "\n", encoding="utf-8")
        (self.paths.colmap_initial / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
        (self.paths.colmap_initial / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="utf-8")
        write_ply(self.paths.run_dir / "pointcloud" / f"{self.scene}_vggt_initial.ply", [p.get("xyz", [0, 0, 0]) for p in points])
        return self.paths.colmap_initial

    def refine_with_colmap(self) -> dict[str, Any]:
        if not bool(get_nested(self.config.raw, "colmap_refinement.enabled", True)):
            return {"status": "skipped", "reason": "colmap_refinement.enabled is false"}
        colmap = resolve_tool(self.config, "paths.colmap_path", "COLMAP_PATH", "colmap")
        if not colmap:
            return {"status": "failed", "reason": "COLMAP was not found."}
        commands = get_colmap_commands(colmap)
        if "bundle_adjuster" not in commands:
            return {"status": "failed", "reason": "COLMAP bundle_adjuster is not available."}
        ensure_dir(self.paths.colmap_refined)
        shutil.copy2(self.paths.colmap_initial / "cameras.txt", self.paths.colmap_refined / "cameras.txt")
        shutil.copy2(self.paths.colmap_initial / "images.txt", self.paths.colmap_refined / "images.txt")
        shutil.copy2(self.paths.colmap_initial / "points3D.txt", self.paths.colmap_refined / "points3D.txt")
        cmd = [
            colmap,
            "bundle_adjuster",
            "--input_path",
            str(self.paths.colmap_refined),
            "--output_path",
            str(self.paths.colmap_refined),
            "--BundleAdjustment.refine_focal_length",
            "1" if bool(get_nested(self.config.raw, "colmap_refinement.refine_focal_length", True)) else "0",
            "--BundleAdjustment.refine_principal_point",
            "1" if bool(get_nested(self.config.raw, "colmap_refinement.refine_principal_point", False)) else "0",
            "--BundleAdjustment.refine_extra_params",
            "1" if bool(get_nested(self.config.raw, "colmap_refinement.refine_extra_params", True)) else "0",
            "--BundleAdjustment.max_num_iterations",
            str(get_nested(self.config.raw, "colmap_refinement.max_num_iterations", 100)),
        ]
        started = time.perf_counter()
        try:
            run_logged_command(cmd, self.paths.logs_dir / "colmap_bundle_adjuster.log", check=True)
        except RuntimeError as exc:
            return {"status": "failed", "reason": str(exc), "colmap_refinement_time": round(time.perf_counter() - started, 3)}
        return {"status": "ok", "colmap_refinement_time": round(time.perf_counter() - started, 3), "refined_model": str(self.paths.colmap_refined)}

    def collect_metrics(self, predictions: dict[str, Any], refinement: dict[str, Any]) -> dict[str, Any]:
        confidence = np.asarray(predictions.get("confidence", []), dtype=float)
        points = predictions.get("points3D", [])
        metrics = {
            "input_images": len(predictions.get("cameras", [])),
            "used_images": len(predictions.get("cameras", [])),
            "camera_count": len(predictions.get("cameras", [])),
            "valid_depth_ratio": predictions.get("valid_depth_ratio", "unavailable"),
            "mean_confidence": round(float(confidence.mean()), 6) if confidence.size else "unavailable",
            "median_confidence": round(float(np.median(confidence)), 6) if confidence.size else "unavailable",
            "point_count_before_filter": len(points),
            "point_count_after_filter": len(points),
            "segment_count": predictions.get("segment_count", 1),
            "segment_alignment_error": predictions.get("segment_alignment_error", "unavailable"),
            "vggt_inference_time": predictions.get("vggt_inference_time", "unavailable"),
            "colmap_refinement_time": refinement.get("colmap_refinement_time", "unavailable"),
            "total_time": _sum_known([predictions.get("vggt_inference_time"), refinement.get("colmap_refinement_time")]),
            "relative_scale": True,
            "refinement_success": refinement.get("status") == "ok",
            "refinement": refinement,
        }
        if bool(get_nested(self.config.raw, "scale_calibration.enabled", False)):
            try:
                scale = known_distance_scale(
                    np.asarray(get_nested(self.config.raw, "scale_calibration.point_a", []), dtype=float),
                    np.asarray(get_nested(self.config.raw, "scale_calibration.point_b", []), dtype=float),
                    float(get_nested(self.config.raw, "scale_calibration.known_distance_m", 0.0)),
                )
                metrics["scale_calibration"] = {"enabled": True, "method": "known_distance", "scale_factor": scale}
                metrics["relative_scale"] = False
            except (TypeError, ValueError) as exc:
                metrics["scale_calibration"] = {"enabled": True, "status": "failed", "reason": str(exc)}
        if (self.paths.colmap_refined / "images.txt").exists():
            refined = evaluate_sparse_model(self.scene, "vggt", self.paths.colmap_refined, self.config, {"input_image_count": metrics["used_images"]})
            metrics.update({f"refined_{k}": v for k, v in refined.items() if k not in {"scene", "mode"}})
        write_json(self.config.reports_dir / f"{self.scene}_vggt_metrics.json", metrics)
        write_json(self.paths.run_dir / "metrics.json", metrics)
        return metrics


def run_vggt_pipeline(scene: str, image_dir: Path, config: UpgradeConfig) -> dict[str, Any]:
    reconstructor = VGGTReconstructor(config, scene, image_dir)
    manifest = reconstructor.prepare_images()
    env = reconstructor.check_environment()
    if not env.get("ready"):
        raise RuntimeError(f"{env.get('message')} Report: {config.reports_dir / f'{scene}_vggt_environment.json'}")
    used = [row for row in manifest if row["used"]]
    max_batch = int(get_nested(config.raw, "vggt.max_images_per_batch", 32))
    if len(used) > max_batch:
        message = f"Current bootstrap supports one VGGT batch up to {max_batch} images; got {len(used)}. Increase batching implementation before running this scene."
        write_json(config.reports_dir / f"{scene}_vggt_metrics.json", {"status": "skipped", "reason": message})
        raise RuntimeError(message)
    predictions = reconstructor.run_inference(manifest)
    initial = reconstructor.export_colmap_model(predictions, manifest)
    refinement = reconstructor.refine_with_colmap()
    metrics = reconstructor.collect_metrics(predictions, refinement)
    write_vggt_comparison(scene, config, metrics)
    return {"status": "ok", "run_dir": str(reconstructor.paths.run_dir), "initial_model": str(initial), "metrics": metrics}


def write_ply(path: Path, points: list[list[float]]) -> None:
    ensure_parent(path)
    lines = ["ply", "format ascii 1.0", f"element vertex {len(points)}", "property float x", "property float y", "property float z", "end_header"]
    lines += [f"{p[0]} {p[1]} {p[2]}" for p in points]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vggt_comparison(scene: str, config: UpgradeConfig, vggt_metrics: dict[str, Any]) -> dict[str, str]:
    rows = [
        ("registered_images", "Registered images"),
        ("registration_rate", "Registration rate"),
        ("number_of_points3D", "3D points"),
        ("mean_track_length", "Mean track length"),
        ("mean_reprojection_error", "Mean reprojection error"),
    ]
    legacy = _load_report(config.reports_dir / f"{scene}_legacy_metrics.json")
    global_m = _load_report(config.reports_dir / f"{scene}_global_metrics.json")
    md = config.reports_dir / f"{scene}_vggt_comparison.md"
    csv = config.reports_dir / f"{scene}_vggt_comparison.csv"
    ensure_parent(md)
    lines = ["| Metric | Legacy | Global | VGGT Initial | VGGT Refined |", "| --- | --- | --- | --- | --- |"]
    csv_lines = ["Metric,Legacy,Global,VGGT Initial,VGGT Refined"]
    for key, label in rows:
        refined_key = f"refined_{key}"
        line = [label, legacy.get(key, "unavailable"), global_m.get(key, "unavailable"), vggt_metrics.get(key, "unavailable"), vggt_metrics.get(refined_key, "unavailable")]
        lines.append("| " + " | ".join(str(x) for x in line) + " |")
        csv_lines.append(",".join(str(x) for x in line))
    lines += [
        "",
        f"Selected model: {vggt_metrics.get('selected_model', 'not_auto_selected')}",
        "Scale: relative unless scale_calibration is configured.",
        f"COLMAP refinement success: {vggt_metrics.get('refinement_success')}",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return {"markdown": str(md), "csv": str(csv)}


def _load_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sum_known(values: list[Any]) -> float | str:
    numbers = [float(v) for v in values if isinstance(v, (int, float))]
    return round(sum(numbers), 3) if numbers else "unavailable"
