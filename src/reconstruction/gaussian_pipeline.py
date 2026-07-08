"""Gaussian display branch adapters for 3DGS and 2DGS."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .global_config import UpgradeConfig, get_nested, save_config_snapshot
from .tooling import command_version, run_logged_command
from .utils import ensure_dir, write_json


COLMAP_MODEL_FILES = ["cameras.txt", "images.txt", "points3D.txt"]


@dataclass(frozen=True)
class CameraSource:
    name: str
    model_path: Path
    image_path: Path
    metrics: dict[str, Any]
    relative_scale: bool


def gaussian_run_dir(config: UpgradeConfig, scene: str, backend: str) -> Path:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    return config.path("paths.reconstruction_dir") / "gaussian" / scene / backend / run_id


def resolve_gaussian_python(config: UpgradeConfig) -> str:
    return str(get_nested(config.raw, "gaussian.python_path", "") or os.environ.get("GAUSSIAN_PYTHON") or sys.executable)


def resolve_gaussian_repo(config: UpgradeConfig, backend: str) -> str:
    backend_key = "gaussian_2dgs" if backend == "2dgs" else "gaussian_3dgs"
    return str(
        get_nested(config.raw, f"{backend_key}.repo_path", "")
        or get_nested(config.raw, "gaussian.repo_path", "")
        or os.environ.get("GAUSSIAN_REPO")
        or ""
    )


def check_gaussian_environment(config: UpgradeConfig, backend: str) -> dict[str, Any]:
    if backend == "nerfstudio_splatfacto":
        return check_nerfstudio_splatfacto_environment(config)
    python_path = resolve_gaussian_python(config)
    repo_path = resolve_gaussian_repo(config, backend)
    train_entry = get_train_entry(config, backend)
    entry_path = Path(repo_path) / train_entry if repo_path else Path(train_entry)
    status = {
        "backend": backend,
        "execution_mode": get_nested(config.raw, "gaussian.execution_mode", "subprocess"),
        "python_path": python_path,
        "python_exists": Path(python_path).exists() if "\\" in python_path or "/" in python_path else shutil.which(python_path) is not None,
        "repo_path": repo_path,
        "repo_exists": bool(repo_path and Path(repo_path).exists()),
        "train_entry": train_entry,
        "train_entry_exists": bool(repo_path and entry_path.exists()),
        "allow_dependency_download": bool(get_nested(config.raw, "gaussian.allow_dependency_download", False)),
        "allow_cpu_fallback": bool(get_nested(config.raw, "gaussian.allow_cpu_fallback", False)),
        "torch": command_version([python_path, "-c", "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"]),
    }
    status["ready"] = bool(status["python_exists"] and status["repo_exists"] and status["train_entry_exists"])
    if not status["ready"]:
        status["message"] = "Gaussian backend is not ready. Configure gaussian repo_path/train_entry and python_path; dependencies are not auto-installed."
    else:
        status["message"] = "Gaussian backend is ready."
    return status


def get_train_entry(config: UpgradeConfig, backend: str) -> str:
    key = "gaussian_2dgs.train_entry" if backend == "2dgs" else "gaussian_3dgs.train_entry"
    return str(get_nested(config.raw, key, get_nested(config.raw, "gaussian.train_entry", "train.py")))


def choose_camera_source(scene: str, requested: str, config: UpgradeConfig) -> CameraSource:
    candidates: list[tuple[str, Path, Path, Path]] = []
    keyframes = config.path("paths.keyframes_dir") / scene
    image_dir = _scene_image_dir(config, scene)
    if requested == "selected":
        check = check_selected_global_model(scene, config)
        if check["status"] != "ok":
            raise RuntimeError(check["reason"])
        return CameraSource(
            "selected",
            Path(str(check["selected_model_path"])),
            image_dir,
            check.get("metrics", {}),
            bool(check.get("relative_scale", True)),
        )
    if requested in {"auto"}:
        auto_report = config.reports_dir / f"{scene}_auto_selection.json"
        if auto_report.exists():
            data = json.loads(auto_report.read_text(encoding="utf-8"))
            if data.get("selected_model") == "vggt":
                candidates.append(("vggt", _latest_vggt_model(config, scene), keyframes, config.reports_dir / f"{scene}_vggt_metrics.json"))
            elif data.get("selected_model") == "global":
                candidates.append(("global", _global_model(config, scene), keyframes, config.reports_dir / f"{scene}_global_metrics.json"))
        candidates += [
            ("global", _global_model(config, scene), keyframes, config.reports_dir / f"{scene}_global_metrics.json"),
            ("vggt", _latest_vggt_model(config, scene), keyframes, config.reports_dir / f"{scene}_vggt_metrics.json"),
        ]
    elif requested == "global":
        candidates.append(("global", _global_model(config, scene), keyframes, config.reports_dir / f"{scene}_global_metrics.json"))
    elif requested == "vggt":
        candidates.append(("vggt", _latest_vggt_model(config, scene), keyframes, config.reports_dir / f"{scene}_vggt_metrics.json"))
    else:
        raise ValueError(f"Unsupported camera source: {requested}")
    for name, model, images, metrics_path in candidates:
        if is_colmap_text_model(model):
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            return CameraSource(name, model, images, metrics, bool(metrics.get("relative_scale", name == "vggt")))
    raise RuntimeError(f"No valid COLMAP text model found for camera_source={requested}. Checked: {[str(c[1]) for c in candidates]}")


def _global_model(config: UpgradeConfig, scene: str) -> Path:
    return config.path("paths.reconstruction_dir") / "colmap_global" / scene / "model_txt"


def _latest_vggt_model(config: UpgradeConfig, scene: str) -> Path:
    root = config.path("paths.reconstruction_dir") / "vggt" / scene
    runs = sorted([p for p in root.glob("*") if p.is_dir()], key=lambda p: p.name, reverse=True) if root.exists() else []
    for run in runs:
        refined = run / "colmap" / "refined"
        initial = run / "colmap" / "initial"
        if is_colmap_text_model(refined):
            return refined
        if is_colmap_text_model(initial):
            return initial
    return root / "missing"


def is_colmap_text_model(path: Path) -> bool:
    return path.exists() and all((path / name).exists() for name in COLMAP_MODEL_FILES)


def validate_colmap_model(path: Path) -> dict[str, Any]:
    if not is_colmap_text_model(path):
        raise RuntimeError(f"COLMAP text model is incomplete: {path}")
    cameras = _count_model_rows(path / "cameras.txt")
    images = _count_image_rows(path / "images.txt")
    points = _count_model_rows(path / "points3D.txt")
    bad_pose = _contains_bad_float(path / "images.txt")
    if cameras <= 0 or images <= 0:
        raise RuntimeError(f"COLMAP model has no cameras or images: {path}")
    if bad_pose:
        raise RuntimeError(f"COLMAP images.txt contains NaN or Inf: {path}")
    return {"camera_count": cameras, "image_count": images, "point_count": points}


def prepare_gaussian_dataset(scene: str, backend: str, camera_source: str, config: UpgradeConfig) -> dict[str, Any]:
    source = choose_camera_source(scene, camera_source, config)
    counts = validate_colmap_model(source.model_path)
    run_dir = gaussian_run_dir(config, scene, backend)
    sparse = run_dir / "sparse" / "0"
    images_ref = run_dir / "images"
    for folder in [run_dir / "input", images_ref, sparse, run_dir / "training", run_dir / "checkpoints", run_dir / "renders", run_dir / "metrics", run_dir / "exports", run_dir / "logs"]:
        ensure_dir(folder)
    for name in COLMAP_MODEL_FILES:
        shutil.copy2(source.model_path / name, sparse / name)
    save_config_snapshot(config, run_dir)
    image_count = len([p for p in source.image_path.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if source.image_path.exists() else 0
    manifest = {
        "scene": scene,
        "backend": backend,
        "camera_source": source.name,
        "image_count": image_count,
        "camera_count": counts["camera_count"],
        "point_count": counts["point_count"],
        "source_model_path": str(source.model_path),
        "image_path": str(source.image_path),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "relative_scale": source.relative_scale,
        "configuration_hash": _config_hash(config.raw),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "manifest.json", manifest)
    train, val = split_train_validation(source.image_path, config)
    write_json(run_dir / "training" / "train_images.json", train)
    write_json(run_dir / "training" / "validation_images.json", val)
    return {"status": "ok", "run_dir": str(run_dir), "manifest": manifest, "train_images": len(train), "validation_images": len(val)}


def build_train_command(config: UpgradeConfig, backend: str, run_dir: Path, resume_checkpoint: str | None = None) -> list[str]:
    repo = resolve_gaussian_repo(config, backend)
    entry = get_train_entry(config, backend)
    python_path = resolve_gaussian_python(config)
    cmd = [python_path, str(Path(repo) / entry), "--source_path", str(run_dir), "--model_path", str(run_dir / "checkpoints")]
    iterations = get_nested(config.raw, "gaussian.iterations", 30000)
    cmd += ["--iterations", str(iterations)]
    if resume_checkpoint:
        cmd += ["--start_checkpoint", resume_checkpoint]
    return cmd


def run_gaussian_stage(scene: str, backend: str, stage: str, camera_source: str, config: UpgradeConfig, resume_checkpoint: str | None = None) -> dict[str, Any]:
    if backend == "nerfstudio_splatfacto":
        return run_splatfacto_stage(scene, stage, camera_source, config, resume_checkpoint)
    env = check_gaussian_environment(config, backend)
    write_json(config.reports_dir / f"{scene}_{backend}_environment.json", env)
    if stage == "prepare":
        return prepare_gaussian_dataset(scene, backend, camera_source, config)
    if stage in {"render", "export"}:
        prepared = prepare_gaussian_dataset(scene, backend, camera_source, config)
        return render_placeholder(scene, backend, config, prepared) if stage == "render" else export_gaussian_model(scene, backend, config, prepared)
    if not env["ready"]:
        result = {"status": "failed", "backend_status": "failed", "stage": stage, "reason": env["message"], "environment": env}
        write_json(config.reports_dir / f"{scene}_{backend}_metrics.json", result)
        return result
    prepared = prepare_gaussian_dataset(scene, backend, camera_source, config)
    run_dir = Path(prepared["run_dir"])
    if stage == "train":
        cmd = build_train_command(config, backend, run_dir, resume_checkpoint)
        started = time.perf_counter()
        try:
            run_logged_command(cmd, run_dir / "logs" / "train.log", cwd=Path(resolve_gaussian_repo(config, backend)), check=True)
            status = "ok"
            reason = ""
        except RuntimeError as exc:
            status = "failed"
            reason = str(exc)
        metrics = collect_gaussian_metrics(scene, backend, config, prepared, status, reason, time.perf_counter() - started)
        return metrics
    raise ValueError(stage)


def collect_gaussian_metrics(scene: str, backend: str, config: UpgradeConfig, prepared: dict[str, Any], status: str, reason: str, elapsed: float) -> dict[str, Any]:
    manifest = prepared["manifest"]
    metrics = {
        "backend_status": status,
        "failure_reason": reason,
        "camera_source": manifest["camera_source"],
        "training_images": prepared["train_images"],
        "validation_images": prepared["validation_images"],
        "iterations_completed": "unavailable" if status != "ok" else get_nested(config.raw, "gaussian.iterations", "unavailable"),
        "training_time": round(elapsed, 3),
        "peak_gpu_memory": "unavailable",
        "gaussian_count": "unavailable",
        "checkpoint_size": "unavailable",
        "render_fps": "unavailable",
        "mean_render_time": "unavailable",
        "PSNR": "unavailable",
        "SSIM": "unavailable",
        "LPIPS": "unavailable",
        "camera_registration_rate": manifest.get("camera_registration_rate", "unavailable"),
        "camera_reprojection_error": manifest.get("camera_reprojection_error", "unavailable"),
        "relative_scale": manifest["relative_scale"],
        "backend": backend,
        "resolution_scale": get_nested(config.raw, "gaussian.resolution_scale", 1.0),
        "image_resolution": "unavailable",
        "CUDA版本": command_version([resolve_gaussian_python(config), "-c", "import torch; print(torch.version.cuda)"]),
        "GPU名称": command_version([resolve_gaussian_python(config), "-c", "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"]),
        "PyTorch版本": command_version([resolve_gaussian_python(config), "-c", "import torch; print(torch.__version__)"]),
        "repository_commit": "unavailable",
    }
    write_json(config.reports_dir / f"{scene}_{backend}_metrics.json", metrics)
    write_gaussian_comparison(scene, config)
    return metrics


def render_placeholder(scene: str, backend: str, config: UpgradeConfig, prepared: dict[str, Any]) -> dict[str, Any]:
    render_dir = config.root / "outputs" / "renders" / scene / backend
    ensure_dir(render_dir)
    result = {"status": "skipped", "reason": "Rendering requires a configured Gaussian backend render entry.", "render_dir": str(render_dir)}
    write_json(render_dir / "render_status.json", result)
    return result


def export_gaussian_model(scene: str, backend: str, config: UpgradeConfig, prepared: dict[str, Any]) -> dict[str, Any]:
    export_dir = config.root / "outputs" / "gaussian" / scene / backend
    ensure_dir(export_dir)
    manifest = {
        "scene": scene,
        "title": scene,
        "backend": backend,
        "model_path": "",
        "thumbnail_path": "",
        "preview_video": "",
        "camera_path": prepared["manifest"]["source_model_path"],
        "coordinate_system": "COLMAP/OpenCV camera convention",
        "relative_scale": prepared["manifest"]["relative_scale"],
        "point_count": prepared["manifest"]["point_count"],
        "file_size": 0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(export_dir / "viewer_manifest.json", manifest)
    write_json(config.root / "outputs" / "gaussian" / scene / "viewer_manifest.json", manifest)
    return {"status": "ok", "viewer_manifest": str(export_dir / "viewer_manifest.json")}


def write_gaussian_comparison(scene: str, config: UpgradeConfig) -> dict[str, str]:
    metrics = {}
    for backend in ["3dgs", "2dgs"]:
        path = config.reports_dir / f"{scene}_{backend}_metrics.json"
        metrics[backend] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows = [
        ("Backend status", "backend_status"),
        ("Camera source", "camera_source"),
        ("Training images", "training_images"),
        ("Validation images", "validation_images"),
        ("Training time", "training_time"),
        ("Peak GPU memory", "peak_gpu_memory"),
        ("Gaussian count", "gaussian_count"),
        ("Checkpoint size", "checkpoint_size"),
        ("PSNR", "PSNR"),
        ("SSIM", "SSIM"),
        ("LPIPS", "LPIPS"),
        ("Mean render time", "mean_render_time"),
        ("FPS", "render_fps"),
    ]
    md = config.reports_dir / f"{scene}_gaussian_comparison.md"
    csv = config.reports_dir / f"{scene}_gaussian_comparison.csv"
    lines = ["| 指标 | 3DGS | 2DGS |", "| --- | --- | --- |"]
    csv_lines = ["Metric,3DGS,2DGS"]
    for label, key in rows:
        lines.append(f"| {label} | {metrics['3dgs'].get(key, 'unavailable')} | {metrics['2dgs'].get(key, 'unavailable')} |")
        csv_lines.append(f"{label},{metrics['3dgs'].get(key, 'unavailable')},{metrics['2dgs'].get(key, 'unavailable')}")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return {"markdown": str(md), "csv": str(csv)}


def split_train_validation(image_dir: Path, config: UpgradeConfig) -> tuple[list[str], list[str]]:
    images = sorted([p.name for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not bool(get_nested(config.raw, "evaluation.enabled", True)):
        return images, []
    every = int(get_nested(config.raw, "evaluation.holdout_every", 8))
    max_val = int(get_nested(config.raw, "evaluation.max_validation_images", 30))
    val = [name for idx, name in enumerate(images) if every > 0 and idx % every == 0][:max_val]
    train = [name for name in images if name not in set(val)]
    return train, val


def _count_model_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#"))


def _count_image_rows(path: Path) -> int:
    lines = [line for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#")]
    return (len(lines) + 1) // 2


def _contains_bad_float(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="ignore").lower()
    return "nan" in text or "inf" in text


def _config_hash(raw: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _scene_image_dir(config: UpgradeConfig, scene: str) -> Path:
    configured = get_nested(config.raw, "splatfacto.image_directory") or get_nested(config.raw, "scene.image_directory")
    if configured:
        return config.path("splatfacto.image_directory") if get_nested(config.raw, "splatfacto.image_directory") else config.path("scene.image_directory")
    return config.path("paths.keyframes_dir") / scene


def _selection_manifest_path(scene: str, config: UpgradeConfig) -> Path:
    configured = get_nested(config.raw, "splatfacto.selection_manifest_path")
    if configured:
        return config.path("splatfacto.selection_manifest_path")
    return config.path("paths.reconstruction_dir") / "selected" / scene / "selection_manifest.json"


def _selected_model_path(scene: str, config: UpgradeConfig, manifest: dict[str, Any] | None = None) -> Path:
    configured = get_nested(config.raw, "splatfacto.selected_model_path")
    if configured:
        return config.path("splatfacto.selected_model_path")
    selected = (manifest or {}).get("selected_model") or (manifest or {}).get("selected_model_path")
    if selected:
        return Path(str(selected))
    return config.path("paths.reconstruction_dir") / "selected" / scene / "selected_model_txt"


def check_selected_global_model(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    manifest_path = _selection_manifest_path(scene, config)
    if not manifest_path.exists():
        result = {"status": "failed", "reason": f"selection_manifest not found: {manifest_path}", "scene": scene}
        _write_report_pair(config.reports_dir / f"{scene}_selected_global_model_check", result)
        return result
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_model = _selected_model_path(scene, config, manifest)
    metrics = manifest.get("metrics", {})
    required = {
        "cameras": (selected_model / "cameras.txt").exists() or (selected_model / "cameras.bin").exists(),
        "images": (selected_model / "images.txt").exists() or (selected_model / "images.bin").exists(),
        "points3D": (selected_model / "points3D.txt").exists() or (selected_model / "points3D.bin").exists(),
    }
    diagnostics = metrics.get("diagnostics", {}) if isinstance(metrics, dict) else {}
    sparse_points = Path(str(diagnostics.get("sparse_points_ply", ""))) if diagnostics.get("sparse_points_ply") else selected_model.parent / "sparse_points.ply"
    trajectory = Path(str(diagnostics.get("trajectory_json", ""))) if diagnostics.get("trajectory_json") else selected_model.parent / "camera_trajectory.json"
    ok = (
        manifest.get("selected_pipeline") == "global_4_1_sift"
        and manifest.get("selection_status") == "final"
        and selected_model.exists()
        and all(required.values())
        and (selected_model / "cameras.txt").exists()
        and (selected_model / "images.txt").exists()
        and (selected_model / "points3D.txt").exists()
    )
    reason = "" if ok else "Selected model is missing, incomplete, binary-only, or not final global_4_1_sift."
    result = {
        "status": "ok" if ok else "failed",
        "reason": reason,
        "scene": scene,
        "selected_pipeline": manifest.get("selected_pipeline"),
        "selection_status": manifest.get("selection_status"),
        "selection_manifest_path": str(manifest_path),
        "selected_model_path": str(selected_model),
        "source_model_path": manifest.get("source_model_path", ""),
        "required_files": required,
        "sparse_points_ply": str(sparse_points),
        "sparse_points_ply_exists": sparse_points.exists(),
        "camera_trajectory_json": str(trajectory),
        "camera_trajectory_json_exists": trajectory.exists(),
        "ready_for_gaussian_training": bool(manifest.get("ready_for_gaussian_training")),
        "relative_scale": bool(manifest.get("relative_scale", True)),
        "metrics": metrics,
    }
    _write_report_pair(config.reports_dir / f"{scene}_selected_global_model_check", result)
    return result


def _resolve_splatfacto_path(config: UpgradeConfig, key: str, exe: str) -> str:
    configured = get_nested(config.raw, f"splatfacto.{key}", "")
    if configured:
        return str(config.path(f"splatfacto.{key}"))
    python_path = get_nested(config.raw, "splatfacto.nerfstudio_python_path", "")
    if python_path:
        scripts = Path(str(config.path("splatfacto.nerfstudio_python_path"))).parent
        return str(scripts / exe)
    return exe


def check_nerfstudio_splatfacto_environment(config: UpgradeConfig) -> dict[str, Any]:
    python_path = str(config.path("splatfacto.nerfstudio_python_path", sys.executable))
    ns_train = _resolve_splatfacto_path(config, "ns_train_path", "ns-train.exe" if sys.platform.startswith("win") else "ns-train")
    ns_process = _resolve_splatfacto_path(config, "ns_process_data_path", "ns-process-data.exe" if sys.platform.startswith("win") else "ns-process-data")
    ns_render = _resolve_splatfacto_path(config, "ns_render_path", "ns-render.exe" if sys.platform.startswith("win") else "ns-render")
    ns_export = _resolve_splatfacto_path(config, "ns_export_path", "ns-export.exe" if sys.platform.startswith("win") else "ns-export")
    ns_eval = _resolve_splatfacto_path(config, "ns_eval_path", "ns-eval.exe" if sys.platform.startswith("win") else "ns-eval")
    info_cmd = [
        python_path,
        "-c",
        "import importlib.util, torch; "
        "import nerfstudio; "
        "print('nerfstudio=' + str(getattr(nerfstudio, '__version__', 'unknown'))); "
        "print('torch=' + torch.__version__); "
        "print('cuda_available=' + str(torch.cuda.is_available())); "
        "print('cuda=' + str(torch.version.cuda)); "
        "print('gpu=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')); "
        "print('gpu_memory_bytes=' + (str(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else '0')); "
        "print('gsplat_available=' + str(importlib.util.find_spec('gsplat') is not None))",
    ]
    info = _run_probe(info_cmd, timeout=45)
    train_help = _run_probe([ns_train, "--help"], timeout=45)
    splat_help = _run_probe([ns_train, "splatfacto", "--help"], timeout=60) if Path(ns_train).exists() else {"stdout": "", "stderr": "", "returncode": -1}
    text = f"{train_help.get('stdout', '')}\n{train_help.get('stderr', '')}\n{splat_help.get('stdout', '')}\n{splat_help.get('stderr', '')}".lower()
    parsed = _parse_key_value_output(info.get("stdout", ""))
    status = {
        "backend": "nerfstudio_splatfacto",
        "python_path": python_path,
        "python_exists": Path(python_path).exists(),
        "ns_train_path": ns_train,
        "ns_train_exists": Path(ns_train).exists(),
        "ns_process_data_path": ns_process,
        "ns_process_data_exists": Path(ns_process).exists(),
        "ns_render_path": ns_render,
        "ns_render_exists": Path(ns_render).exists(),
        "ns_export_path": ns_export,
        "ns_export_exists": Path(ns_export).exists(),
        "ns_eval_path": ns_eval,
        "ns_eval_exists": Path(ns_eval).exists(),
        "nerfstudio_version": parsed.get("nerfstudio", "unavailable"),
        "torch_version": parsed.get("torch", "unavailable"),
        "cuda_available": parsed.get("cuda_available", "False") == "True",
        "cuda_version": parsed.get("cuda", "unavailable"),
        "gpu_name": parsed.get("gpu", ""),
        "gpu_memory_bytes": parsed.get("gpu_memory_bytes", "0"),
        "gsplat_available": parsed.get("gsplat_available", "False") == "True",
        "splatfacto_available": "splatfacto" in text,
        "allow_cpu_fallback": bool(get_nested(config.raw, "splatfacto.allow_cpu_fallback", False)),
        "allow_dependency_download": bool(get_nested(config.raw, "splatfacto.allow_dependency_download", False)),
        "python_probe": info,
        "ns_train_help_returncode": train_help.get("returncode"),
        "ns_splatfacto_help_returncode": splat_help.get("returncode"),
    }
    status["ready"] = bool(status["python_exists"] and status["ns_train_exists"] and status["splatfacto_available"] and status["cuda_available"] and status["gsplat_available"])
    status["message"] = "Nerfstudio Splatfacto is ready." if status["ready"] else "Nerfstudio Splatfacto is not fully ready; see environment report."
    _write_report_pair(config.reports_dir / "nerfstudio_splatfacto_environment", status)
    return status


def prepare_splatfacto_dataset(scene: str, camera_source: str, config: UpgradeConfig) -> dict[str, Any]:
    source = choose_camera_source(scene, camera_source, config)
    counts = validate_colmap_model(source.model_path)
    run_dir = gaussian_run_dir(config, scene, "nerfstudio_splatfacto")
    dataset_dir = run_dir / "dataset"
    images_dir = dataset_dir / "images"
    colmap_dir = dataset_dir / "colmap" / "sparse" / "0"
    for folder in [dataset_dir, images_dir, colmap_dir, run_dir / "logs", run_dir / "training", run_dir / "renders", run_dir / "exports", run_dir / "metrics"]:
        ensure_dir(folder)
    linked = _link_or_copy_images(source.image_path, images_dir)
    for name in COLMAP_MODEL_FILES:
        shutil.copy2(source.model_path / name, colmap_dir / name)
    transforms = _colmap_to_nerfstudio_transforms(source.model_path, images_dir)
    write_json(dataset_dir / "transforms.json", transforms)
    save_config_snapshot(config, run_dir)
    _write_yaml_snapshot(config, run_dir / "config_snapshot.yaml")
    manifest = {
        "status": "ok",
        "scene": scene,
        "backend": "nerfstudio_splatfacto",
        "run_dir": str(run_dir),
        "dataset_dir": str(dataset_dir),
        "transforms_path": str(dataset_dir / "transforms.json"),
        "camera_source": source.name,
        "source_model_path": str(source.model_path),
        "source_image_path": str(source.image_path),
        "image_count": len(linked),
        "camera_count": counts["camera_count"],
        "registered_image_count": counts["image_count"],
        "point_count": counts["point_count"],
        "image_materialization": linked,
        "reran_colmap": False,
        "modified_source_images": False,
        "relative_scale": source.relative_scale,
        "configuration_hash": _config_hash(config.raw),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(dataset_dir / "dataset_manifest.json", manifest)
    write_json(run_dir / "manifest.json", manifest)
    _write_report_pair(config.reports_dir / f"{scene}_splatfacto_dataset_prepare", manifest)
    return manifest


def build_splatfacto_train_command(config: UpgradeConfig, prepared: dict[str, Any], profile: str) -> list[str]:
    ns_train = _resolve_splatfacto_path(config, "ns_train_path", "ns-train.exe" if sys.platform.startswith("win") else "ns-train")
    steps = int(get_nested(config.raw, f"splatfacto.{profile}_iterations", 300 if profile == "smoke" else 3000))
    output_root = config.path("splatfacto.output_dir", "outputs/ignatius/splatfacto_global")
    experiment = str(get_nested(config.raw, "splatfacto.experiment_name", "ignatius_splatfacto_global"))
    timestamp = f"{profile}_{Path(str(prepared['run_dir'])).name}"
    cmd = [
        ns_train,
        "splatfacto",
        "--max-num-iterations",
        str(steps),
        "--output-dir",
        str(output_root),
        "--experiment-name",
        experiment,
        "--timestamp",
        timestamp,
        "--viewer.quit-on-train-completion",
        "True",
        "nerfstudio-data",
        "--data",
        str(prepared["dataset_dir"]),
    ]
    downscale = get_nested(config.raw, "splatfacto.downscale_factor")
    if downscale:
        cmd += ["--downscale-factor", str(downscale)]
    load_points = bool(get_nested(config.raw, "splatfacto.load_3d_points", False))
    cmd += ["--load-3D-points", "True" if load_points else "False"]
    return cmd


def build_splatfacto_render_command(config: UpgradeConfig, config_path: Path, output_path: Path) -> list[str]:
    ns_render = _resolve_splatfacto_path(config, "ns_render_path", "ns-render.exe" if sys.platform.startswith("win") else "ns-render")
    return [
        ns_render,
        "dataset",
        "--load-config",
        str(config_path),
        "--output-path",
        str(output_path),
        "--split",
        str(get_nested(config.raw, "splatfacto.render_split", "train")),
        "--rendered-output-names",
        "rgb",
    ]


def build_splatfacto_export_command(config: UpgradeConfig, config_path: Path, output_dir: Path) -> list[str]:
    ns_export = _resolve_splatfacto_path(config, "ns_export_path", "ns-export.exe" if sys.platform.startswith("win") else "ns-export")
    return [ns_export, "gaussian-splat", "--load-config", str(config_path), "--output-dir", str(output_dir)]


def run_splatfacto_stage(scene: str, stage: str, camera_source: str, config: UpgradeConfig, resume_checkpoint: str | None = None) -> dict[str, Any]:
    if stage == "check-selected":
        return check_selected_global_model(scene, config)
    if stage == "env":
        return check_nerfstudio_splatfacto_environment(config)
    if stage == "prepare":
        return prepare_splatfacto_dataset(scene, camera_source, config)
    if stage in {"train-smoke", "train-medium"}:
        return run_splatfacto_training(scene, config, camera_source, "smoke" if stage == "train-smoke" else "medium", resume_checkpoint)
    if stage == "render":
        return run_splatfacto_render(scene, config)
    if stage == "export":
        return run_splatfacto_export(scene, config)
    if stage == "final-report":
        return write_splatfacto_final_report(scene, config)
    raise ValueError(stage)


def run_splatfacto_training(scene: str, config: UpgradeConfig, camera_source: str, profile: str, resume_checkpoint: str | None = None) -> dict[str, Any]:
    env = check_nerfstudio_splatfacto_environment(config)
    if not env["ready"]:
        result = _training_result(scene, profile, "skipped", "environment_not_ready", env=env)
        _write_report_pair(config.reports_dir / f"{scene}_splatfacto_{profile}_training", result)
        _write_metrics_report(scene, config, result)
        return result
    if profile == "medium" and not _latest_training_result(config, scene, "smoke", require_ok=True):
        result = _training_result(scene, profile, "skipped", "smoke_training_not_successful", env=env)
        _write_report_pair(config.reports_dir / f"{scene}_splatfacto_{profile}_training", result)
        _write_metrics_report(scene, config, result)
        return result
    prepared = prepare_splatfacto_dataset(scene, camera_source, config)
    run_dir = Path(str(prepared["run_dir"]))
    cmd = build_splatfacto_train_command(config, prepared, profile)
    if resume_checkpoint:
        cmd += ["--load-dir", resume_checkpoint]
    command_txt = run_dir / "logs" / f"train_{profile}_command.txt"
    command_txt.write_text(" ".join(cmd) + "\n", encoding="utf-8")
    started = time.perf_counter()
    proc = _run_command(cmd, run_dir / "logs", f"train_{profile}", timeout=int(get_nested(config.raw, f"splatfacto.{profile}_timeout_seconds", 3600 if profile == "smoke" else 14400)))
    elapsed = time.perf_counter() - started
    checkpoints = sorted(Path(str(config.path("splatfacto.output_dir", "outputs/ignatius/splatfacto_global"))).glob("**/*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    configs = sorted(Path(str(config.path("splatfacto.output_dir", "outputs/ignatius/splatfacto_global"))).glob("**/config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    finished_after_timeout = proc["returncode"] == -9 and checkpoints and "Training Finished" in ((proc.get("stdout") or "") + (proc.get("stderr") or ""))
    status = "ok" if proc["returncode"] == 0 or finished_after_timeout else "failed"
    result = {
        "status": status,
        "stage": f"train-{profile}",
        "scene": scene,
        "profile": profile,
        "train_command": cmd,
        "config_path": str(configs[0]) if configs else "unavailable",
        "checkpoint_path": str(checkpoints[0]) if checkpoints else "unavailable",
        "iterations_completed": int(get_nested(config.raw, f"splatfacto.{profile}_iterations", 300 if profile == "smoke" else 3000)) if status == "ok" else "unavailable",
        "training_time": round(elapsed, 3),
        "peak_gpu_memory": _query_peak_gpu_memory(config),
        "failure_reason": "viewer_timeout_after_training_finished" if finished_after_timeout else ("" if status == "ok" else _failure_reason(proc)),
        "run_dir": str(run_dir),
        "dataset_manifest": str(Path(str(prepared["dataset_dir"])) / "dataset_manifest.json"),
        "stdout_log": proc["stdout_log"],
        "stderr_log": proc["stderr_log"],
        "backend_environment": env,
    }
    _write_report_pair(config.reports_dir / f"{scene}_splatfacto_{profile}_training", result)
    _write_metrics_report(scene, config, result)
    return result


def run_splatfacto_render(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    latest = _latest_training_result(config, scene, "medium", require_ok=True) or _latest_training_result(config, scene, "smoke", require_ok=True)
    render_dir = config.path("splatfacto.render_dir", f"outputs/renders/{scene}/splatfacto_global") / time.strftime("%Y%m%d_%H%M%S")
    ensure_dir(render_dir)
    if not latest or latest.get("config_path") in {None, "", "unavailable"}:
        result = {"status": "skipped", "stage": "render", "reason": "no_successful_training_config", "render_dir": str(render_dir)}
        _write_report_pair(config.reports_dir / f"{scene}_splatfacto_render", result)
        return result
    output_path = render_dir / "dataset_rgb"
    cmd = build_splatfacto_render_command(config, Path(str(latest["config_path"])), output_path)
    proc = _run_command(cmd, render_dir, "render", timeout=int(get_nested(config.raw, "splatfacto.render_timeout_seconds", 3600)))
    result = {
        "status": "ok" if proc["returncode"] == 0 else "failed",
        "stage": "render",
        "render_dir": str(render_dir),
        "preview_video": str(output_path) if output_path.exists() else "unavailable",
        "command": cmd,
        "stdout_log": proc["stdout_log"],
        "stderr_log": proc["stderr_log"],
        "failure_reason": "" if proc["returncode"] == 0 else _failure_reason(proc),
    }
    _write_report_pair(config.reports_dir / f"{scene}_splatfacto_render", result)
    return result


def run_splatfacto_export(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    latest = _latest_training_result(config, scene, "medium", require_ok=True) or _latest_training_result(config, scene, "smoke", require_ok=True)
    export_dir = config.path("splatfacto.export_dir", f"outputs/gaussian/{scene}/splatfacto_global") / time.strftime("%Y%m%d_%H%M%S")
    ensure_dir(export_dir)
    if not latest or latest.get("config_path") in {None, "", "unavailable"}:
        result = {"status": "skipped", "stage": "export", "reason": "no_successful_training_config", "export_dir": str(export_dir)}
        _write_report_pair(config.reports_dir / f"{scene}_splatfacto_export", result)
        return result
    cmd = build_splatfacto_export_command(config, Path(str(latest["config_path"])), export_dir)
    command_txt = export_dir / "command.txt"
    command_txt.write_text(" ".join(cmd) + "\n", encoding="utf-8")
    proc = _run_command(cmd, export_dir, "export", timeout=int(get_nested(config.raw, "splatfacto.export_timeout_seconds", 3600)))
    ply_files = sorted(export_dir.glob("*.ply"), key=lambda p: p.stat().st_size, reverse=True)
    manifest = {
        "status": "ok" if proc["returncode"] == 0 and bool(ply_files) else ("failed" if proc["returncode"] != 0 else "unsupported"),
        "stage": "export",
        "export_dir": str(export_dir),
        "gaussian_ply": str(ply_files[0]) if ply_files else "unavailable",
        "file_size": ply_files[0].stat().st_size if ply_files else 0,
        "checkpoint_path": latest.get("checkpoint_path", "unavailable"),
        "training_config_path": latest.get("config_path", "unavailable"),
        "input_camera_model_path": str(_selected_model_path(scene, config)),
        "relative_scale": "COLMAP sparse model scale is arbitrary/relative unless externally aligned.",
        "command": cmd,
        "command_txt": str(command_txt),
        "stdout_log": proc["stdout_log"],
        "stderr_log": proc["stderr_log"],
        "failure_reason": "" if proc["returncode"] == 0 else _failure_reason(proc),
    }
    write_json(export_dir / "export_manifest.json", manifest)
    _write_yaml_snapshot(config, export_dir / "config_snapshot.yaml")
    _write_report_pair(config.reports_dir / f"{scene}_splatfacto_export", manifest)
    return manifest


def write_splatfacto_final_report(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    selected = _read_json(config.reports_dir / f"{scene}_selected_global_model_check.json")
    env = _read_json(config.reports_dir / "nerfstudio_splatfacto_environment.json")
    prepare = _read_json(config.reports_dir / f"{scene}_splatfacto_dataset_prepare.json")
    smoke = _read_json(config.reports_dir / f"{scene}_splatfacto_smoke_training.json")
    medium = _read_json(config.reports_dir / f"{scene}_splatfacto_medium_training.json")
    render = _read_json(config.reports_dir / f"{scene}_splatfacto_render.json")
    export = _read_json(config.reports_dir / f"{scene}_splatfacto_export.json")
    legacy = _read_json(config.reports_dir / f"{scene}_benchmark.json")
    legacy_metrics = _find_pipeline_metrics(legacy, "legacy")
    global_metrics = selected.get("metrics", {}) if isinstance(selected, dict) else {}
    result = {
        "scene": scene,
        "official_sparse_pipeline": "global_4_1_sift",
        "recommended_pipeline": [
            "Ignatius images",
            "COLMAP 4.1 SIFT features",
            "sequential matching",
            "view_graph_calibrator",
            "global_mapper",
            "Bundle Adjustment",
            "selected global model",
            "Nerfstudio Splatfacto",
            "Gaussian PLY / render preview",
        ],
        "legacy_total_time": legacy_metrics.get("total_time", "unavailable"),
        "global_total_time": global_metrics.get("total_time", "unavailable"),
        "speedup_vs_legacy": _ratio_improvement(legacy_metrics.get("total_time"), global_metrics.get("total_time")),
        "legacy_reprojection_error": legacy_metrics.get("mean_reprojection_error", "unavailable"),
        "global_reprojection_error": global_metrics.get("mean_reprojection_error", "unavailable"),
        "reprojection_error_improvement": _ratio_improvement(legacy_metrics.get("mean_reprojection_error"), global_metrics.get("mean_reprojection_error")),
        "vggt_status": "blocked_timeout",
        "vggt_not_adopted_reason": "VGGT imports are fixed, but long inference timed out and is not blocking the Global mainline.",
        "selected_model_check": selected,
        "nerfstudio_environment": env,
        "dataset_prepare": prepare,
        "smoke_training": smoke,
        "medium_training": medium,
        "render": render,
        "export": export,
        "metrics": _read_json(config.reports_dir / f"{scene}_splatfacto_global_metrics.json"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_report_pair(config.reports_dir / f"{scene}_final_pipeline_report", result)
    return result


def _link_or_copy_images(source_dir: Path, target_dir: Path) -> list[dict[str, str]]:
    images = sorted([p for p in source_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    result: list[dict[str, str]] = []
    for src in images:
        dst = target_dir / src.name
        method = "existing"
        if not dst.exists():
            try:
                os.link(src, dst)
                method = "hardlink"
            except OSError:
                shutil.copy2(src, dst)
                method = "copy"
        result.append({"source": str(src), "target": str(dst), "method": method})
    return result


def _colmap_to_nerfstudio_transforms(model_path: Path, images_dir: Path) -> dict[str, Any]:
    cameras = _parse_colmap_cameras(model_path / "cameras.txt")
    images = _parse_colmap_images(model_path / "images.txt")
    first_camera = cameras[images[0]["camera_id"]] if images else next(iter(cameras.values()))
    frames = []
    for image in images:
        camera = cameras[image["camera_id"]]
        frames.append(
            {
                "file_path": f"images/{image['name']}",
                "transform_matrix": _colmap_pose_to_c2w(image["qvec"], image["tvec"]),
                "fl_x": camera["fl_x"],
                "fl_y": camera["fl_y"],
                "cx": camera["cx"],
                "cy": camera["cy"],
                "w": camera["width"],
                "h": camera["height"],
                "k1": camera.get("k1", 0.0),
                "k2": camera.get("k2", 0.0),
                "p1": camera.get("p1", 0.0),
                "p2": camera.get("p2", 0.0),
            }
        )
    return {
        "camera_model": "OPENCV",
        "fl_x": first_camera["fl_x"],
        "fl_y": first_camera["fl_y"],
        "cx": first_camera["cx"],
        "cy": first_camera["cy"],
        "w": first_camera["width"],
        "h": first_camera["height"],
        "k1": first_camera.get("k1", 0.0),
        "k2": first_camera.get("k2", 0.0),
        "p1": first_camera.get("p1", 0.0),
        "p2": first_camera.get("p2", 0.0),
        "applied_transform": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]],
        "frames": frames,
    }


def _parse_colmap_cameras(path: Path) -> dict[int, dict[str, Any]]:
    cameras: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id, model, width, height = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        if model == "SIMPLE_PINHOLE":
            fl_x = fl_y = params[0]
            cx, cy = params[1], params[2]
            extra = {}
        elif model == "PINHOLE":
            fl_x, fl_y, cx, cy = params[:4]
            extra = {}
        elif model == "SIMPLE_RADIAL":
            fl_x = fl_y = params[0]
            cx, cy = params[1], params[2]
            extra = {"k1": params[3]}
        else:
            fl_x, fl_y, cx, cy = params[:4]
            extra = {"k1": params[4] if len(params) > 4 else 0.0, "k2": params[5] if len(params) > 5 else 0.0, "p1": params[6] if len(params) > 6 else 0.0, "p2": params[7] if len(params) > 7 else 0.0}
        cameras[camera_id] = {"model": model, "width": width, "height": height, "fl_x": fl_x, "fl_y": fl_y, "cx": cx, "cy": cy, **extra}
    return cameras


def _parse_colmap_images(path: Path) -> list[dict[str, Any]]:
    rows = [line for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line and not line.startswith("#")]
    images: list[dict[str, Any]] = []
    for row in rows:
        parts = row.split()
        if len(parts) < 10:
            continue
        if not Path(" ".join(parts[9:])).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            continue
        images.append(
            {
                "image_id": int(parts[0]),
                "qvec": [float(v) for v in parts[1:5]],
                "tvec": [float(v) for v in parts[5:8]],
                "camera_id": int(parts[8]),
                "name": " ".join(parts[9:]),
            }
        )
    return images


def _colmap_pose_to_c2w(qvec: list[float], tvec: list[float]) -> list[list[float]]:
    r = _qvec_to_rotmat(qvec)
    rt = [[r[j][i] for j in range(3)] for i in range(3)]
    center = [-sum(rt[i][j] * tvec[j] for j in range(3)) for i in range(3)]
    for row in rt:
        row[1] *= -1
        row[2] *= -1
    return [
        [rt[0][0], rt[0][1], rt[0][2], center[0]],
        [rt[1][0], rt[1][1], rt[1][2], center[1]],
        [rt[2][0], rt[2][1], rt[2][2], center[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _qvec_to_rotmat(qvec: list[float]) -> list[list[float]]:
    qw, qx, qy, qz = qvec
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return [
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ]


def _run_probe(cmd: list[str], timeout: int = 30) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=_utf8_env())
        return {"command": cmd, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"command": cmd, "returncode": -1, "stdout": "", "stderr": str(exc)}


def _run_command(cmd: list[str], log_dir: Path, name: str, timeout: int) -> dict[str, Any]:
    ensure_dir(log_dir)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=_utf8_env())
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        returncode, stdout, stderr = -9, exc.stdout or "", f"timeout after {timeout}s\n{exc.stderr or ''}"
    except OSError as exc:
        returncode, stdout, stderr = -1, "", str(exc)
    stdout_log = log_dir / f"{name}_stdout.log"
    stderr_log = log_dir / f"{name}_stderr.log"
    command_txt = log_dir / f"{name}_command.txt"
    stdout_log.write_text(stdout, encoding="utf-8")
    stderr_log.write_text(stderr, encoding="utf-8")
    command_txt.write_text(" ".join(cmd) + "\n", encoding="utf-8")
    return {"command": cmd, "returncode": returncode, "stdout_log": str(stdout_log), "stderr_log": str(stderr_log), "stdout": stdout, "stderr": stderr}


def _utf8_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    ffmpeg_dir = Path(__file__).resolve().parents[2] / "external_tools" / "ffmpeg" / "bin"
    if ffmpeg_dir.exists():
        env["PATH"] = str(ffmpeg_dir) + os.pathsep + env.get("PATH", "")
    return env


def _parse_key_value_output(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def _training_result(scene: str, profile: str, status: str, reason: str, env: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "stage": f"train-{profile}",
        "scene": scene,
        "profile": profile,
        "failure_reason": reason,
        "training_time": "unavailable",
        "peak_gpu_memory": "unavailable",
        "checkpoint_path": "unavailable",
        "config_path": "unavailable",
        "backend_environment": env or {},
    }


def _latest_training_result(config: UpgradeConfig, scene: str, profile: str, require_ok: bool = False) -> dict[str, Any] | None:
    result = _read_json(config.reports_dir / f"{scene}_splatfacto_{profile}_training.json")
    if not result:
        return None
    if require_ok and result.get("status") != "ok":
        checkpoint = result.get("checkpoint_path")
        finished = result.get("failure_reason") == "viewer_timeout_after_training_finished" or "Training Finished" in str(result.get("failure_reason", ""))
        if not (finished and checkpoint and Path(str(checkpoint)).exists()):
            return None
    return result


def _query_peak_gpu_memory(config: UpgradeConfig) -> str:
    python_path = str(config.path("splatfacto.nerfstudio_python_path", sys.executable))
    probe = _run_probe([python_path, "-c", "import torch; print(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 'unavailable')"], timeout=20)
    return (probe.get("stdout") or "").strip() or "unavailable"


def _failure_reason(proc: dict[str, Any]) -> str:
    text = ((proc.get("stderr") or "") + "\n" + (proc.get("stdout") or "")).strip()
    return text[-2000:] if text else f"command_returncode_{proc.get('returncode')}"


def _write_metrics_report(scene: str, config: UpgradeConfig, latest: dict[str, Any]) -> None:
    medium = _read_json(config.reports_dir / f"{scene}_splatfacto_medium_training.json")
    if medium.get("status") == "ok":
        latest = medium
    metrics = {
        "scene": scene,
        "backend": "nerfstudio_splatfacto",
        "latest_stage": latest.get("stage"),
        "latest_status": latest.get("status"),
        "PSNR": "unavailable",
        "SSIM": "unavailable",
        "LPIPS": "unavailable",
        "training_time": latest.get("training_time", "unavailable"),
        "render_time": "unavailable",
        "FPS": "unavailable",
        "checkpoint_size": _file_size(latest.get("checkpoint_path")),
        "exported_model_size": "unavailable",
        "gaussian_count": "unavailable",
        "peak_gpu_memory": latest.get("peak_gpu_memory", "unavailable"),
        "image_count": "unavailable",
        "camera_source": "selected",
        "sparse_pipeline_source": "global_4_1_sift",
    }
    _write_report_pair(config.reports_dir / f"{scene}_splatfacto_global_metrics", metrics)


def _file_size(path_value: Any) -> Any:
    if not path_value or str(path_value) == "unavailable":
        return "unavailable"
    path = Path(str(path_value))
    return path.stat().st_size if path.exists() else "unavailable"


def _write_report_pair(base: Path, data: dict[str, Any]) -> None:
    write_json(base.with_suffix(".json"), data)
    lines = [f"# {base.name}", ""]
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        lines.append(f"- {key}: {value}")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_yaml_snapshot(config: UpgradeConfig, path: Path) -> None:
    try:
        import yaml

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config.raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    except Exception:
        write_json(path.with_suffix(".json"), config.raw)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _find_pipeline_metrics(report: dict[str, Any], pipeline: str) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    for key in ["routes", "pipelines", "results"]:
        value = report.get(key)
        if isinstance(value, list):
            for item in value:
                if item.get("pipeline") == pipeline or item.get("route") == pipeline:
                    return item
        if isinstance(value, dict):
            return value.get(pipeline, {})
    return {}


def _ratio_improvement(old: Any, new: Any) -> Any:
    try:
        old_f, new_f = float(old), float(new)
    except (TypeError, ValueError):
        return "unavailable"
    if old_f == 0:
        return "unavailable"
    return round((old_f - new_f) / old_f, 6)
