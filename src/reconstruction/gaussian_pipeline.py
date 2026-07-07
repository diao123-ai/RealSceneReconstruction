"""Gaussian display branch adapters for 3DGS and 2DGS."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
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
