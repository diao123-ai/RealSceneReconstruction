"""OpenMVS mesh reconstruction integration."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .command_runner import CommandRunner
from .config import AppConfig
from .environment import find_openmvs_program
from .global_config import UpgradeConfig, get_nested, save_config_snapshot
from .tooling import command_version
from .utils import ensure_dir, write_json

OPENMVS_PROGRAMS = ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"]
OPENMVS_OPTIONAL_PROGRAMS = ["Viewer"]


def get_openmvs_programs(config: AppConfig) -> dict[str, str | None]:
    return {name: find_openmvs_program(config, name) for name in OPENMVS_PROGRAMS}


def openmvs_status(config: AppConfig) -> dict[str, Any]:
    programs = get_openmvs_programs(config)
    missing = [name for name, path in programs.items() if not path]
    return {
        "available": not missing,
        "programs": programs,
        "missing": missing,
        "message": "OpenMVS is available." if not missing else "OpenMVS is not installed; COLMAP Poisson fallback will be used.",
    }


def run_openmvs(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    status = openmvs_status(config)
    programs = status["programs"]
    missing = status["missing"]
    if missing:
        return {
            "status": "skipped",
            "reason": "OpenMVS is not fully available.",
            "missing": missing,
            "kept_results": [str(config.paths.outputs_dir / "pointcloud" / "fused.ply")],
            "install": "Install OpenMVS and set tools.openmvs_bin_dir if executables are not on PATH.",
        }
    ensure_dir(config.paths.openmvs_workspace)
    ensure_dir(config.paths.outputs_dir / "mesh")
    ensure_dir(config.paths.outputs_dir / "textured_mesh")
    scene = config.project.scene_name
    work = config.paths.openmvs_workspace
    interface_mvs = work / f"{scene}.mvs"
    dense_mvs = work / f"{scene}_dense.mvs"
    mesh_mvs = work / f"{scene}_mesh.mvs"
    refined_mvs = work / f"{scene}_refined.mvs"
    textured_obj = config.paths.outputs_dir / "textured_mesh" / f"{scene}_textured.obj"
    def exe(name: str) -> str:
        return programs.get(name) or name
    cmds = [
        ("11_openmvs_interface.log", [exe("InterfaceCOLMAP"), "-i", str(config.paths.outputs_dir / "sparse"), "-o", str(interface_mvs), "--working-folder", str(work)]),
        ("12_openmvs_densify.log", [exe("DensifyPointCloud"), str(interface_mvs), "-o", str(dense_mvs), "--working-folder", str(work)]),
        ("13_openmvs_mesh.log", [exe("ReconstructMesh"), str(dense_mvs), "-o", str(mesh_mvs), "--working-folder", str(work)]),
        ("14_openmvs_refine.log", [exe("RefineMesh"), str(mesh_mvs), "-o", str(refined_mvs), "--working-folder", str(work)]),
        ("15_openmvs_texture.log", [exe("TextureMesh"), str(refined_mvs), "-o", str(textured_obj), "--working-folder", str(work)]),
    ]
    runner = CommandRunner(dry_run=dry_run)
    results = [runner.run(cmd, log_file=config.logs_dir / log) for log, cmd in cmds]
    if not dry_run and any(not r.ok for r in results):
        failed = [r.log_file for r in results if not r.ok][0]
        return {"status": "failed", "reason": f"OpenMVS command failed. See {failed}", "commands": [cmd for _, cmd in cmds]}
    return {
        "status": "dry-run" if dry_run else "ok",
        "raw_mesh": str(config.paths.outputs_dir / "mesh" / f"{scene}_raw.ply"),
        "refined_mesh": str(config.paths.outputs_dir / "mesh" / f"{scene}_refined.ply"),
        "textured_obj": str(textured_obj),
        "commands": [cmd for _, cmd in cmds],
    }


def check_openmvs_environment(config: UpgradeConfig) -> dict[str, Any]:
    programs = {name: _resolve_openmvs_program(config, name) for name in OPENMVS_PROGRAMS + OPENMVS_OPTIONAL_PROGRAMS}
    missing = [name for name in OPENMVS_PROGRAMS if not programs.get(name)]
    versions = {
        name: command_version([path, "--help"], timeout=20) if path else ""
        for name, path in programs.items()
    }
    cuda = command_version(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], timeout=10)
    result = {
        "status": "ok" if not missing else "openmvs_not_configured",
        "available": not missing,
        "programs": programs,
        "versions": versions,
        "cuda_available": bool(cuda),
        "cuda_info": cuda or "unavailable",
        "supports_current_pipeline": not missing,
        "missing": missing,
        "search_roots": [
            str(config.root),
            str(config.root / "external_tools"),
            "PATH",
            "OPENMVS_BIN_DIR",
        ],
        "message": "OpenMVS is available." if not missing else "OpenMVS executables are not configured. Install/configure official OpenMVS binaries and set openmvs.openmvs_bin_dir.",
    }
    _write_report_pair(config.reports_dir / "openmvs_environment", result)
    return result


def run_openmvs_stage(scene: str, stage: str, camera_source: str, config: UpgradeConfig) -> dict[str, Any]:
    if stage == "env":
        return check_openmvs_environment(config)
    if stage == "compare-gaussian":
        comparison = write_openmvs_gaussian_comparison(scene, config)
        strategy = write_final_output_strategy(scene, config)
        return {"status": "ok", "comparison": comparison, "strategy": strategy}
    if stage == "full":
        return run_openmvs_full(scene, camera_source, config)
    if stage == "interface":
        return run_openmvs_interface(scene, camera_source, config)
    if stage in {"dense", "mesh", "refine", "texture"}:
        return run_openmvs_incremental_stage(scene, stage, config)
    raise ValueError(stage)


def run_openmvs_full(scene: str, camera_source: str, config: UpgradeConfig) -> dict[str, Any]:
    env = check_openmvs_environment(config)
    check = check_selected_global_for_openmvs(scene, config)
    if check["status"] != "ok":
        return check
    if not env["available"]:
        result = {
            "status": "skipped",
            "reason": "openmvs_not_configured",
            "environment": env,
            "selected_model_check": check,
        }
        _write_metrics(scene, config, result)
        write_openmvs_gaussian_comparison(scene, config)
        write_final_output_strategy(scene, config)
        return result
    interface = run_openmvs_interface(scene, camera_source, config, env=env, check=check)
    if interface["status"] != "ok":
        _write_metrics(scene, config, interface)
        return interface
    dense = run_openmvs_incremental_stage(scene, "dense", config, env=env)
    mesh = run_openmvs_incremental_stage(scene, "mesh", config, env=env) if dense["status"] == "ok" else _stage_blocked("mesh", "dense_failed")
    refine = run_openmvs_incremental_stage(scene, "refine", config, env=env) if mesh["status"] == "ok" else _stage_blocked("refine", "mesh_failed")
    texture = run_openmvs_incremental_stage(scene, "texture", config, env=env) if mesh["status"] == "ok" else _stage_blocked("texture", "mesh_failed")
    summary = {"status": "ok" if texture.get("status") == "ok" else "partial", "interface": interface, "dense": dense, "mesh": mesh, "refine": refine, "texture": texture}
    _write_metrics(scene, config, summary)
    write_openmvs_gaussian_comparison(scene, config)
    write_final_output_strategy(scene, config)
    return summary


def check_selected_global_for_openmvs(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    manifest_path = _selected_manifest_path(scene, config)
    image_dir = _image_dir(scene, config)
    if not manifest_path.exists():
        result = {"status": "failed", "reason": f"selection manifest missing: {manifest_path}", "scene": scene}
        _write_report_pair(config.reports_dir / f"{scene}_global_selected_for_openmvs_check", result)
        return result
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = _selected_model_path(scene, config, manifest)
    diagnostics = manifest.get("metrics", {}).get("diagnostics", {}) if isinstance(manifest.get("metrics"), dict) else {}
    sparse_ply = Path(str(diagnostics.get("sparse_points_ply", ""))) if diagnostics.get("sparse_points_ply") else model_path.parent / "sparse_points.ply"
    trajectory = Path(str(diagnostics.get("trajectory_json", ""))) if diagnostics.get("trajectory_json") else model_path.parent / "camera_trajectory.json"
    images = sorted([p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if image_dir.exists() else []
    required = {
        "cameras": (model_path / "cameras.txt").exists() or (model_path / "cameras.bin").exists(),
        "images": (model_path / "images.txt").exists() or (model_path / "images.bin").exists(),
        "points3D": (model_path / "points3D.txt").exists() or (model_path / "points3D.bin").exists(),
        "sparse_points_ply": sparse_ply.exists(),
        "camera_trajectory_json": trajectory.exists(),
        "image_dir": image_dir.exists(),
    }
    ok = manifest.get("selected_pipeline") == "global_4_1_sift" and all(required.values()) and len(images) == 262
    result = {
        "status": "ok" if ok else "failed",
        "reason": "" if ok else "Selected model, diagnostics, or 262 Ignatius images are incomplete.",
        "scene": scene,
        "selected_pipeline": manifest.get("selected_pipeline"),
        "selection_status": manifest.get("selection_status"),
        "selected_model_path": str(model_path),
        "selection_manifest_path": str(manifest_path),
        "image_directory": str(image_dir),
        "image_count": len(images),
        "required": required,
        "sparse_points_ply": str(sparse_ply),
        "camera_trajectory_json": str(trajectory),
        "metrics": manifest.get("metrics", {}),
    }
    _write_report_pair(config.reports_dir / f"{scene}_global_selected_for_openmvs_check", result)
    return result


def run_openmvs_interface(scene: str, camera_source: str, config: UpgradeConfig, env: dict[str, Any] | None = None, check: dict[str, Any] | None = None) -> dict[str, Any]:
    env = env or check_openmvs_environment(config)
    check = check or check_selected_global_for_openmvs(scene, config)
    if check["status"] != "ok":
        return check
    run_dir = _new_run_dir(scene, config)
    stage_dir = ensure_dir(run_dir / "01_interface")
    _write_run_inputs(run_dir, config, check)
    if not env["available"]:
        result = {"status": "skipped", "stage": "interface", "reason": "openmvs_not_configured", "run_dir": str(run_dir), "environment": env, "selected_model_check": check}
        _write_stage_report(scene, config, "interface", result)
        return result
    scene_mvs = stage_dir / "scene.mvs"
    cmd = build_interface_command(config, check, scene_mvs, stage_dir)
    proc = _run_command(cmd, stage_dir, "interface")
    result = _stage_result("interface", proc, stage_dir, {"scene_mvs": str(scene_mvs), "scene_mvs_exists": scene_mvs.exists(), "command": cmd, "run_dir": str(run_dir)})
    _write_stage_report(scene, config, "interface", result)
    return result


def run_openmvs_incremental_stage(scene: str, stage: str, config: UpgradeConfig, env: dict[str, Any] | None = None) -> dict[str, Any]:
    env = env or check_openmvs_environment(config)
    run_dir = _latest_run_dir(scene, config)
    if not run_dir:
        result = {"status": "skipped", "stage": stage, "reason": "no_openmvs_run_dir"}
        _write_stage_report(scene, config, stage, result)
        return result
    if not env["available"]:
        result = {"status": "skipped", "stage": stage, "reason": "openmvs_not_configured", "run_dir": str(run_dir)}
        _write_stage_report(scene, config, stage, result)
        return result
    builders = {
        "dense": build_dense_command,
        "mesh": build_mesh_command,
        "refine": build_refine_command,
        "texture": build_texture_command,
    }
    stage_dirs = {"dense": "02_dense", "mesh": "03_mesh", "refine": "04_refine", "texture": "05_texture"}
    stage_dir = ensure_dir(run_dir / stage_dirs[stage])
    cmd, outputs = builders[stage](config, run_dir, stage_dir)
    proc = _run_command(cmd, stage_dir, stage)
    result = _stage_result(stage, proc, stage_dir, {"command": cmd, "run_dir": str(run_dir), **outputs, **_collect_output_stats(outputs)})
    _write_stage_report(scene, config, stage, result)
    return result


def build_interface_command(config: UpgradeConfig, check: dict[str, Any], output_mvs: Path, working_folder: Path) -> list[str]:
    exe = _resolve_openmvs_program(config, "InterfaceCOLMAP") or "InterfaceCOLMAP"
    return [
        exe,
        "-i",
        str(check["selected_model_path"]),
        "-o",
        str(output_mvs),
        "--image-folder",
        str(check["image_directory"]),
        "--working-folder",
        str(working_folder),
    ]


def build_dense_command(config: UpgradeConfig, run_dir: Path, stage_dir: Path) -> tuple[list[str], dict[str, str]]:
    exe = _resolve_openmvs_program(config, "DensifyPointCloud") or "DensifyPointCloud"
    input_mvs = run_dir / "01_interface" / "scene.mvs"
    dense_mvs = stage_dir / "scene_dense.mvs"
    dense_ply = stage_dir / "scene_dense.ply"
    cmd = [exe, str(input_mvs), "-o", str(dense_mvs), "--working-folder", str(stage_dir)]
    if value := get_nested(config.raw, "quality.max_resolution"):
        cmd += ["--max-resolution", str(value)]
    return cmd, {"dense_mvs": str(dense_mvs), "dense_ply": str(dense_ply)}


def build_mesh_command(config: UpgradeConfig, run_dir: Path, stage_dir: Path) -> tuple[list[str], dict[str, str]]:
    exe = _resolve_openmvs_program(config, "ReconstructMesh") or "ReconstructMesh"
    input_mvs = run_dir / "02_dense" / "scene_dense.mvs"
    mesh_mvs = stage_dir / "scene_mesh.mvs"
    mesh_ply = stage_dir / "scene_mesh.ply"
    return [exe, str(input_mvs), "-o", str(mesh_mvs), "--working-folder", str(stage_dir)], {"mesh_mvs": str(mesh_mvs), "mesh_ply": str(mesh_ply)}


def build_refine_command(config: UpgradeConfig, run_dir: Path, stage_dir: Path) -> tuple[list[str], dict[str, str]]:
    exe = _resolve_openmvs_program(config, "RefineMesh") or "RefineMesh"
    input_mvs = run_dir / "03_mesh" / "scene_mesh.mvs"
    refined_mvs = stage_dir / "scene_mesh_refined.mvs"
    refined_ply = stage_dir / "scene_mesh_refined.ply"
    cmd = [exe, str(input_mvs), "-o", str(refined_mvs), "--working-folder", str(stage_dir)]
    if value := get_nested(config.raw, "quality.mesh_smooth"):
        cmd += ["--smooth", str(value)]
    return cmd, {"refined_mvs": str(refined_mvs), "refined_ply": str(refined_ply)}


def build_texture_command(config: UpgradeConfig, run_dir: Path, stage_dir: Path) -> tuple[list[str], dict[str, str]]:
    exe = _resolve_openmvs_program(config, "TextureMesh") or "TextureMesh"
    refined = run_dir / "04_refine" / "scene_mesh_refined.mvs"
    input_mvs = refined if refined.exists() else run_dir / "03_mesh" / "scene_mesh.mvs"
    textured_mvs = stage_dir / "scene_textured.mvs"
    textured_obj = stage_dir / "scene_textured.obj"
    cmd = [exe, str(input_mvs), "-o", str(textured_obj), "--working-folder", str(stage_dir)]
    if value := get_nested(config.raw, "quality.texture_resolution"):
        cmd += ["--resolution-level", str(value)]
    return cmd, {"textured_mvs": str(textured_mvs), "textured_obj": str(textured_obj), "texture_input_mvs": str(input_mvs)}


def write_openmvs_gaussian_comparison(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    latest = _latest_run_dir(scene, config)
    texture_dir = latest / "05_texture" if latest else None
    gaussian_ply = config.path("comparison.gaussian_ply") if get_nested(config.raw, "comparison.gaussian_ply") else _latest_file(config.root / "outputs" / "gaussian" / scene / "splatfacto_global", "*.ply")
    gaussian_render = config.path("comparison.gaussian_render_dir") if get_nested(config.raw, "comparison.gaussian_render_dir") else config.root / "outputs" / "renders" / scene / "splatfacto_global"
    textured_obj = texture_dir / "scene_textured.obj" if texture_dir else Path("")
    legacy = _find_legacy_openmvs(config, scene)
    result = {
        "status": "ok",
        "global_openmvs": _model_summary(textured_obj, texture_dir),
        "splatfacto_gaussian": {
            "ply_path": str(gaussian_ply) if gaussian_ply else "unavailable",
            "ply_size": gaussian_ply.stat().st_size if gaussian_ply and gaussian_ply.exists() else "unavailable",
            "render_output": str(gaussian_render) if gaussian_render.exists() else "unavailable",
            "displayable": bool(gaussian_ply and gaussian_ply.exists()),
            "visual_notes": "User visual inspection reported lower clarity than the desired OpenMVS/textured mesh route.",
        },
        "legacy_openmvs": legacy,
        "subjective_checklist": {
            "clarity": "manual_visual_review_required",
            "holes": "manual_visual_review_required",
            "floating_points": "manual_visual_review_required",
            "edge_blur": "manual_visual_review_required",
            "color_abnormality": "manual_visual_review_required",
            "web_display": "Gaussian is displayable; OpenMVS mesh depends on textured OBJ availability.",
            "3d_printing": "OpenMVS mesh preferred when watertight/clean enough; Gaussian PLY is not a print mesh.",
            "presentation": "Use dual output if OpenMVS texture succeeds; otherwise keep Gaussian as immersive fallback.",
        },
        "contact_sheet": "unavailable",
        "contact_sheet_reason": "No automatic 3D model renderer configured for deterministic screenshots.",
    }
    _write_report_pair(config.reports_dir / f"{scene}_openmvs_vs_gaussian_visual_comparison", result)
    return result


def write_final_output_strategy(scene: str, config: UpgradeConfig) -> dict[str, Any]:
    metrics = _read_json(config.reports_dir / f"{scene}_global_openmvs_metrics.json")
    comparison = _read_json(config.reports_dir / f"{scene}_openmvs_vs_gaussian_visual_comparison.json")
    openmvs_success = metrics.get("status") == "ok" or (metrics.get("texture", {}).get("status") == "ok")
    result = {
        "clearest_output_route": "Global 4.1 + OpenMVS textured mesh" if openmvs_success else "unverified_until_openmvs_configured",
        "fastest_camera_recovery": "global_4_1_sift",
        "best_web_display": "dual_route" if openmvs_success else "Splatfacto Gaussian currently available; OpenMVS pending",
        "best_3d_printing": "OpenMVS mesh route after mesh cleanup/watertight validation",
        "best_presentation": "dual output: textured mesh for clarity, Gaussian for immersive browsing",
        "keep_gaussian_route": True,
        "keep_openmvs_mesh_route": True,
        "next_tengwangge_priority": "Run COLMAP 4.1 global_mapper first, then OpenMVS textured mesh; keep Splatfacto as parallel immersive output.",
        "do_not_dismiss_global_sfm": "Gaussian clarity does not invalidate the Global SfM camera model.",
        "openmvs_metrics": metrics,
        "comparison": comparison,
    }
    _write_report_pair(config.reports_dir / f"{scene}_final_output_strategy", result)
    return result


def _write_metrics(scene: str, config: UpgradeConfig, summary: dict[str, Any]) -> dict[str, Any]:
    check = _read_json(config.reports_dir / f"{scene}_global_selected_for_openmvs_check.json")
    metrics = check.get("metrics", {})
    stage_keys = ["interface", "dense", "mesh", "refine", "texture"]
    result = {
        "status": summary.get("status", "skipped"),
        "input_image_count": check.get("image_count", "unavailable"),
        "selected_pipeline": check.get("selected_pipeline", "global_4_1_sift"),
        "selected_colmap_reprojection_error": metrics.get("mean_reprojection_error", "unavailable"),
        "DensifyPointCloud_time": _stage_time(summary, "dense"),
        "ReconstructMesh_time": _stage_time(summary, "mesh"),
        "RefineMesh_time": _stage_time(summary, "refine"),
        "TextureMesh_time": _stage_time(summary, "texture"),
        "openmvs_total_time": sum(float(summary.get(k, {}).get("elapsed_seconds", 0) or 0) for k in stage_keys),
        "dense_point_count": summary.get("dense", {}).get("dense_point_count", "unavailable"),
        "mesh_vertices": summary.get("mesh", {}).get("mesh_vertices", "unavailable"),
        "mesh_faces": summary.get("mesh", {}).get("mesh_faces", "unavailable"),
        "refined_mesh_vertices": summary.get("refine", {}).get("refined_mesh_vertices", "unavailable"),
        "refined_mesh_faces": summary.get("refine", {}).get("refined_mesh_faces", "unavailable"),
        "texture_count": summary.get("texture", {}).get("texture_count", "unavailable"),
        "texture_total_size": summary.get("texture", {}).get("texture_total_size", "unavailable"),
        "obj_size": summary.get("texture", {}).get("obj_size", "unavailable"),
        "glb_size": "unavailable",
        "failure_stage": _failure_stage(summary),
        "recommended_use": "textured_mesh_for_clarity_and_printing_gaussian_for_immersive_viewing",
        **{key: summary.get(key, {}) for key in stage_keys if key in summary},
    }
    _write_report_pair(config.reports_dir / f"{scene}_global_openmvs_metrics", result)
    return result


def _resolve_openmvs_program(config: UpgradeConfig, name: str) -> str | None:
    exe = f"{name}.exe" if sys.platform.startswith("win") else name
    specific = get_nested(config.raw, f"openmvs.{_program_key(name)}")
    candidates: list[Path] = []
    if specific:
        candidates.append(config.path(f"openmvs.{_program_key(name)}"))
    bin_dir = get_nested(config.raw, "openmvs.openmvs_bin_dir") or get_nested(config.raw, "paths.openmvs_bin_dir")
    if bin_dir and bin_dir != "auto":
        candidates.append(config.path("openmvs.openmvs_bin_dir") / exe if get_nested(config.raw, "openmvs.openmvs_bin_dir") else config.path("paths.openmvs_bin_dir") / exe)
    env_dir = os.environ.get("OPENMVS_BIN_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / exe)
    for root in [config.root, config.root / "external_tools"]:
        found = next(root.rglob(exe), None) if root.exists() else None
        if found:
            candidates.append(found)
    path = shutil.which(name) or shutil.which(exe)
    if path:
        candidates.append(Path(path))
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _program_key(name: str) -> str:
    return {
        "InterfaceCOLMAP": "interface_colmap",
        "DensifyPointCloud": "densify_pointcloud",
        "ReconstructMesh": "reconstruct_mesh",
        "RefineMesh": "refine_mesh",
        "TextureMesh": "texture_mesh",
        "Viewer": "viewer",
    }[name]


def _selected_manifest_path(scene: str, config: UpgradeConfig) -> Path:
    return config.path("paths.selected_manifest_path") if get_nested(config.raw, "paths.selected_manifest_path") else config.root / "reconstruction" / "selected" / scene / "selection_manifest.json"


def _selected_model_path(scene: str, config: UpgradeConfig, manifest: dict[str, Any] | None = None) -> Path:
    if get_nested(config.raw, "paths.selected_model_path"):
        return config.path("paths.selected_model_path")
    selected = (manifest or {}).get("selected_model") or (manifest or {}).get("selected_model_path")
    return Path(str(selected)) if selected else config.root / "reconstruction" / "selected" / scene / "selected_model_txt"


def _image_dir(scene: str, config: UpgradeConfig) -> Path:
    if get_nested(config.raw, "paths.image_directory"):
        return config.path("paths.image_directory")
    return config.root / "data" / scene / "frames"


def _new_run_dir(scene: str, config: UpgradeConfig) -> Path:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    return ensure_dir(config.path("paths.output_root", f"reconstruction/openmvs/{scene}/global_4_1_sift") / run_id)


def _latest_run_dir(scene: str, config: UpgradeConfig) -> Path | None:
    root = config.path("paths.output_root", f"reconstruction/openmvs/{scene}/global_4_1_sift")
    runs = sorted([p for p in root.glob("*") if p.is_dir()], key=lambda p: p.name, reverse=True) if root.exists() else []
    return runs[0] if runs else None


def _write_run_inputs(run_dir: Path, config: UpgradeConfig, check: dict[str, Any]) -> None:
    save_config_snapshot(config, run_dir)
    _write_yaml_snapshot(config, run_dir / "config_snapshot.yaml")
    write_json(run_dir / "input_manifest.json", check)


def _run_command(cmd: list[str], stage_dir: Path, name: str) -> dict[str, Any]:
    started_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(stage_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except OSError as exc:
        returncode, stdout, stderr = -1, "", str(exc)
    elapsed = time.perf_counter() - started
    ended_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (stage_dir / f"{name}_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    (stage_dir / f"{name}_stdout.log").write_text(stdout, encoding="utf-8")
    (stage_dir / f"{name}_stderr.log").write_text(stderr, encoding="utf-8")
    return {"returncode": returncode, "stdout": stdout, "stderr": stderr, "elapsed_seconds": round(elapsed, 3), "started_at": started_wall, "ended_at": ended_wall}


def _stage_result(stage: str, proc: dict[str, Any], stage_dir: Path, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "ok" if proc["returncode"] == 0 else "failed",
        "stage": stage,
        "stage_dir": str(stage_dir),
        "returncode": proc["returncode"],
        "elapsed_seconds": proc["elapsed_seconds"],
        "failure_reason": "" if proc["returncode"] == 0 else ((proc.get("stderr") or proc.get("stdout") or "")[-2000:]),
        **extra,
    }


def _write_stage_report(scene: str, config: UpgradeConfig, stage: str, result: dict[str, Any]) -> None:
    _write_report_pair(config.reports_dir / f"{scene}_openmvs_{stage}", result)


def _stage_blocked(stage: str, reason: str) -> dict[str, Any]:
    return {"status": "skipped", "stage": stage, "reason": reason}


def _collect_output_stats(outputs: dict[str, str]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for key, value in outputs.items():
        path = Path(value)
        stats[f"{key}_exists"] = path.exists()
        stats[f"{key}_size"] = path.stat().st_size if path.exists() and path.is_file() else 0
    for key in ["mesh_ply", "refined_ply"]:
        if key in outputs:
            counts = _ply_counts(Path(outputs[key]))
            label = "refined_mesh" if key == "refined_ply" else "mesh"
            stats[f"{label}_vertices"] = counts.get("vertices", "unavailable")
            stats[f"{label}_faces"] = counts.get("faces", "unavailable")
    if "dense_ply" in outputs:
        stats["dense_point_count"] = _ply_counts(Path(outputs["dense_ply"])).get("vertices", "unavailable")
    if "textured_obj" in outputs:
        obj = Path(outputs["textured_obj"])
        stats["obj_size"] = obj.stat().st_size if obj.exists() else 0
        stats.update(_obj_counts(obj))
        texture_dir = obj.parent
        textures = [p for p in texture_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        stats["texture_count"] = len(textures)
        stats["texture_total_size"] = sum(p.stat().st_size for p in textures)
        stats["mtl_exists"] = (texture_dir / "scene_textured.mtl").exists()
    return stats


def _ply_counts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    counts: dict[str, Any] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[:200]:
            parts = line.split()
            if len(parts) == 3 and parts[:2] == ["element", "vertex"]:
                counts["vertices"] = int(parts[2])
            if len(parts) == 3 and parts[:2] == ["element", "face"]:
                counts["faces"] = int(parts[2])
            if line.strip() == "end_header":
                break
    except OSError:
        pass
    return counts


def _obj_counts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"obj_vertices": "unavailable", "obj_faces": "unavailable"}
    vertices = 0
    faces = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            vertices += 1
        elif line.startswith("f "):
            faces += 1
    return {"obj_vertices": vertices, "obj_faces": faces}


def _model_summary(obj: Path, texture_dir: Path | None) -> dict[str, Any]:
    if not obj or str(obj) in {"", "."} or not obj.exists() or not obj.is_file():
        return {
            "obj_path": "unavailable",
            "obj_exists": False,
            "obj_size": "unavailable",
            "mtl_exists": False,
            "texture_count": 0,
            "texture_total_size": 0,
            "displayable": False,
            "obj_vertices": "unavailable",
            "obj_faces": "unavailable",
        }
    textures = [p for p in texture_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}] if texture_dir and texture_dir.exists() else []
    return {
        "obj_path": str(obj) if obj else "unavailable",
        "obj_exists": bool(obj and obj.exists()),
        "obj_size": obj.stat().st_size if obj and obj.exists() else "unavailable",
        "mtl_exists": bool(texture_dir and (texture_dir / "scene_textured.mtl").exists()),
        "texture_count": len(textures),
        "texture_total_size": sum(p.stat().st_size for p in textures),
        "displayable": bool(obj and obj.exists()),
        **(_obj_counts(obj) if obj else {}),
    }


def _find_legacy_openmvs(config: UpgradeConfig, scene: str) -> dict[str, Any]:
    roots = [config.root / "outputs" / "textured_mesh", config.root / "reconstruction" / "openmvs" / scene / "legacy"]
    objs: list[Path] = []
    for root in roots:
        if root.exists():
            objs.extend(root.rglob("*.obj"))
    if not objs:
        return {"status": "unavailable", "reason": "No existing legacy OpenMVS textured OBJ found."}
    obj = sorted(objs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    return {"status": "available", **_model_summary(obj, obj.parent)}


def _latest_file(root: Path, pattern: str) -> Path | None:
    files = sorted(root.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
    return files[0] if files else None


def _stage_time(summary: dict[str, Any], stage: str) -> Any:
    return summary.get(stage, {}).get("elapsed_seconds", "unavailable")


def _failure_stage(summary: dict[str, Any]) -> str:
    for stage in ["interface", "dense", "mesh", "refine", "texture"]:
        item = summary.get(stage, {})
        if item.get("status") not in {None, "ok"}:
            return stage
    return ""


def _write_yaml_snapshot(config: UpgradeConfig, path: Path) -> None:
    try:
        import yaml

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config.raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    except Exception:
        write_json(path.with_suffix(".json"), config.raw)


def _write_report_pair(base: Path, data: dict[str, Any]) -> None:
    write_json(base.with_suffix(".json"), data)
    lines = [f"# {base.name}", ""]
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        lines.append(f"- {key}: {value}")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
