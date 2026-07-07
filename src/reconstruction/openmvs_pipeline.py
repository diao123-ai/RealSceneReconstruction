"""OpenMVS mesh reconstruction integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .command_runner import CommandRunner
from .config import AppConfig
from .environment import find_openmvs_program
from .utils import ensure_dir

OPENMVS_PROGRAMS = ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"]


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
