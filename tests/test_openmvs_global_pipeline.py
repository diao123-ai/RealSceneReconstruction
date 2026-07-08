from __future__ import annotations

import json
from pathlib import Path

from reconstruction.cache_cleanup import scan_cache
from reconstruction.global_config import load_upgrade_config
from reconstruction.openmvs_pipeline import (
    build_dense_command,
    build_interface_command,
    build_mesh_command,
    build_refine_command,
    build_texture_command,
    check_openmvs_environment,
    check_selected_global_for_openmvs,
    run_openmvs_stage,
    write_final_output_strategy,
    write_openmvs_gaussian_comparison,
)


def _write_colmap_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "cameras.txt").write_text("1 OPENCV 24 16 20 20 12 8 0 0 0 0\n", encoding="utf-8")
    (path / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 frame_000001.jpg\n\n"
        "2 1 0 0 0 1 0 0 1 frame_000002.jpg\n\n",
        encoding="utf-8",
    )
    (path / "points3D.txt").write_text("1 0 0 3 255 0 0 0.5 1 1 2 1\n", encoding="utf-8")


def _config(tmp_path: Path, with_tools: bool = False):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for idx in range(1, 263):
        (image_dir / f"frame_{idx:06d}.jpg").write_bytes(b"fake")
    selected = tmp_path / "selected_model_txt"
    _write_colmap_model(selected)
    (tmp_path / "sparse_points.ply").write_text("ply\nformat ascii 1.0\nelement vertex 1\nend_header\n0 0 0\n", encoding="utf-8")
    (tmp_path / "camera_trajectory.json").write_text("[]", encoding="utf-8")
    manifest = {
        "selected_pipeline": "global_4_1_sift",
        "selection_status": "final",
        "selected_model": str(selected),
        "metrics": {
            "mean_reprojection_error": 0.5,
            "diagnostics": {
                "sparse_points_ply": str(tmp_path / "sparse_points.ply"),
                "trajectory_json": str(tmp_path / "camera_trajectory.json"),
            },
        },
    }
    manifest_path = tmp_path / "selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    openmvs_bin = tmp_path / "openmvs_bin"
    if with_tools:
        openmvs_bin.mkdir()
        for name in ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh", "Viewer"]:
            (openmvs_bin / f"{name}.exe").write_text("", encoding="utf-8")
    return load_upgrade_config(
        "configs/openmvs_global.yaml",
        overrides={
            "paths": {
                "image_directory": str(image_dir),
                "selected_model_path": str(selected),
                "selected_manifest_path": str(manifest_path),
                "openmvs_bin_dir": str(openmvs_bin) if with_tools else str(tmp_path / "missing_openmvs"),
                "output_root": str(tmp_path / "reconstruction" / "openmvs" / "unit" / "global_4_1_sift"),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs"),
            },
            "openmvs": {"openmvs_bin_dir": str(openmvs_bin) if with_tools else str(tmp_path / "missing_openmvs")},
            "comparison": {
                "gaussian_ply": str(tmp_path / "gaussian" / "splat.ply"),
                "gaussian_render_dir": str(tmp_path / "renders"),
            },
        },
    )


def test_openmvs_missing_environment_reports_clear_status(tmp_path: Path) -> None:
    config = _config(tmp_path)
    env = check_openmvs_environment(config)
    assert env["status"] == "openmvs_not_configured"
    assert "InterfaceCOLMAP" in env["missing"]
    assert (tmp_path / "reports" / "openmvs_environment.json").exists()


def test_selected_model_check_uses_global_selected_and_262_images(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = check_selected_global_for_openmvs("unit", config)
    assert result["status"] == "ok"
    assert result["selected_pipeline"] == "global_4_1_sift"
    assert result["image_count"] == 262


def test_openmvs_command_construction_does_not_rerun_colmap(tmp_path: Path) -> None:
    config = _config(tmp_path, with_tools=True)
    check = check_selected_global_for_openmvs("unit", config)
    interface = build_interface_command(config, check, tmp_path / "scene.mvs", tmp_path)
    assert "InterfaceCOLMAP.exe" in interface[0]
    assert str(check["selected_model_path"]) in interface
    assert "--image-folder" in interface
    assert all("colmap" not in part.lower() or "interfacecolmap" in part.lower() for part in interface)

    run_dir = tmp_path / "run"
    dense_cmd, dense_outputs = build_dense_command(config, run_dir, run_dir / "02_dense")
    mesh_cmd, mesh_outputs = build_mesh_command(config, run_dir, run_dir / "03_mesh")
    refine_cmd, refine_outputs = build_refine_command(config, run_dir, run_dir / "04_refine")
    assert "DensifyPointCloud.exe" in dense_cmd[0]
    assert dense_outputs["dense_mvs"].endswith("scene_dense.mvs")
    assert "ReconstructMesh.exe" in mesh_cmd[0]
    assert mesh_outputs["mesh_ply"].endswith("scene_mesh.ply")
    assert "RefineMesh.exe" in refine_cmd[0]
    assert refine_outputs["refined_ply"].endswith("scene_mesh_refined.ply")


def test_texture_uses_mesh_when_refine_output_missing(tmp_path: Path) -> None:
    config = _config(tmp_path, with_tools=True)
    run_dir = tmp_path / "run"
    (run_dir / "03_mesh").mkdir(parents=True)
    mesh_mvs = run_dir / "03_mesh" / "scene_mesh.mvs"
    mesh_mvs.write_text("mesh", encoding="utf-8")
    cmd, outputs = build_texture_command(config, run_dir, run_dir / "05_texture")
    assert "TextureMesh.exe" in cmd[0]
    assert outputs["texture_input_mvs"] == str(mesh_mvs)
    assert outputs["textured_obj"].endswith("scene_textured.obj")


def test_openmvs_reports_and_strategy_without_fabricating_results(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_openmvs_stage("unit", "full", "selected", config)
    assert result["status"] == "skipped"
    assert result["reason"] == "openmvs_not_configured"
    comparison = write_openmvs_gaussian_comparison("unit", config)
    strategy = write_final_output_strategy("unit", config)
    assert comparison["legacy_openmvs"]["status"] == "unavailable"
    assert strategy["keep_gaussian_route"] is True
    assert strategy["keep_openmvs_mesh_route"] is True


def test_cleanup_protects_openmvs_and_gaussian_outputs(tmp_path: Path) -> None:
    scan_root = Path("temp") / "openmvs_cleanup_case"
    root = Path.cwd() / scan_root
    protected = [
        root / "reconstruction" / "openmvs" / "ignatius" / "global_4_1_sift" / "run" / "scene.mvs",
        root / "reconstruction" / "openmvs" / "ignatius" / "global_4_1_sift" / "run" / "scene_textured.obj",
        root / "outputs" / "gaussian" / "ignatius" / "splatfacto_global" / "splat.ply",
        root / "outputs" / "renders" / "ignatius" / "splatfacto_global" / "preview.tmp",
    ]
    for path in protected:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("protected", encoding="utf-8")
    cache = root / "__pycache__"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "x.pyc").write_bytes(b"x")
    config = load_upgrade_config(
        "configs/cleanup.yaml",
        overrides={
            "paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")},
            "cleanup": {"scan_root": str(scan_root), "minimum_file_age_days": 0},
        },
    )

    result = scan_cache(config, "all", apply=True)

    assert result["cleanup_result"]["deleted_count"] >= 1
    for path in protected:
        assert path.exists()
