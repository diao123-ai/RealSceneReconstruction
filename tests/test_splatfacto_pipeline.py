from __future__ import annotations

import json
from pathlib import Path

from reconstruction.gaussian_pipeline import (
    build_splatfacto_export_command,
    build_splatfacto_render_command,
    build_splatfacto_train_command,
    check_gaussian_environment,
    check_selected_global_model,
    prepare_splatfacto_dataset,
    run_splatfacto_stage,
    write_splatfacto_final_report,
)
from reconstruction.global_config import load_upgrade_config


def _write_colmap_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "cameras.txt").write_text("# c\n1 OPENCV 640 480 500 501 320 240 0.1 0.01 0.001 0.002\n", encoding="utf-8")
    (path / "images.txt").write_text(
        "# i\n"
        "1 1 0 0 0 0 0 0 1 frame_001.jpg\n\n"
        "2 1 0 0 0 1 0 0 1 frame_002.jpg\n\n",
        encoding="utf-8",
    )
    (path / "points3D.txt").write_text("# p\n1 0 0 3 255 255 255 0.1 1 2\n", encoding="utf-8")


def _config(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ["frame_001.jpg", "frame_002.jpg"]:
        (images / name).write_bytes(b"fake")
    recon = tmp_path / "reconstruction"
    selected = recon / "selected" / "unit" / "selected_model_txt"
    _write_colmap_model(selected)
    manifest = {
        "scene": "unit",
        "selected_pipeline": "global_4_1_sift",
        "selection_status": "final",
        "selected_model": str(selected),
        "source_model_path": str(selected),
        "relative_scale": True,
        "ready_for_gaussian_training": True,
        "metrics": {
            "input_image_count": 2,
            "registered_image_count": 2,
            "mean_reprojection_error": 0.5,
            "total_time": 2.0,
            "diagnostics": {
                "sparse_points_ply": str(tmp_path / "sparse_points.ply"),
                "trajectory_json": str(tmp_path / "camera_trajectory.json"),
            },
        },
    }
    manifest_path = recon / "selected" / "unit" / "selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return load_upgrade_config(
        "configs/splatfacto_global.yaml",
        overrides={
            "scene": {"image_directory": str(images)},
            "paths": {
                "keyframes_dir": str(tmp_path / "keyframes"),
                "reconstruction_dir": str(recon),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs"),
            },
            "splatfacto": {
                "image_directory": str(images),
                "selected_model_path": str(selected),
                "selection_manifest_path": str(manifest_path),
                "nerfstudio_python_path": str(tmp_path / "missing_python.exe"),
                "ns_train_path": str(tmp_path / "ns-train.exe"),
                "ns_render_path": str(tmp_path / "ns-render.exe"),
                "ns_export_path": str(tmp_path / "ns-export.exe"),
                "output_dir": str(tmp_path / "outputs" / "train"),
                "render_dir": str(tmp_path / "outputs" / "render"),
                "export_dir": str(tmp_path / "outputs" / "export"),
                "smoke_iterations": 123,
                "medium_iterations": 456,
            },
        },
    )


def test_selected_global_model_check_and_manifest_parsing(tmp_path: Path):
    config = _config(tmp_path)
    result = check_selected_global_model("unit", config)
    assert result["status"] == "ok"
    assert result["selected_pipeline"] == "global_4_1_sift"
    assert Path(tmp_path / "reports" / "unit_selected_global_model_check.json").exists()


def test_nerfstudio_path_resolution_and_backend_availability(tmp_path: Path):
    config = _config(tmp_path)
    env = check_gaussian_environment(config, "nerfstudio_splatfacto")
    assert env["backend"] == "nerfstudio_splatfacto"
    assert env["python_exists"] is False
    assert env["ready"] is False


def test_splatfacto_dataset_manifest_without_colmap_rerun_or_source_modification(tmp_path: Path):
    config = _config(tmp_path)
    source_image = tmp_path / "images" / "frame_001.jpg"
    before = source_image.read_bytes()
    result = prepare_splatfacto_dataset("unit", "selected", config)
    manifest_path = Path(result["dataset_dir"]) / "dataset_manifest.json"
    transforms_path = Path(result["dataset_dir"]) / "transforms.json"
    assert manifest_path.exists()
    assert transforms_path.exists()
    assert result["reran_colmap"] is False
    assert result["modified_source_images"] is False
    assert source_image.read_bytes() == before
    transforms = json.loads(transforms_path.read_text(encoding="utf-8"))
    assert len(transforms["frames"]) == 2


def test_splatfacto_command_construction_for_train_render_export(tmp_path: Path):
    config = _config(tmp_path)
    prepared = prepare_splatfacto_dataset("unit", "selected", config)
    smoke = build_splatfacto_train_command(config, prepared, "smoke")
    medium = build_splatfacto_train_command(config, prepared, "medium")
    assert "splatfacto" in smoke
    assert "--max-num-iterations" in smoke
    assert "123" in smoke
    assert "--viewer.quit-on-train-completion" in smoke
    assert "--load-3D-points" in smoke
    assert "False" in smoke
    assert "456" in medium
    render = build_splatfacto_render_command(config, Path("config.yml"), Path("preview.mp4"))
    export = build_splatfacto_export_command(config, Path("config.yml"), Path("export"))
    assert render[1] == "dataset"
    assert "--split" in render
    assert export[1] == "gaussian-splat"


def test_splatfacto_skips_medium_without_smoke_and_reports_vggt_block(tmp_path: Path):
    config = _config(tmp_path)
    result = run_splatfacto_stage("unit", "train-medium", "selected", config)
    assert result["status"] == "skipped"
    assert result["failure_reason"] in {"environment_not_ready", "smoke_training_not_successful"}
    final = write_splatfacto_final_report("unit", config)
    assert final["official_sparse_pipeline"] == "global_4_1_sift"
    assert final["vggt_status"] == "blocked_timeout"
