from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from reconstruction.auto_mode import quality_reasons, score_metrics
from reconstruction.geometry import camera_to_world_to_colmap, known_distance_scale, project_point, rotation_matrix_to_quaternion_wxyz, umeyama_similarity
from reconstruction.global_config import load_upgrade_config
from reconstruction.vggt_pipeline import VGGTReconstructor, natural_sort_key, run_vggt_pipeline, write_vggt_comparison


def _write_images(path: Path, names: list[str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(names):
        image = np.full((48, 64, 3), 30 + idx * 30, dtype=np.uint8)
        cv2.putText(image, str(idx), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(path / name), image)


def test_natural_sort_orders_frame_numbers():
    names = [Path("frame_10.jpg"), Path("frame_2.jpg"), Path("frame_1.jpg")]
    assert [p.name for p in sorted(names, key=natural_sort_key)] == ["frame_1.jpg", "frame_2.jpg", "frame_10.jpg"]


def test_vggt_config_and_python_resolution(tmp_path: Path):
    config = load_upgrade_config("configs/vggt.yaml", overrides={"paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")}})
    assert config.raw["vggt"]["execution_mode"] == "subprocess"
    recon = VGGTReconstructor(config, "unit", tmp_path)
    env = recon.check_environment()
    assert env["backend"] == "real"
    assert env["ready"] is False
    assert "checkpoint" in env["message"].lower()


def test_image_manifest_uses_stable_mapping(tmp_path: Path):
    image_dir = tmp_path / "images"
    _write_images(image_dir, ["frame_10.jpg", "frame_2.jpg", "frame_1.jpg"])
    config = load_upgrade_config("configs/vggt.yaml", overrides={"paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")}})
    manifest = VGGTReconstructor(config, "unit", image_dir, tmp_path / "run").prepare_images()
    assert [row["image_name"] for row in manifest] == ["frame_1.jpg", "frame_2.jpg", "frame_10.jpg"]
    assert all(row["used"] for row in manifest)


def test_camera_conversion_identity_and_translation():
    c2w = np.eye(4)
    c2w[:3, 3] = [1.0, 2.0, 3.0]
    rotation, translation = camera_to_world_to_colmap(c2w)
    assert np.allclose(rotation, np.eye(3))
    assert np.allclose(translation, [-1.0, -2.0, -3.0])
    quat = rotation_matrix_to_quaternion_wxyz(rotation)
    assert np.allclose(quat, [1.0, 0.0, 0.0, 0.0])


def test_projection_result():
    intrinsics = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    uv = project_point(np.array([1.0, 1.0, 2.0]), np.eye(3), np.zeros(3), intrinsics)
    assert np.allclose(uv, [100.0, 90.0])


def test_umeyama_similarity_recovers_translation_and_scale():
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    target = 2.0 * source + np.array([1.0, -1.0, 0.5])
    result = umeyama_similarity(source, target)
    assert result["residual"] < 1e-9
    assert abs(float(result["scale"]) - 2.0) < 1e-9
    assert np.allclose(result["translation"], [1.0, -1.0, 0.5])


def test_known_distance_scale():
    assert known_distance_scale(np.array([0, 0, 0]), np.array([0, 2, 0]), 10.0) == 5.0


def test_fake_vggt_exports_colmap_text_and_metrics(tmp_path: Path):
    image_dir = tmp_path / "images"
    _write_images(image_dir, ["frame_1.jpg", "frame_2.jpg"])
    config = load_upgrade_config(
        "configs/vggt.yaml",
        overrides={
            "paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs"), "reconstruction_dir": str(tmp_path / "reconstruction")},
            "vggt": {"backend": "fake", "python_path": "", "max_images_per_batch": 8},
            "colmap_refinement": {"enabled": False},
        },
    )
    result = run_vggt_pipeline("unit", image_dir, config)
    run_dir = Path(result["run_dir"])
    assert (run_dir / "colmap" / "initial" / "cameras.txt").exists()
    assert (run_dir / "colmap" / "initial" / "images.txt").exists()
    assert (run_dir / "colmap" / "initial" / "points3D.txt").exists()
    assert (run_dir / "pointcloud" / "unit_vggt_initial.ply").exists()
    assert any((run_dir / "depth").glob("*.npy"))
    assert (config.reports_dir / "unit_vggt_metrics.json").exists()


def test_auto_quality_gate_and_score(tmp_path: Path):
    config = load_upgrade_config("configs/auto_quality.yaml", overrides={"paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")}})
    low = {"registration_rate": 0.2, "number_of_points3D": 100, "mean_track_length": 1.0, "mean_reprojection_error": 3.0}
    high = {"registration_rate": 0.9, "number_of_points3D": 20000, "mean_track_length": 4.0, "mean_reprojection_error": 0.5}
    assert quality_reasons(low, config)
    assert score_metrics(high, config) > score_metrics(low, config)


def test_vggt_comparison_report(tmp_path: Path):
    config = load_upgrade_config("configs/vggt.yaml", overrides={"paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")}})
    output = write_vggt_comparison("unit", config, {"refinement_success": False, "camera_count": 2})
    assert Path(output["markdown"]).exists()
    assert "VGGT Refined" in Path(output["markdown"]).read_text(encoding="utf-8")
