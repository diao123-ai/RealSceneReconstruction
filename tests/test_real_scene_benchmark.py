from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruction.benchmark import build_benchmark_manifests, inventory_real_scenes, run_benchmark_evaluate, score_pipelines
from reconstruction.global_config import UpgradeConfig


def _config(root: Path) -> UpgradeConfig:
    raw = {
        "paths": {
            "raw_images_dir": "data/raw_images",
            "keyframes_dir": "data/keyframes",
            "debug_preview_dir": "outputs/previews",
            "reconstruction_dir": "reconstruction",
            "reports_dir": "outputs/reports",
            "logs_dir": "outputs/logs",
            "colmap_path": "missing-colmap",
        },
        "scene_discovery": {"min_images": 3},
        "benchmark": {
            "max_images": 3,
            "use_all_images_if_count_below": 3,
            "fallback_subset_size": 2,
            "weights": {
                "registration_rate": 0.3,
                "reprojection_error": 0.2,
                "track_length": 0.1,
                "points3D": 0.1,
                "trajectory_stability": 0.1,
                "total_time": 0.2,
            },
        },
        "vggt": {"repo_path": "third_party/vggt", "checkpoint_path": "", "allow_model_download": False},
    }
    return UpgradeConfig(root / "config.yaml", root, raw)


def _explicit_config(root: Path) -> UpgradeConfig:
    config = _config(root)
    raw = dict(config.raw)
    raw["scene"] = {"name": "ignatius", "image_directory": str(root / "data" / "ignatius" / "frames"), "use_explicit_directory": True, "auto_discovery": False}
    raw["benchmark"] = {**raw["benchmark"], "explicit_image_directory": str(root / "data" / "ignatius" / "frames"), "disable_auto_scene_selection": True}
    return UpgradeConfig(root / "config.yaml", root, raw)


def _write_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 24, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), image)


def _write_colmap_text_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "cameras.txt").write_text("1 OPENCV 24 16 20 20 12 8 0 0 0 0\n", encoding="utf-8")
    (path / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 frame_000.jpg\n"
        "\n"
        "2 1 0 0 0 1 0 0 1 frame_001.jpg\n"
        "\n"
        "3 1 0 0 0 2 0 0 1 frame_002.jpg\n"
        "\n",
        encoding="utf-8",
    )
    (path / "points3D.txt").write_text(
        "1 0 0 3 255 0 0 0.5 1 1 2 1 3 1\n"
        "2 1 0 4 0 255 0 0.7 1 1 2 1 3 1\n",
        encoding="utf-8",
    )


def test_inventory_real_scenes_keeps_ignatius_when_not_explicit(tmp_path: Path) -> None:
    for idx in range(4):
        _write_image(tmp_path / "data" / "selected_frames" / f"frame_{idx:03d}.jpg", 40 + idx)
        _write_image(tmp_path / "data" / "ignatius" / f"frame_{idx:03d}.jpg", 70 + idx)

    result = inventory_real_scenes(_config(tmp_path))

    assert result["status"] == "ok"
    assert any(scene["scene_name"] == "ignatius" for scene in result["scenes"])
    assert (tmp_path / "outputs" / "reports" / "real_scene_inventory.json").exists()


def test_explicit_ignatius_directory_overrides_auto_selection(tmp_path: Path) -> None:
    for idx in range(4):
        _write_image(tmp_path / "data" / "selected_frames" / f"frame_{idx:03d}.jpg", 40 + idx)
        _write_image(tmp_path / "data" / "ignatius" / "frames" / f"frame_{idx:03d}.jpg", 70 + idx)

    result = inventory_real_scenes(_explicit_config(tmp_path))

    assert result["benchmark_scene"] == "ignatius"
    assert result["selected_image_directory"].endswith("data\\ignatius\\frames") or result["selected_image_directory"].endswith("data/ignatius/frames")


def test_build_benchmark_manifests_uses_uniform_subset_for_large_set(tmp_path: Path) -> None:
    for idx in range(5):
        _write_image(tmp_path / "data" / "ignatius" / "frames" / f"frame_{idx:03d}.jpg", 70 + idx)

    result = build_benchmark_manifests("ignatius", _explicit_config(tmp_path))

    assert result["full_image_count"] == 5
    assert result["image_count"] == 2
    assert (tmp_path / "outputs" / "reports" / "ignatius_full_manifest.json").exists()
    assert (tmp_path / "outputs" / "reports" / "ignatius_benchmark_manifest.json").exists()


def test_build_benchmark_manifests_reuses_manifest_when_sha_matches(tmp_path: Path) -> None:
    for idx in range(3):
        _write_image(tmp_path / "data" / "ignatius" / "frames" / f"frame_{idx:03d}.jpg", 70 + idx)
    rows = []
    for image_path in sorted((tmp_path / "data" / "ignatius" / "frames").glob("*.jpg")):
        rows.append(
            {
                "filename": image_path.name,
                "absolute_path": str(image_path),
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "valid": True,
            }
        )
    manifest = tmp_path / "outputs" / "reports" / "ignatius_benchmark_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    config = _explicit_config(tmp_path)
    raw = dict(config.raw)
    raw["benchmark"] = {
        **raw["benchmark"],
        "manifest_path": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "reuse_existing_manifest": True,
    }

    result = build_benchmark_manifests("ignatius", UpgradeConfig(tmp_path / "config.yaml", tmp_path, raw))

    assert result["image_count"] == 3
    assert result["manifest"] == str(manifest)
    assert result["selection_strategy"] == "reused_existing_manifest"


def test_run_benchmark_evaluate_scores_existing_legacy_model(tmp_path: Path) -> None:
    for idx in range(3):
        _write_image(tmp_path / "data" / "selected_frames" / f"frame_{idx:03d}.jpg", 50 + idx)
    _write_colmap_text_model(tmp_path / "reconstruction" / "benchmark" / "real_scene" / "legacy" / "run1" / "model_txt")

    result = run_benchmark_evaluate("real_scene", _config(tmp_path))

    assert result["metrics"]["legacy"]["command_success"] is True
    assert result["metrics"]["global"]["command_success"] is False
    assert result["metrics"]["vggt"]["command_success"] is False
    assert result["benchmark"]["selection_status"] == "provisional_single_valid_pipeline"
    assert result["benchmark"]["provisional_pipeline"] == "legacy"
    assert result["benchmark"]["selected_pipeline"] == ""
    assert (tmp_path / "reconstruction" / "selected" / "real_scene" / "selection_manifest.json").exists()


def test_run_benchmark_evaluate_finds_colmap_4_1_pipeline_models(tmp_path: Path) -> None:
    for idx in range(3):
        _write_image(tmp_path / "data" / "selected_frames" / f"frame_{idx:03d}.jpg", 50 + idx)
    _write_colmap_text_model(tmp_path / "reconstruction" / "benchmark" / "real_scene" / "legacy" / "run1" / "model_txt")
    _write_colmap_text_model(tmp_path / "reconstruction" / "benchmark" / "real_scene" / "global_4_1_sift" / "run1" / "model_txt")

    result = run_benchmark_evaluate("real_scene", _config(tmp_path))

    assert result["metrics"]["global_4_1_sift"]["command_success"] is True
    assert result["benchmark"]["selection_status"] == "final"


def test_score_pipelines_does_not_select_failed_route(tmp_path: Path) -> None:
    result = score_pipelines(
        "real_scene",
        _config(tmp_path),
        {
            "legacy": {"command_success": False, "failure_stage": "model_missing"},
            "global": {"command_success": False, "failure_stage": "backend_unavailable"},
            "vggt": {"command_success": False, "failure_stage": "not_configured"},
        },
    )

    assert result["selected_pipeline"] == ""
    assert result["selected_model_path"] == ""


def test_score_pipelines_applies_selection_hard_gates(tmp_path: Path) -> None:
    result = score_pipelines(
        "real_scene",
        _config(tmp_path),
        {
            "legacy": {
                "command_success": True,
                "registration_rate": 1.0,
                "mean_reprojection_error": 1.0,
                "mean_track_length": 3.0,
                "points3D_count": 100,
                "trajectory_stability": 1.0,
                "total_time": 100.0,
                "abnormal_camera_count": 0,
            },
            "global_4_1_sift": {
                "command_success": True,
                "registration_rate": 0.5,
                "mean_reprojection_error": 2.0,
                "mean_track_length": 5.0,
                "points3D_count": 200,
                "trajectory_stability": 1.0,
                "total_time": 1.0,
                "abnormal_camera_count": 1,
            },
        },
    )

    assert result["selected_pipeline"] == "legacy"
    assert result["scores"]["global_4_1_sift"]["eligible_for_selection"] is False
