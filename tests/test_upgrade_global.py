from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from reconstruction.evaluate_model import evaluate_sparse_model, write_comparison
from reconstruction.global_config import load_upgrade_config
from reconstruction.keyframes import calculate_blur_score, calculate_exposure, select_keyframes, thumbnail_similarity
from reconstruction.tooling import run_logged_command


def test_upgrade_config_loads_and_resolves_paths():
    config = load_upgrade_config("configs/quality.yaml")
    assert config.path("paths.keyframes_dir").is_absolute()
    assert config.raw["matching"]["strategy"] == "sequential"


def test_blur_score_is_higher_for_textured_image():
    flat = np.full((64, 64), 128, dtype=np.uint8)
    textured = np.zeros((64, 64), dtype=np.uint8)
    textured[::2, :] = 255
    assert calculate_blur_score(textured) > calculate_blur_score(flat)


def test_exposure_stats_detect_dark_and_bright_images():
    dark = np.zeros((10, 10), dtype=np.uint8)
    bright = np.full((10, 10), 255, dtype=np.uint8)
    assert calculate_exposure(dark)["dark_ratio"] == 1.0
    assert calculate_exposure(bright)["bright_ratio"] == 1.0


def test_thumbnail_similarity_detects_duplicate_frames():
    image = np.full((32, 32, 3), 100, dtype=np.uint8)
    changed = np.full((32, 32, 3), 180, dtype=np.uint8)
    assert thumbnail_similarity(image, image.copy()) > thumbnail_similarity(image, changed)


def test_keyframe_selection_writes_reports(tmp_path: Path):
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    for idx, value in enumerate([40, 80, 120, 160]):
        image = np.full((80, 80, 3), value, dtype=np.uint8)
        cv2.line(image, (0, idx * 10 + 5), (79, idx * 10 + 20), (255 - value, 255 - value, 255 - value), 2)
        cv2.imwrite(str(input_dir / f"frame_{idx:03d}.jpg"), image)
    config = load_upgrade_config(
        "configs/fast.yaml",
        overrides={
            "paths": {
                "keyframes_dir": str(tmp_path / "keyframes"),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs"),
            },
            "keyframe_selection": {
                "blur_threshold": 0.0,
                "min_time_gap": 0.0,
                "max_time_gap": 99.0,
                "duplicate_similarity_threshold": 1.1,
            },
        },
    )
    result = select_keyframes(input_dir, "unit", config)
    assert result["selected_keyframes"] >= 1
    assert Path(result["csv_report"]).exists()
    assert Path(result["json_report"]).exists()


def test_logged_command_failure_is_recorded(tmp_path: Path):
    log_file = tmp_path / "failed.log"
    with pytest.raises(RuntimeError):
        run_logged_command(["python", "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)"], log_file)
    text = log_file.read_text(encoding="utf-8")
    assert "returncode: 7" in text
    assert "[stderr]" in text


def test_report_generation_marks_unavailable_metrics(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "images.txt").write_text("# header\n1 1 0 0 0 0 0 1 frame.jpg\n\n", encoding="utf-8")
    config = load_upgrade_config(
        "configs/fast.yaml",
        overrides={"paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")}},
    )
    metrics = evaluate_sparse_model("unit", "global", model, config, {"input_image_count": 2, "timings": {"mapping_time": 1.5}})
    assert metrics["registered_images"] == 1
    assert metrics["number_of_points3D"] == "unavailable"
    assert Path(config.reports_dir / "unit_global_metrics.json").exists()
    comparison = write_comparison("unit", config)
    assert Path(comparison["markdown"]).exists()
