from __future__ import annotations

from pathlib import Path

from reconstruction.cache_cleanup import scan_cache
from reconstruction.gaussian_pipeline import (
    build_train_command,
    check_gaussian_environment,
    prepare_gaussian_dataset,
    run_gaussian_stage,
    split_train_validation,
    write_gaussian_comparison,
)
from reconstruction.global_config import load_upgrade_config


def _write_colmap_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "cameras.txt").write_text("# c\n1 PINHOLE 640 480 500 500 320 240\n", encoding="utf-8")
    (path / "images.txt").write_text("# i\n1 1 0 0 0 0 0 0 1 frame_001.jpg\n\n", encoding="utf-8")
    (path / "points3D.txt").write_text("# p\n1 0 0 3 255 255 255 0.1\n", encoding="utf-8")


def _config(tmp_path: Path):
    keyframes = tmp_path / "keyframes"
    scene_dir = keyframes / "unit"
    scene_dir.mkdir(parents=True)
    for idx in range(1, 5):
        (scene_dir / f"frame_{idx:03d}.jpg").write_bytes(b"fake")
    recon = tmp_path / "reconstruction"
    _write_colmap_model(recon / "colmap_global" / "unit" / "model_txt")
    return load_upgrade_config(
        "configs/gaussian_fast.yaml",
        overrides={
            "paths": {
                "keyframes_dir": str(keyframes),
                "reconstruction_dir": str(recon),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs"),
            },
            "gaussian_3dgs": {"repo_path": str(tmp_path / "missing_repo")},
        },
    )


def test_gaussian_config_and_environment(tmp_path: Path):
    config = _config(tmp_path)
    env = check_gaussian_environment(config, "3dgs")
    assert env["backend"] == "3dgs"
    assert env["ready"] is False


def test_gaussian_prepare_manifest_and_validation_split(tmp_path: Path):
    config = _config(tmp_path)
    result = prepare_gaussian_dataset("unit", "3dgs", "global", config)
    assert result["manifest"]["camera_source"] == "global"
    assert Path(result["run_dir"], "manifest.json").exists()
    train, val = split_train_validation(config.path("paths.keyframes_dir") / "unit", config)
    assert len(train) + len(val) == 4
    assert val


def test_gaussian_train_command_and_missing_backend_result(tmp_path: Path):
    config = _config(tmp_path)
    prepared = prepare_gaussian_dataset("unit", "3dgs", "global", config)
    cmd = build_train_command(config, "3dgs", Path(prepared["run_dir"]), "ckpt.pth")
    assert "--start_checkpoint" in cmd
    result = run_gaussian_stage("unit", "3dgs", "train", "global", config)
    assert result["backend_status"] == "failed" or result["status"] == "failed"


def test_gaussian_comparison_and_viewer_manifest(tmp_path: Path):
    config = _config(tmp_path)
    export = run_gaussian_stage("unit", "3dgs", "export", "global", config)
    assert export["status"] == "ok"
    assert Path(export["viewer_manifest"]).exists()
    comparison = write_gaussian_comparison("unit", config)
    assert Path(comparison["markdown"]).exists()


def test_cleanup_dry_run_and_apply_protects_models(tmp_path: Path):
    scan_root = Path("temp") / "cleanup_test_case"
    root = Path.cwd() / scan_root
    cache = root / "__pycache__"
    model = root / "model"
    cache.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
    (cache / "x.pyc").write_bytes(b"cache")
    (model / "points3D.txt").write_text("protected", encoding="utf-8")
    config = load_upgrade_config(
        "configs/cleanup.yaml",
        overrides={
            "paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")},
            "cleanup": {"scan_root": str(scan_root), "minimum_file_age_days": 0},
        },
    )
    dry = scan_cache(config, "all", apply=False)
    assert dry["deletable_items"] >= 1
    assert (cache / "x.pyc").exists()
    applied = scan_cache(config, "all", apply=True)
    assert applied["cleanup_result"]["deleted_count"] >= 1
    assert (model / "points3D.txt").exists()
