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


def test_cleanup_protects_ignatius_assets_and_selected_model(tmp_path: Path):
    scan_root = Path("temp") / "cleanup_protection_case"
    root = Path.cwd() / scan_root
    protected_files = [
        root / "data" / "ignatius" / "frames" / "frame_000.tmp",
        root / "reconstruction" / "selected" / "ignatius" / "selected_model_txt" / "cameras.txt",
        root / "external_tools" / "colmap_4_1" / "bin" / "scratch.tmp",
        root / "external_tools" / "vggt" / "scratch.tmp",
        root / "external_tools" / "vggt_models" / "model.pt",
    ]
    for path in protected_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("protected", encoding="utf-8")
    config = load_upgrade_config(
        "configs/cleanup.yaml",
        overrides={
            "paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")},
            "cleanup": {"scan_root": str(scan_root), "minimum_file_age_days": 0},
        },
    )

    result = scan_cache(config, "all", apply=True)

    for path in protected_files:
        assert path.exists()
    assert all("protected_project_path" in item["protected_reason"] or item["protected_reason"] == "protected_model_or_export" for item in result["cleanup_result"]["skipped"] if str(root) in item["path"])


def test_cleanup_can_delete_verified_colmap_download_zip(tmp_path: Path):
    scan_root = Path("temp") / "cleanup_download_case"
    root = Path.cwd() / scan_root
    zip_path = root / "external_tools" / "downloads" / "colmap-4.1.0-x64-windows-cuda.zip"
    exe_path = root / "external_tools" / "colmap_4_1" / "bin" / "colmap.exe"
    report_path = root / "outputs" / "reports" / "colmap_4_1_environment.json"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    exe_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(b"verified archive")
    exe_path.write_text("exe", encoding="utf-8")
    report_path.write_text('{"archive_sha256": "abc", "executable_path": "colmap.exe"}', encoding="utf-8")
    config = load_upgrade_config(
        "configs/cleanup.yaml",
        overrides={
            "paths": {"reports_dir": str(tmp_path / "reports"), "logs_dir": str(tmp_path / "logs")},
            "cleanup": {"scan_root": str(scan_root), "minimum_file_age_days": 0},
        },
    )

    dry = scan_cache(config, "download", apply=False)
    assert dry["deletable_items"] == 1
    assert zip_path.exists()
    applied = scan_cache(config, "download", apply=True)

    assert applied["cleanup_result"]["deleted_file_count"] == 1
    assert not zip_path.exists()
    assert exe_path.exists()
