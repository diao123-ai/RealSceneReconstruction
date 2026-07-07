"""COLMAP legacy/global orchestration with isolated outputs."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from .colmap_pipeline import find_best_sparse_model
from .global_config import UpgradeConfig, get_nested, save_config_snapshot
from .tooling import get_colmap_commands, resolve_tool, run_logged_command
from .utils import ensure_dir, write_json


def mode_run_dir(config: UpgradeConfig, mode: str, scene: str) -> Path:
    base = config.path("paths.reconstruction_dir")
    name = "legacy" if mode == "legacy" else "colmap_global"
    return base / name / scene


def run_colmap_mode(mode: str, image_path: Path, scene: str, config: UpgradeConfig) -> dict[str, Any]:
    """Run legacy or global sparse COLMAP with mode-specific directories."""

    if mode not in {"legacy", "global"}:
        raise ValueError("mode must be legacy or global")
    colmap = resolve_tool(config, "paths.colmap_path", "COLMAP_PATH", "colmap")
    if not colmap:
        raise RuntimeError("COLMAP was not found. Set paths.colmap_path, COLMAP_PATH, or add colmap to PATH.")
    run_dir = mode_run_dir(config, mode, scene)
    sparse_dir = run_dir / "sparse"
    ensure_dir(sparse_dir)
    ensure_dir(config.logs_dir)
    snapshot = save_config_snapshot(config, run_dir)
    db_path = run_dir / f"{scene}_{mode}.db"
    commands = get_colmap_commands(colmap)
    mapping_command = _select_mapping_command(mode, commands, config)
    if mapping_command.get("status") == "unsupported":
        write_json(config.reports_dir / f"{scene}_{mode}_colmap_status.json", mapping_command)
        return {"status": "skipped", **mapping_command}

    gpu = "1" if bool(get_nested(config.raw, "colmap.use_gpu", True)) else "0"
    feature_backend = get_nested(config.raw, "colmap.feature_backend", "sift")
    if feature_backend != "sift":
        raise RuntimeError("Only feature_backend: sift is executable in this stage. ALIKED/LightGlue is reserved for future hloc integration.")
    feature_cmd = [
        colmap,
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(image_path),
        "--ImageReader.camera_model",
        str(get_nested(config.raw, "colmap.camera_model", "OPENCV")),
        "--ImageReader.single_camera",
        "1" if bool(get_nested(config.raw, "colmap.single_camera", True)) else "0",
        "--FeatureExtraction.type",
        "SIFT",
        "--FeatureExtraction.use_gpu",
        gpu,
        "--SiftExtraction.max_num_features",
        str(get_nested(config.raw, "colmap.max_num_features", 8192)),
    ]
    matcher_cmd = _build_matcher_command(colmap, db_path, config, commands, gpu)
    mapper_cmd = [
        colmap,
        mapping_command["command"],
        "--database_path",
        str(db_path),
        "--image_path",
        str(image_path),
        "--output_path",
        str(sparse_dir),
    ]
    timings: dict[str, float] = {}
    for step, cmd in [("feature_extraction", feature_cmd), ("matching", matcher_cmd), ("mapping", mapper_cmd)]:
        started = time.perf_counter()
        run_logged_command(cmd, config.logs_dir / f"{scene}_{mode}_{step}.log", check=True)
        timings[f"{step}_time"] = round(time.perf_counter() - started, 3)
    best_model = find_best_sparse_model(sparse_dir)
    converted_dir = run_dir / "model_txt"
    if best_model:
        ensure_dir(converted_dir)
        run_logged_command(
            [colmap, "model_converter", "--input_path", str(best_model), "--output_path", str(converted_dir), "--output_type", "TXT"],
            config.logs_dir / f"{scene}_{mode}_model_converter.log",
            check=True,
        )
        run_logged_command([colmap, "model_analyzer", "--path", str(best_model)], config.logs_dir / f"{scene}_{mode}_model_analyzer.log", check=False)
    result = {
        "status": "ok",
        "mode": mode,
        "database_path": str(db_path),
        "image_path": str(image_path),
        "sparse_path": str(sparse_dir),
        "best_model_path": str(best_model) if best_model else "",
        "converted_model_path": str(converted_dir),
        "log_path": str(config.logs_dir),
        "configuration_snapshot": str(snapshot),
        "mapping": mapping_command,
        "timings": timings,
        "input_image_count": len([p for p in image_path.iterdir() if p.is_file()]),
    }
    write_json(config.reports_dir / f"{scene}_{mode}_colmap_status.json", result)
    return result


def _select_mapping_command(mode: str, commands: set[str], config: UpgradeConfig) -> dict[str, Any]:
    if mode == "legacy":
        return {"command": "mapper", "requested": "legacy mapper", "fallback": False, "note": "Legacy mode preserves the existing incremental mapper behavior."}
    for candidate in ["global_mapper", "hierarchical_mapper"]:
        if candidate in commands and candidate == "global_mapper":
            return {"command": candidate, "requested": "global mapper", "fallback": False}
    if bool(get_nested(config.raw, "mapping.allow_incremental_fallback", False)):
        return {
            "command": "mapper",
            "requested": "global mapper",
            "fallback": True,
            "reason": "This COLMAP build does not expose global_mapper; configured fallback uses incremental mapper.",
        }
    return {
        "status": "unsupported",
        "requested": "global mapper",
        "fallback": False,
        "reason": "This COLMAP build does not expose global_mapper and mapping.allow_incremental_fallback is false.",
    }


def _build_matcher_command(colmap: str, db_path: Path, config: UpgradeConfig, commands: set[str], gpu: str) -> list[str]:
    strategy = str(get_nested(config.raw, "matching.strategy", "sequential"))
    command_name = f"{strategy}_matcher"
    if command_name not in commands:
        raise RuntimeError(f"COLMAP command is not available in this build: {command_name}")
    cmd = [colmap, command_name, "--database_path", str(db_path), "--FeatureMatching.type", "SIFT", "--FeatureMatching.use_gpu", gpu]
    if strategy == "sequential":
        loop_detection = bool(get_nested(config.raw, "matching.loop_detection", False))
        vocab_tree = get_nested(config.raw, "matching.vocab_tree_path")
        cmd += [
            "--SequentialMatching.overlap",
            str(get_nested(config.raw, "matching.sequential_overlap", 10)),
            "--SequentialMatching.loop_detection",
            "1" if loop_detection else "0",
        ]
        if loop_detection and vocab_tree:
            cmd += ["--SequentialMatching.vocab_tree_path", str(vocab_tree)]
    return cmd
