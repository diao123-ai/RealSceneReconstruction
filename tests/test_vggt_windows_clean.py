from __future__ import annotations

import ast
from pathlib import Path

import yaml


def test_clean_vggt_path_excludes_colmap_dll_entries() -> None:
    config = yaml.safe_load(Path("configs/vggt_windows_clean.yaml").read_text(encoding="utf-8"))
    entries = [entry.replace("\\", "/").lower() for entry in config["vggt_windows_clean"]["minimal_path_entries"]]
    forbidden = [entry.replace("\\", "/").lower() for entry in config["vggt_windows_clean"]["forbidden_path_substrings"]]

    assert entries
    assert all(not any(token in entry for token in forbidden) for entry in entries)


def test_local_vggt_wrapper_uses_local_checkpoint_loader() -> None:
    source = Path("scripts/run_vggt_colmap_local.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "load_state_dict_from_url = load_local_checkpoint" in source
    assert "torch.load(checkpoint" in source
    assert "from_pretrained" not in source
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in ast.walk(tree))


def test_vggt_48_config_reuses_fixed_manifest_and_local_checkpoint() -> None:
    config = yaml.safe_load(Path("configs/ignatius_vggt_48.yaml").read_text(encoding="utf-8"))

    assert config["benchmark"]["image_manifest"] == "outputs/reports/ignatius_vggt_48_manifest.json"
    assert config["vggt_run"]["max_query_pts"] == 2048
    assert config["vggt_run"]["query_frame_num"] == 5
    assert config["vggt_run"]["run_full_262_gate"]["require_ba_success"] is True
