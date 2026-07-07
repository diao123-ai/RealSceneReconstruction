"""Project-internal cache scanner and conservative cleanup."""

from __future__ import annotations

import csv
import os
import subprocess
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .global_config import UpgradeConfig, get_nested
from .utils import PROJECT_ROOT, ensure_parent, write_json


PROTECTED_EXTENSIONS = {".ply", ".obj", ".stl", ".glb", ".spz", ".pt", ".pth", ".ckpt", ".safetensors", ".db", ".bin"}
PROTECTED_MODEL_NAMES = {"cameras.txt", "images.txt", "points3D.txt", "database.db"}
PROTECTED_DIR_NAMES = {
    ".git",
    "data",
    "videos",
    "raw_images",
    "keyframes",
    "masks",
    "legacy",
    "colmap_global",
    "vggt",
    "auto",
    "gaussian",
    "checkpoints",
    "models",
    "weights",
    "sparse",
    "dense",
    "exports",
    "reports",
    ".venv_nerfstudio_win310",
    ".venv_cosysairsim",
    ".venv_sim_assets",
    "third_party",
}
SOURCE_EXTENSIONS = {".py", ".yaml", ".yml", ".json", ".md", ".toml", ".bat", ".ps1"}


@dataclass
class CacheItem:
    path: str
    category: str
    size_bytes: int
    size_mb: float
    last_modified: str
    reason: str
    safe_to_delete: bool
    protected_reason: str
    selected_for_deletion: bool


def scan_cache(config: UpgradeConfig, category: str = "all", apply: bool = False) -> dict[str, Any]:
    root = config.path("cleanup.scan_root", ".").resolve()
    items: list[CacheItem] = []
    tracked = _git_tracked_files(root)
    min_age = float(get_nested(config.raw, "cleanup.minimum_file_age_days", 3))
    max_size = float(get_nested(config.raw, "cleanup.max_single_item_size_mb", 2048))
    now = time.time()
    for path in root.rglob("*"):
        if _skip_walk_path(path):
            continue
        detected = _detect_category(path)
        if not detected:
            continue
        if category != "all" and detected != category:
            continue
        age_limit = float(get_nested(config.raw, "cleanup.log_retention_days", 14)) if detected == "logs" else min_age
        item = _classify(path, detected, root, now, age_limit, max_size, tracked)
        items.append(item)
    reports = _write_scan_reports(config, items)
    result = (
        _apply_cleanup(config, items)
        if apply
        else {
            "dry_run": True,
            "deleted": [],
            "failed": [],
            "skipped": [asdict(i) for i in items if i.selected_for_deletion],
            "actual_released_bytes": 0,
            "deleted_count": 0,
            "deleted_at": "",
        }
    )
    _write_cleanup_result(config, result)
    summary = _summary(items)
    summary.update({"reports": reports, "cleanup_result": result})
    return summary


def _skip_walk_path(path: Path) -> bool:
    parts = set(path.parts)
    return any(part in parts for part in [".git", ".venv_nerfstudio_win310", ".venv_cosysairsim", ".venv_sim_assets"])


def _detect_category(path: Path) -> str | None:
    name = path.name
    lower = name.lower()
    if path.is_dir() and name in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov", ".hypothesis"}:
        return "python"
    if path.is_file() and path.suffix.lower() in {".pyc", ".pyo"}:
        return "python"
    if path.is_dir() and name in {"build", "dist", ".eggs", "pip-wheel-metadata"}:
        return "build"
    if path.is_dir() and name.endswith(".egg-info"):
        return "build"
    if path.is_dir() and name in {".ipynb_checkpoints"}:
        return "editor"
    if path.is_dir() and name in {".vite", ".parcel-cache"}:
        return "frontend"
    if path.is_dir() and lower in {"cache", "tmp", "temp", "staging", "temporary"}:
        return "temp"
    if path.is_file() and (path.suffix.lower() in {".tmp", ".temp", ".bak", ".old"} or lower.endswith("~") or lower in {"thumbs.db", "desktop.ini"}):
        return "temp"
    if path.is_file() and path.suffix.lower() == ".log" and "outputs" in path.parts and "logs" in path.parts:
        return "logs"
    return None


def _classify(path: Path, category: str, root: Path, now: float, min_age: float, max_size: float, tracked: set[str]) -> CacheItem:
    resolved = path.resolve()
    size = _size(path)
    age_days = (now - path.stat().st_mtime) / 86400 if path.exists() else 0
    protected = ""
    if not str(resolved).lower().startswith(str(root).lower()):
        protected = "outside_project"
    elif _is_git_tracked(path, tracked):
        protected = "git_tracked"
    elif path.is_symlink():
        protected = "symlink_not_deleted"
    elif any(part in PROTECTED_DIR_NAMES for part in path.parts):
        protected = "protected_directory"
    elif path.name == ".gitkeep":
        protected = "placeholder_file"
    elif path.name in PROTECTED_MODEL_NAMES or path.suffix.lower() in PROTECTED_EXTENSIONS:
        protected = "protected_model_or_export"
    elif path.suffix.lower() in SOURCE_EXTENSIONS or path.name.lower().startswith("readme"):
        protected = "source_or_config"
    elif path.is_dir() and _dir_contains_protected(path):
        protected = "directory_contains_protected_file"
    elif age_days < min_age:
        protected = "too_new"
    elif size / 1024 / 1024 > max_size:
        protected = "needs_manual_review"
    safe = protected == ""
    return CacheItem(
        path=str(path),
        category=category,
        size_bytes=size,
        size_mb=round(size / 1024 / 1024, 3),
        last_modified=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(path.stat().st_mtime)),
        reason=f"Matched {category} cache whitelist.",
        safe_to_delete=safe,
        protected_reason=protected,
        selected_for_deletion=safe,
    )


def _git_tracked_files(root: Path) -> set[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return set()
    if result.returncode != 0:
        return set()
    tracked: set[str] = set()
    for line in result.stdout.splitlines():
        if line.strip():
            tracked.add(line.replace("/", os.sep).lower())
    return tracked


def _is_git_tracked(path: Path, tracked: set[str]) -> bool:
    if not tracked:
        return False
    try:
        rel = path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return False
    rel_key = str(rel).lower()
    if rel_key in tracked:
        return True
    if path.is_dir():
        prefix = rel_key.rstrip("\\/") + os.sep
        return any(item.startswith(prefix) for item in tracked)
    return False


def _apply_cleanup(config: UpgradeConfig, items: list[CacheItem]) -> dict[str, Any]:
    deleted = []
    failed = []
    skipped = []
    released = 0
    deleted_roots: list[Path] = []
    for item in items:
        path = Path(item.path)
        if not item.selected_for_deletion:
            skipped.append(asdict(item))
            continue
        if _has_deleted_parent(path, deleted_roots):
            row = asdict(item)
            row["protected_reason"] = "covered_by_deleted_parent"
            skipped.append(row)
            continue
        try:
            before = item.size_bytes
            was_dir = path.is_dir()
            if was_dir:
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            deleted.append(asdict(item))
            released += before
            if was_dir:
                deleted_roots.append(path.resolve())
        except OSError as exc:
            row = asdict(item)
            row["error"] = str(exc)
            failed.append(row)
    return {"dry_run": False, "deleted": deleted, "failed": failed, "skipped": skipped, "actual_released_bytes": released, "deleted_count": len(deleted), "deleted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _has_deleted_parent(path: Path, deleted_roots: list[Path]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    for root in deleted_roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _write_scan_reports(config: UpgradeConfig, items: list[CacheItem]) -> dict[str, str]:
    rows = [asdict(item) for item in items]
    json_path = config.reports_dir / "cache_scan.json"
    csv_path = config.reports_dir / "cache_scan.csv"
    md_path = config.reports_dir / "cache_scan.md"
    write_json(json_path, {"summary": _summary(items), "items": rows})
    ensure_parent(csv_path)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CacheItem.__dataclass_fields__.keys()))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| path | category | size_mb | safe | protected_reason |", "| --- | --- | --- | --- | --- |"]
    for item in sorted(items, key=lambda i: i.size_bytes, reverse=True)[:20]:
        lines.append(f"| {item.path} | {item.category} | {item.size_mb} | {item.safe_to_delete} | {item.protected_reason} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def _write_cleanup_result(config: UpgradeConfig, result: dict[str, Any]) -> None:
    write_json(config.reports_dir / "cache_cleanup_result.json", result)
    md = config.reports_dir / "cache_cleanup_result.md"
    md.write_text(
        "\n".join(
            [
                "# Cache Cleanup Result",
                f"dry_run: {result['dry_run']}",
                f"deleted_count: {result['deleted_count']}",
                f"actual_released_bytes: {result['actual_released_bytes']}",
                f"failed_count: {len(result['failed'])}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _summary(items: list[CacheItem]) -> dict[str, Any]:
    selected = [i for i in items if i.selected_for_deletion]
    protected = [i for i in items if not i.safe_to_delete]
    by_category: dict[str, int] = {}
    for item in items:
        by_category[item.category] = by_category.get(item.category, 0) + item.size_bytes
    return {
        "scanned_items": len(items),
        "deletable_items": len(selected),
        "releasable_bytes": sum(i.size_bytes for i in selected),
        "protected_items": len(protected),
        "category_bytes": by_category,
        "largest_20": [asdict(i) for i in sorted(items, key=lambda i: i.size_bytes, reverse=True)[:20]],
    }


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    if path.is_dir():
        for child in path.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    pass
    return total


def _dir_contains_protected(path: Path) -> bool:
    for child in path.rglob("*"):
        if child.name == ".gitkeep":
            return True
        if child.name in PROTECTED_MODEL_NAMES or child.suffix.lower() in PROTECTED_EXTENSIONS:
            return True
        if child.suffix.lower() in SOURCE_EXTENSIONS or child.name.lower().startswith("readme"):
            return True
    return False
