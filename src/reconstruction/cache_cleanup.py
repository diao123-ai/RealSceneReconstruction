"""Project-internal cache scanner and conservative cleanup."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .global_config import UpgradeConfig, get_nested
from .utils import PROJECT_ROOT, ensure_parent, write_json


PROTECTED_EXTENSIONS = {".ply", ".obj", ".stl", ".glb", ".spz", ".mvs", ".mtl", ".pt", ".pth", ".ckpt", ".safetensors", ".db", ".bin"}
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
    "openmvs",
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
PROTECTED_RELATIVE_PATHS = {
    "data",
    "reconstruction/selected",
    "reconstruction/openmvs",
    "reconstruction/benchmark/ignatius",
    "outputs/mesh",
    "outputs/gaussian",
    "outputs/renders",
    "external_tools/colmap_4_1",
    "external_tools/vggt",
    "external_tools/vggt_models",
    "outputs/reports",
}
SOURCE_EXTENSIONS = {".py", ".yaml", ".yml", ".json", ".md", ".toml", ".bat", ".ps1"}
DOWNLOAD_SUFFIXES = {".zip", ".tar", ".gz", ".tgz", ".7z"}
PARTIAL_DOWNLOAD_SUFFIXES = {".part", ".download", ".crdownload"}


@dataclass
class CacheItem:
    path: str
    category: str
    size_bytes: int
    size_mb: float
    last_modified: str
    reason: str
    safe_to_delete: bool
    protected: bool
    protected_reason: str
    referenced_by_manifest: bool
    referenced_by_report: bool
    referenced_by_selection: bool
    needs_manual_review: bool
    selected_for_deletion: bool


def scan_cache(config: UpgradeConfig, category: str = "all", apply: bool = False) -> dict[str, Any]:
    root = config.path("cleanup.scan_root", ".").resolve()
    items: list[CacheItem] = []
    tracked = _git_tracked_files(root)
    references = _collect_project_references(config)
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
        item = _classify(path, detected, root, now, age_limit, max_size, tracked, references)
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
    return any(part in parts for part in [".git", ".venv_nerfstudio_win310", ".venv_vggt_win310", ".venv_cosysairsim", ".venv_sim_assets"])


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
    if "external_tools" in path.parts and path.is_file():
        if "downloads" in path.parts and path.suffix.lower() in DOWNLOAD_SUFFIXES:
            return "download"
        if path.suffix.lower() in PARTIAL_DOWNLOAD_SUFFIXES:
            return "download"
    return None


def _classify(path: Path, category: str, root: Path, now: float, min_age: float, max_size: float, tracked: set[str], references: dict[str, set[str]]) -> CacheItem:
    resolved = path.resolve()
    size = _size(path)
    age_days = (now - path.stat().st_mtime) / 86400 if path.exists() else 0
    protected = ""
    ref_key = _norm_ref(resolved)
    referenced_by_manifest = _is_referenced(ref_key, references["manifest"])
    referenced_by_report = _is_referenced(ref_key, references["report"])
    referenced_by_selection = _is_referenced(ref_key, references["selection"])
    if not str(resolved).lower().startswith(str(root).lower()):
        protected = "outside_project"
    elif _is_under_protected_relative_path(resolved, root):
        protected = "protected_project_path"
    elif referenced_by_manifest:
        protected = "referenced_by_manifest"
    elif referenced_by_selection:
        protected = "referenced_by_selection"
    elif referenced_by_report:
        protected = "referenced_by_report"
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
    elif category == "download" and not _verified_download_is_redundant(path, root):
        protected = "download_not_verified_redundant"
    elif age_days < min_age:
        protected = "too_new"
    elif size / 1024 / 1024 > max_size:
        protected = "needs_manual_review"
    safe = protected == ""
    needs_manual_review = protected == "needs_manual_review"
    return CacheItem(
        path=str(path),
        category=category,
        size_bytes=size,
        size_mb=round(size / 1024 / 1024, 3),
        last_modified=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(path.stat().st_mtime)),
        reason=f"Matched {category} cache whitelist.",
        safe_to_delete=safe,
        protected=not safe,
        protected_reason=protected,
        referenced_by_manifest=referenced_by_manifest,
        referenced_by_report=referenced_by_report,
        referenced_by_selection=referenced_by_selection,
        needs_manual_review=needs_manual_review,
        selected_for_deletion=safe,
    )


def _is_under_protected_relative_path(path: Path, root: Path) -> bool:
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    rel_key = rel.as_posix().lower()
    for protected in PROTECTED_RELATIVE_PATHS:
        protected_key = protected.lower()
        if rel_key == protected_key or rel_key.startswith(protected_key.rstrip("/") + "/"):
            return True
    return False


def _verified_download_is_redundant(path: Path, root: Path) -> bool:
    lower_name = path.name.lower()
    if path.suffix.lower() in PARTIAL_DOWNLOAD_SUFFIXES:
        return True
    if lower_name == "colmap-4.1.0-x64-windows-cuda.zip":
        env = root / "outputs" / "reports" / "colmap_4_1_environment.json"
        exe = root / "external_tools" / "colmap_4_1" / "bin" / "colmap.exe"
        if not env.exists() or not exe.exists():
            return False
        try:
            data = json.loads(env.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return bool(data.get("archive_sha256")) and str(data.get("executable_path", "")).lower().endswith("colmap.exe")
    return False


def _collect_project_references(config: UpgradeConfig) -> dict[str, set[str]]:
    root = config.root.resolve()
    refs = {"manifest": set(), "report": set(), "selection": set()}
    reports = config.reports_dir
    manifest_paths = reports.glob("*manifest*.json") if reports.exists() else []
    for path in manifest_paths:
        refs["manifest"].update(_extract_path_refs(path, root))
    selection = root / "reconstruction" / "selected" / "ignatius" / "selection_manifest.json"
    if selection.exists():
        refs["selection"].update(_extract_path_refs(selection, root))
    report_paths = reports.glob("*.json") if reports.exists() else []
    for path in report_paths:
        if "manifest" not in path.name.lower():
            refs["report"].update(_extract_path_refs(path, root))
    return refs


def _extract_path_refs(path: Path, root: Path) -> set[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return set()
    refs: set[str] = set()
    pattern = re_compile_path()
    for match in pattern.findall(text):
        candidate = Path(match)
        if not candidate.is_absolute():
            candidate = root / candidate
        refs.add(_norm_ref(candidate))
    return refs


def re_compile_path():
    import re

    return re.compile(r"[A-Za-z]:\\\\[^\"'\\r\\n,}\\]]+|(?:data|outputs|reconstruction|external_tools)[/\\\\][^\"'\\r\\n,}\\]]+")


def _norm_ref(path: Path) -> str:
    return str(path.resolve()).replace("/", "\\").lower()


def _is_referenced(path_key: str, refs: set[str]) -> bool:
    for ref in refs:
        if path_key == ref or path_key.startswith(ref.rstrip("\\") + "\\") or ref.startswith(path_key.rstrip("\\") + "\\"):
            return True
    return False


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
    deleted_files = 0
    deleted_dirs = 0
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
                deleted_dirs += 1
            elif path.exists():
                path.unlink()
                deleted_files += 1
            deleted.append(asdict(item))
            released += before
            if was_dir:
                deleted_roots.append(path.resolve())
        except OSError as exc:
            row = asdict(item)
            row["error"] = str(exc)
            failed.append(row)
    return {
        "dry_run": False,
        "deleted": deleted,
        "failed": failed,
        "skipped": skipped,
        "actual_released_bytes": released,
        "deleted_count": len(deleted),
        "deleted_file_count": deleted_files,
        "deleted_directory_count": deleted_dirs,
        "deleted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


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
    _write_items_csv(csv_path, rows)
    _write_items_md(md_path, items, limit=20)
    candidates_json = config.reports_dir / "safe_cleanup_candidates.json"
    candidates_csv = config.reports_dir / "safe_cleanup_candidates.csv"
    candidates_md = config.reports_dir / "safe_cleanup_candidates.md"
    write_json(candidates_json, {"summary": _summary(items), "items": rows})
    _write_items_csv(candidates_csv, rows)
    _write_items_md(candidates_md, items, limit=30)
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "candidates_json": str(candidates_json),
        "candidates_csv": str(candidates_csv),
        "candidates_markdown": str(candidates_md),
    }


def _write_items_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CacheItem.__dataclass_fields__.keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_items_md(path: Path, items: list[CacheItem], limit: int) -> None:
    lines = ["| path | category | size_mb | safe | protected | manual_review | protected_reason |", "| --- | --- | ---: | --- | --- | --- | --- |"]
    for item in sorted(items, key=lambda i: i.size_bytes, reverse=True)[:limit]:
        lines.append(f"| {item.path} | {item.category} | {item.size_mb} | {item.safe_to_delete} | {item.protected} | {item.needs_manual_review} | {item.protected_reason} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_cleanup_result(config: UpgradeConfig, result: dict[str, Any]) -> None:
    write_json(config.reports_dir / "cache_cleanup_result.json", result)
    md = config.reports_dir / "cache_cleanup_result.md"
    md.write_text(
        "\n".join(
            [
                "# Cache Cleanup Result",
                f"dry_run: {result['dry_run']}",
                f"deleted_count: {result['deleted_count']}",
                f"deleted_file_count: {result.get('deleted_file_count', 0)}",
                f"deleted_directory_count: {result.get('deleted_directory_count', 0)}",
                f"actual_released_bytes: {result['actual_released_bytes']}",
                f"failed_count: {len(result['failed'])}",
                f"skipped_count: {len(result.get('skipped', []))}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _summary(items: list[CacheItem]) -> dict[str, Any]:
    selected = [i for i in items if i.selected_for_deletion]
    protected = [i for i in items if not i.safe_to_delete]
    manual = [i for i in items if i.needs_manual_review]
    by_category: dict[str, int] = {}
    for item in items:
        by_category[item.category] = by_category.get(item.category, 0) + item.size_bytes
    return {
        "scanned_items": len(items),
        "deletable_items": len(selected),
        "releasable_bytes": sum(i.size_bytes for i in selected),
        "protected_items": len(protected),
        "manual_review_items": len(manual),
        "manual_review_bytes": sum(i.size_bytes for i in manual),
        "category_bytes": by_category,
        "largest_20": [asdict(i) for i in sorted(items, key=lambda i: i.size_bytes, reverse=True)[:20]],
        "largest_manual_review_30": [asdict(i) for i in sorted(manual, key=lambda i: i.size_bytes, reverse=True)[:30]],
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
