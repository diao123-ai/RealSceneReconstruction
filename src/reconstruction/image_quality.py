"""OpenCV/Pillow based frame quality filtering."""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import imagehash
except ImportError:  # pragma: no cover
    imagehash = None  # type: ignore[assignment]

from .config import AppConfig
from .utils import copy_file, ensure_dir


def blur_score(image: np.ndarray) -> float:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for blur scoring.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_stats(image: np.ndarray, dark_threshold: int = 15, bright_threshold: int = 245) -> dict[str, float]:
    if cv2 is not None and image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3:
        gray = image.mean(axis=2).astype(np.uint8)
    else:
        gray = image
    total = float(gray.size)
    return {
        "mean_brightness": float(gray.mean()),
        "dark_ratio": float((gray <= dark_threshold).sum() / total),
        "bright_ratio": float((gray >= bright_threshold).sum() / total),
    }


def duplicate_similarity(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    bits = getattr(a, "hash", None)
    if bits is not None:
        max_dist = bits.size
        return 1.0 - float(a - b) / float(max_dist)
    return 0.0


def _read_image(path: Path) -> np.ndarray | None:
    if cv2 is not None:
        return cv2.imread(str(path))
    try:
        return np.array(Image.open(path).convert("RGB"))
    except OSError:
        return None


def _hash(path: Path) -> Any:
    if imagehash is None:
        return None
    with Image.open(path) as img:
        return imagehash.phash(img)


def filter_frames(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    ensure_dir(config.paths.selected_frames_dir)
    for name in ["blur", "dark", "bright", "duplicate", "invalid"]:
        ensure_dir(config.paths.rejected_frames_dir / name)
    rows: list[dict[str, Any]] = []
    recent: deque[tuple[str, Any]] = deque(maxlen=config.quality_filter.duplicate_neighbor_window)
    selected = 0
    rejected_counts = {"blur": 0, "dark": 0, "bright": 0, "duplicate": 0, "invalid": 0}
    frames = sorted(config.paths.frames_dir.glob(f"*.{config.video.image_format}"))
    for path in frames:
        row = _evaluate_frame(path, config, recent)
        rows.append(row)
        if row["selected"]:
            selected += 1
            copy_file(path, config.paths.selected_frames_dir / path.name, dry_run)
            recent.append((path.name, row["_hash"]))
        else:
            reason = row["reject_reason"] or "invalid"
            rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            copy_file(path, config.paths.rejected_frames_dir / reason / path.name, dry_run)
        row.pop("_hash", None)
    report = config.reports_dir / "frame_quality.csv"
    ensure_dir(report.parent)
    with report.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["filename", "selected", "reject_reason", "blur_score", "mean_brightness", "dark_ratio", "bright_ratio", "duplicate_score", "width", "height"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    warning = ""
    if selected < config.quality_filter.minimum_selected_frames:
        warning = f"Selected frames below minimum: {selected} < {config.quality_filter.minimum_selected_frames}"
    return {"status": "dry-run" if dry_run else "ok", "total": len(frames), "selected": selected, "rejected": rejected_counts, "warning": warning}


def _evaluate_frame(path: Path, config: AppConfig, recent: deque[tuple[str, Any]]) -> dict[str, Any]:
    image = _read_image(path)
    if image is None or image.size == 0:
        return _row(path, False, "invalid")
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return _row(path, False, "invalid", width=width, height=height)
    b = blur_score(image) if cv2 is not None else 999999.0
    stats = brightness_stats(image, config.quality_filter.dark_pixel_threshold, config.quality_filter.bright_pixel_threshold)
    h = _hash(path)
    dup_score = max([duplicate_similarity(h, old_hash) for _, old_hash in recent] or [0.0])
    reason = ""
    if b < config.quality_filter.blur_threshold:
        reason = "blur"
    elif stats["mean_brightness"] < config.quality_filter.brightness_min or stats["dark_ratio"] > config.quality_filter.max_dark_ratio:
        reason = "dark"
    elif stats["mean_brightness"] > config.quality_filter.brightness_max or stats["bright_ratio"] > config.quality_filter.max_bright_ratio:
        reason = "bright"
    elif dup_score >= config.quality_filter.duplicate_similarity_threshold:
        reason = "duplicate"
    return _row(path, not reason, reason, b, stats["mean_brightness"], stats["dark_ratio"], stats["bright_ratio"], dup_score, width, height, h)


def _row(path: Path, selected: bool, reason: str, blur: float = 0.0, mean: float = 0.0, dark: float = 0.0, bright: float = 0.0, duplicate: float = 0.0, width: int = 0, height: int = 0, h: Any = None) -> dict[str, Any]:
    return {
        "filename": path.name,
        "selected": selected,
        "reject_reason": reason,
        "blur_score": round(blur, 3),
        "mean_brightness": round(mean, 3),
        "dark_ratio": round(dark, 6),
        "bright_ratio": round(bright, 6),
        "duplicate_score": round(duplicate, 6),
        "width": width,
        "height": height,
        "_hash": h,
    }
