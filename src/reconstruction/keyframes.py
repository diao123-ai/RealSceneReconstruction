"""Adaptive keyframe selection for video or image-folder inputs."""

from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .global_config import UpgradeConfig, get_nested
from .tooling import resolve_tool, run_logged_command
from .utils import ensure_dir, ensure_parent, write_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class FrameDecision:
    frame_name: str
    timestamp: float
    blur_score: float
    mean_brightness: float
    dark_ratio: float
    bright_ratio: float
    similarity_score: float
    feature_count: int
    match_count: int
    match_rate: float
    median_displacement: float
    selected: bool
    reject_reason: str


def calculate_blur_score(image: np.ndarray) -> float:
    """Calculate Laplacian variance as a sharpness score."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def calculate_exposure(image: np.ndarray, dark_threshold: int = 15, bright_threshold: int = 245) -> dict[str, float]:
    """Return brightness and under/over-exposure ratios."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    total = float(gray.size)
    return {
        "mean_brightness": float(gray.mean()),
        "dark_ratio": float((gray <= dark_threshold).sum() / total),
        "bright_ratio": float((gray >= bright_threshold).sum() / total),
    }


def thumbnail_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Compare two images using normalized grayscale thumbnail difference."""

    if a is None or b is None:
        return 0.0
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    ga = cv2.resize(ga, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gb = cv2.resize(gb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = np.mean(np.abs(ga - gb)) / 255.0
    return float(max(0.0, min(1.0, 1.0 - diff)))


def orb_motion_stats(current: np.ndarray, previous: np.ndarray | None, ratio: float = 0.75) -> dict[str, float | int]:
    """Estimate view change between two frames using ORB KNN matches."""

    if previous is None:
        return {"feature_count": 0, "match_count": 0, "match_rate": 0.0, "median_displacement": 0.0}
    orb = cv2.ORB_create(nfeatures=2000)
    gray_cur = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY) if current.ndim == 3 else current
    gray_prev = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY) if previous.ndim == 3 else previous
    kp_cur, des_cur = orb.detectAndCompute(gray_cur, None)
    kp_prev, des_prev = orb.detectAndCompute(gray_prev, None)
    feature_count = len(kp_cur or [])
    if des_cur is None or des_prev is None or not kp_cur or not kp_prev:
        return {"feature_count": feature_count, "match_count": 0, "match_rate": 0.0, "median_displacement": 0.0}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = matcher.knnMatch(des_cur, des_prev, k=2)
    good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    displacements = [
        math.hypot(kp_cur[m.queryIdx].pt[0] - kp_prev[m.trainIdx].pt[0], kp_cur[m.queryIdx].pt[1] - kp_prev[m.trainIdx].pt[1])
        for m in good
    ]
    median = float(np.median(displacements)) if displacements else 0.0
    return {
        "feature_count": feature_count,
        "match_count": len(good),
        "match_rate": float(len(good) / max(1, min(len(kp_cur), len(kp_prev)))),
        "median_displacement": median,
    }


def list_image_frames(input_path: Path) -> list[Path]:
    if input_path.is_file():
        raise ValueError("list_image_frames expects a directory input.")
    return sorted(path for path in input_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def extract_candidate_frames(input_video: Path, output_dir: Path, scene: str, config: UpgradeConfig) -> list[Path]:
    """Extract initial candidate frames from a video with FFmpeg."""

    ensure_dir(output_dir)
    ffmpeg = resolve_tool(config, "paths.ffmpeg_path", "FFMPEG_PATH", "ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Set paths.ffmpeg_path, FFMPEG_PATH, or add ffmpeg to PATH.")
    fps = get_nested(config.raw, "frame_extraction.target_fps", 2.0)
    max_width = get_nested(config.raw, "frame_extraction.resize_max_width", 1920)
    image_format = get_nested(config.raw, "frame_extraction.image_format", "jpg")
    pattern = output_dir / f"{scene}_%06d.{image_format}"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        f"fps={fps},scale='min(iw,{max_width})':-2",
        str(pattern),
    ]
    run_logged_command(cmd, config.logs_dir / f"{scene}_extract_frames.log", check=True)
    return list_image_frames(output_dir)


def select_keyframes(input_path: Path, scene: str, config: UpgradeConfig, save_debug_preview: bool = False) -> dict[str, object]:
    """Select keyframes and emit CSV/JSON trace reports."""

    if input_path.is_file():
        candidate_dir = config.path("paths.raw_images_dir", "data/raw_images") / scene
        frames = extract_candidate_frames(input_path, candidate_dir, scene, config)
    else:
        frames = list_image_frames(input_path)
    keyframes_dir = config.path("paths.keyframes_dir") / scene
    ensure_dir(keyframes_dir)
    preview_dir = config.path("paths.debug_preview_dir", "outputs/previews") / f"{scene}_keyframes" if save_debug_preview else None
    if preview_dir:
        ensure_dir(preview_dir)

    settings = config.raw["keyframe_selection"]
    min_gap = float(settings["min_time_gap"])
    max_gap = float(settings["max_time_gap"])
    blur_threshold = float(settings["blur_threshold"])
    min_brightness = float(settings.get("min_mean_brightness", 20.0))
    max_brightness = float(settings.get("max_mean_brightness", 240.0))
    max_dark_ratio = float(settings.get("max_dark_ratio", 0.6))
    max_bright_ratio = float(settings.get("max_bright_ratio", 0.6))
    duplicate_threshold = float(settings.get("duplicate_similarity_threshold", 0.98))
    min_displacement = float(settings.get("min_median_displacement", 2.0))
    max_displacement = float(settings.get("max_median_displacement", 180.0))
    fps = float(get_nested(config.raw, "frame_extraction.target_fps", 1.0) or 1.0)

    rows: list[FrameDecision] = []
    last_selected_image: np.ndarray | None = None
    last_selected_time = -1e9
    selected_count = 0
    for index, frame in enumerate(frames):
        image = cv2.imread(str(frame))
        timestamp = index / fps
        if image is None:
            decision = FrameDecision(frame.name, timestamp, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, False, "invalid_image")
            rows.append(decision)
            continue
        blur = calculate_blur_score(image)
        exposure = calculate_exposure(
            image,
            int(settings.get("dark_pixel_threshold", 15)),
            int(settings.get("bright_pixel_threshold", 245)),
        )
        similarity = thumbnail_similarity(image, last_selected_image)
        motion = orb_motion_stats(image, last_selected_image)
        elapsed = timestamp - last_selected_time
        force_keep = selected_count == 0 or elapsed >= max_gap
        reason = ""
        if elapsed < min_gap and not force_keep:
            reason = "min_time_gap"
        elif blur < blur_threshold and not force_keep:
            reason = "blur"
        elif (exposure["mean_brightness"] < min_brightness or exposure["dark_ratio"] > max_dark_ratio) and not force_keep:
            reason = "under_exposed"
        elif (exposure["mean_brightness"] > max_brightness or exposure["bright_ratio"] > max_bright_ratio) and not force_keep:
            reason = "over_exposed"
        elif similarity >= duplicate_threshold and not force_keep:
            reason = "duplicate"
        elif selected_count > 0 and float(motion["median_displacement"]) < min_displacement and not force_keep:
            reason = "baseline_too_small"
        elif selected_count > 0 and float(motion["median_displacement"]) > max_displacement and not force_keep:
            reason = "overlap_too_small"
        selected = not reason or force_keep
        if force_keep and reason:
            reason = f"force_keep_after_max_time_gap:{reason}"
        decision = FrameDecision(
            frame.name,
            round(timestamp, 6),
            round(blur, 3),
            round(exposure["mean_brightness"], 3),
            round(exposure["dark_ratio"], 6),
            round(exposure["bright_ratio"], 6),
            round(similarity, 6),
            int(motion["feature_count"]),
            int(motion["match_count"]),
            round(float(motion["match_rate"]), 6),
            round(float(motion["median_displacement"]), 3),
            selected,
            "" if selected and not reason.startswith("force_keep") else reason,
        )
        rows.append(decision)
        if selected:
            shutil.copy2(frame, keyframes_dir / frame.name)
            last_selected_image = image
            last_selected_time = timestamp
            selected_count += 1
        if preview_dir:
            _save_preview(image, preview_dir / frame.name, decision)

    csv_path = config.reports_dir / f"{scene}_keyframes.csv"
    json_path = config.reports_dir / f"{scene}_keyframes.json"
    _write_keyframe_csv(csv_path, rows)
    write_json(json_path, [asdict(row) for row in rows])
    return {
        "input_frames": len(frames),
        "selected_keyframes": selected_count,
        "keyframes_dir": str(keyframes_dir),
        "csv_report": str(csv_path),
        "json_report": str(json_path),
    }


def _write_keyframe_csv(path: Path, rows: Iterable[FrameDecision]) -> None:
    ensure_parent(path)
    fieldnames = list(FrameDecision.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _save_preview(image: np.ndarray, path: Path, decision: FrameDecision) -> None:
    thumb = cv2.resize(image, (320, max(1, int(image.shape[0] * 320 / image.shape[1]))), interpolation=cv2.INTER_AREA)
    label = f"{'KEEP' if decision.selected else 'DROP'} blur={decision.blur_score:.1f} sim={decision.similarity_score:.2f} disp={decision.median_displacement:.1f}"
    cv2.putText(thumb, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if decision.selected else (0, 0, 255), 2)
    ensure_parent(path)
    cv2.imwrite(str(path), thumb)
