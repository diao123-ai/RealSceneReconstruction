"""Video inspection and FFmpeg frame extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .command_runner import CommandRunner
from .config import AppConfig
from .environment import resolve_executable
from .exceptions import ToolMissingError, VideoMissingError
from .utils import ensure_dir, write_json


def inspect_video(config: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    output = config.reports_dir / "video_info.json"
    if not config.paths.input_video.exists():
        data = {"exists": False, "path": str(config.paths.input_video), "message": "Input video not found; dry-run and report generation can continue."}
        write_json(output, data)
        return data
    ffprobe = resolve_executable(config.tools.ffprobe, "ffprobe")
    if not ffprobe:
        raise ToolMissingError("ffprobe was not found. Install FFmpeg or set tools.ffprobe in YAML.")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(config.paths.input_video),
    ]
    runner = CommandRunner(dry_run=dry_run)
    result = runner.run(cmd, log_file=config.logs_dir / "01_inspect_video.log")
    if dry_run:
        data = {"exists": True, "dry_run": True, "command": cmd}
        write_json(output, data)
        return data
    if not result.ok:
        raise RuntimeError(f"ffprobe failed. See {result.log_file}")
    raw = json.loads(result.stdout)
    video_streams = [s for s in raw.get("streams", []) if s.get("codec_type") == "video"]
    stream = video_streams[0] if video_streams else {}
    info = {
        "exists": True,
        "path": str(config.paths.input_video),
        "codec": stream.get("codec_name"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "frame_rate": stream.get("avg_frame_rate"),
        "duration": stream.get("duration") or raw.get("format", {}).get("duration"),
        "total_frames": stream.get("nb_frames"),
        "bit_rate": stream.get("bit_rate") or raw.get("format", {}).get("bit_rate"),
        "rotation": _rotation(stream),
        "video_stream_count": len(video_streams),
        "raw": raw,
    }
    write_json(output, info)
    return info


def _rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags", {})
    if "rotate" in tags:
        return int(tags["rotate"])
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return int(side["rotation"])
    return 0


def build_ffmpeg_extract_command(config: AppConfig, ffmpeg: str) -> list[str]:
    video = config.video
    pattern = config.paths.frames_dir / f"frame_%06d.{video.image_format}"
    vf = f"fps={video.target_fps},scale='min(iw,{video.resize_max_width})':-2"
    cmd = [ffmpeg, "-hide_banner", "-y"]
    if video.start_time:
        cmd += ["-ss", str(video.start_time)]
    if video.end_time is not None:
        cmd += ["-to", str(video.end_time)]
    cmd += ["-i", str(config.paths.input_video), "-vf", vf, "-q:v", str(max(2, int((100 - video.jpeg_quality) / 5) + 2))]
    if video.max_frames:
        cmd += ["-frames:v", str(video.max_frames)]
    cmd.append(str(pattern))
    return cmd


def extract_frames(config: AppConfig, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
    if not config.paths.input_video.exists() and not dry_run:
        raise VideoMissingError(f"Input video not found: {config.paths.input_video}")
    ensure_dir(config.paths.frames_dir)
    existing = sorted(config.paths.frames_dir.glob(f"*.{config.video.image_format}"))
    if existing and config.runtime.resume and not force:
        return {"status": "skipped", "reason": "frames already exist", "count": len(existing)}
    ffmpeg = resolve_executable(config.tools.ffmpeg, "ffmpeg") or "ffmpeg"
    cmd = build_ffmpeg_extract_command(config, ffmpeg)
    runner = CommandRunner(dry_run=dry_run)
    result = runner.run(cmd, log_file=config.logs_dir / "02_extract_frames.log")
    if not dry_run and not result.ok:
        raise RuntimeError(f"FFmpeg frame extraction failed. See {result.log_file}")
    count = len(list(config.paths.frames_dir.glob(f"*.{config.video.image_format}"))) if not dry_run else 0
    return {"status": "dry-run" if dry_run else "ok", "command": cmd, "frames": count}
