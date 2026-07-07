"""Environment and external tool discovery."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import psutil

from .config import AppConfig
from .command_runner import CommandRunner
from .utils import ensure_dir, write_json


@dataclass(frozen=True)
class ToolStatus:
    name: str
    found: bool
    path: str
    version: str
    required: bool
    impact: str


def resolve_executable(configured: str, executable: str) -> str | None:
    if configured and configured != "auto":
        candidate = Path(configured)
        if candidate.exists():
            return str(candidate)
        found = shutil.which(configured)
        return found
    return shutil.which(executable)


def _version(command: list[str]) -> str:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    first = (proc.stdout or proc.stderr).splitlines()
    return first[0].strip() if first else ""


def find_openmvs_program(config: AppConfig, name: str) -> str | None:
    bin_dir = config.tools.openmvs_bin_dir
    exe = f"{name}.exe" if sys.platform.startswith("win") else name
    if bin_dir and bin_dir != "auto":
        candidate = Path(bin_dir) / exe
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or shutil.which(exe)


def check_environment(config: AppConfig, write_report: bool = True) -> dict[str, object]:
    tools: list[ToolStatus] = []
    ffmpeg = resolve_executable(config.tools.ffmpeg, "ffmpeg")
    ffprobe = resolve_executable(config.tools.ffprobe, "ffprobe")
    colmap = resolve_executable(config.tools.colmap, "colmap")
    blender = resolve_executable(config.tools.blender, "blender")
    nvidia = shutil.which("nvidia-smi")
    openmvs_names = ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"]

    tools.append(ToolStatus("Python", True, sys.executable, sys.version.split()[0], True, "Required to run the pipeline."))
    tools.append(ToolStatus("FFmpeg", bool(ffmpeg), ffmpeg or "", _version([ffmpeg, "-version"]) if ffmpeg else "", True, "Frame extraction cannot run without it."))
    tools.append(ToolStatus("ffprobe", bool(ffprobe), ffprobe or "", _version([ffprobe, "-version"]) if ffprobe else "", True, "Video inspection cannot run without it."))
    tools.append(ToolStatus("COLMAP", bool(colmap), colmap or "", _version([colmap, "-h"]) if colmap else "", True, "Sparse and dense reconstruction cannot run without it."))
    for name in openmvs_names:
        path = find_openmvs_program(config, name)
        tools.append(ToolStatus(name, bool(path), path or "", _version([path, "--help"]) if path else "", False, "Textured mesh reconstruction will be skipped or downgraded."))
    tools.append(ToolStatus("Blender", bool(blender), blender or "", _version([blender, "--version"]) if blender else "", False, "Optional visual checks may be unavailable."))
    tools.append(ToolStatus("NVIDIA GPU", bool(nvidia), nvidia or "", _version([nvidia]) if nvidia else "", False, "CPU fallback may be slower."))

    for module in ["cv2", "open3d", "numpy", "yaml", "jinja2", "psutil", "PIL", "imagehash", "tqdm"]:
        ok = importlib.util.find_spec(module) is not None
        version = ""
        if ok:
            try:
                imported = importlib.import_module(module)
                version = str(getattr(imported, "__version__", "installed"))
            except ImportError:
                ok = False
        tools.append(ToolStatus(module, ok, "python package", version, module in {"numpy", "yaml", "jinja2", "psutil"}, "Install with pip if missing."))

    disk = psutil.disk_usage(str(config.root))
    video_exists = config.paths.input_video.exists()
    result: dict[str, object] = {
        "tools": [tool.__dict__ for tool in tools],
        "disk": {"path": str(config.root), "free_gb": round(disk.free / 1024**3, 2), "total_gb": round(disk.total / 1024**3, 2)},
        "input_video": str(config.paths.input_video),
        "video_exists": video_exists,
        "message": "" if video_exists else "No input video detected yet. Environment checks and dry-run can run now; real reconstruction will run after the video is placed.",
    }
    if write_report:
        write_json(config.reports_dir / "environment.json", result)
    return result


def print_environment_table(result: dict[str, object]) -> None:
    print("Tool                 Found Path/Version")
    print("-------------------- ----- ------------------------------------------------")
    for item in result["tools"]:  # type: ignore[index]
        status = "yes" if item["found"] else "no"
        detail = item["path"] or item["version"] or item["impact"]
        print(f"{item['name'][:20]:20} {status:5} {detail}")
    if result.get("message"):
        print(result["message"])
