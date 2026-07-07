"""External tool discovery and command logging for the upgraded pipeline."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .global_config import UpgradeConfig, get_nested
from .utils import ensure_parent, write_json


@dataclass(frozen=True)
class LoggedCommand:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    started_at: str
    ended_at: str
    elapsed_seconds: float
    log_file: Path

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def resolve_tool(config: UpgradeConfig, config_key: str, env_var: str, executable: str) -> str | None:
    """Resolve an external executable from YAML, environment, then PATH."""

    configured = get_nested(config.raw, config_key)
    if configured and configured != "auto":
        path = Path(str(configured))
        if path.exists():
            return str(path)
        found = shutil.which(str(configured))
        if found:
            return found
    from_env = os.environ.get(env_var)
    if from_env:
        path = Path(from_env)
        if path.exists():
            return str(path)
        found = shutil.which(from_env)
        if found:
            return found
    return shutil.which(executable)


def resolve_openmvs_program(config: UpgradeConfig, name: str) -> str | None:
    bin_dir = get_nested(config.raw, "openmvs.openmvs_bin_dir") or get_nested(config.raw, "paths.openmvs_bin_dir")
    exe = f"{name}.exe" if sys.platform.startswith("win") else name
    if bin_dir and bin_dir != "auto":
        candidate = Path(str(bin_dir)) / exe
        if candidate.exists():
            return str(candidate)
    env_dir = os.environ.get("OPENMVS_BIN_DIR")
    if env_dir:
        candidate = Path(env_dir) / exe
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or shutil.which(exe)


def command_version(command: Sequence[str], timeout: int = 15) -> str:
    try:
        proc = subprocess.run(list(command), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()
    return next((line.strip() for line in lines if line.strip()), "")


def run_logged_command(command: Sequence[str | Path], log_file: Path, cwd: Path | None = None, check: bool = True) -> LoggedCommand:
    """Run a command without shell=True and write stdout/stderr plus timing."""

    cmd = [str(part) for part in command]
    started_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    ended_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    result = LoggedCommand(cmd, proc.returncode, proc.stdout, proc.stderr, started_wall, ended_wall, elapsed, log_file)
    ensure_parent(log_file)
    log_file.write_text(
        "\n".join(
            [
                f"started_at: {result.started_at}",
                f"ended_at: {result.ended_at}",
                f"elapsed_seconds: {result.elapsed_seconds:.3f}",
                f"cwd: {cwd or Path.cwd()}",
                f"command: {' '.join(result.command)}",
                f"returncode: {result.returncode}",
                "",
                "[stdout]",
                result.stdout,
                "",
                "[stderr]",
                result.stderr,
            ]
        ),
        encoding="utf-8",
    )
    if check and not result.ok:
        raise RuntimeError(f"Command failed with code {result.returncode}. See log: {log_file}")
    return result


def check_upgrade_environment(config: UpgradeConfig) -> dict[str, object]:
    """Check Python packages and configured external reconstruction tools."""

    ffmpeg = resolve_tool(config, "paths.ffmpeg_path", "FFMPEG_PATH", "ffmpeg")
    colmap = resolve_tool(config, "paths.colmap_path", "COLMAP_PATH", "colmap")
    openmvs_names = ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"]
    packages = {}
    for module in ["cv2", "numpy", "yaml"]:
        spec = importlib.util.find_spec(module)
        packages[module] = {"found": spec is not None}
    tools = {
        "python": {"found": True, "path": sys.executable, "version": sys.version.split()[0]},
        "ffmpeg": {"found": bool(ffmpeg), "path": ffmpeg or "", "version": command_version([ffmpeg, "-version"]) if ffmpeg else ""},
        "colmap": {"found": bool(colmap), "path": colmap or "", "version": command_version([colmap, "help"]) if colmap else ""},
        "openmvs": {name: {"found": bool(path := resolve_openmvs_program(config, name)), "path": path or ""} for name in openmvs_names},
        "python_packages": packages,
    }
    write_json(config.reports_dir / "environment_global.json", tools)
    return tools


def get_colmap_commands(colmap: str) -> set[str]:
    output = command_version([colmap, "help"], timeout=30)
    try:
        proc = subprocess.run([colmap, "help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError):
        text = output
    commands: set[str] = set()
    in_commands = False
    for line in text.splitlines():
        if line.strip() == "Available commands:":
            in_commands = True
            continue
        if in_commands and line.startswith("  "):
            commands.add(line.strip())
    return commands
