from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
from reconstruction.config import load_config


CORE_OPENMVS = [
    "InterfaceCOLMAP.exe",
    "DensifyPointCloud.exe",
    "ReconstructMesh.exe",
    "RefineMesh.exe",
    "TextureMesh.exe",
]


def run_probe(exe: Path, args: list[str], extra_path: Path | None = None) -> dict[str, object]:
    env = os.environ.copy()
    if extra_path is not None:
        env["PATH"] = str(extra_path) + os.pathsep + env.get("PATH", "")
    try:
        proc = subprocess.run([str(exe), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "exit": -1, "message": str(exc), "dll_error": False, "cuda_error": False}
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    dll_error = any(token.lower() in output.lower() for token in ["dll", "dynamic link library", "vcruntime", "msvcp", "side-by-side"])
    cuda_error = "cuda" in output.lower() or "cudart" in output.lower()
    started = any(token.lower() in output.lower() for token in ["usage", "options", "openmvs", "ffmpeg", "ffprobe", "version"])
    return {"ok": (proc.returncode == 0 or started) and not dll_error, "exit": proc.returncode, "message": first_line(output), "dll_error": dll_error, "cuda_error": cuda_error}


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:140]
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    parser.add_argument("--mode", choices=["full", "colmap-only"], default="full")
    args = parser.parse_args()
    config = load_config(args.config)
    rows: list[tuple[str, bool, str, str]] = []
    required_ok = True

    for name, value, probe_args in [
        ("ffmpeg", config.tools.ffmpeg, ["-version"]),
        ("ffprobe", config.tools.ffprobe, ["-version"]),
        ("COLMAP", config.tools.colmap, ["-h"]),
    ]:
        path = Path(value)
        exists = path.exists()
        probe = run_probe(path, probe_args) if exists else {"ok": False, "message": "missing"}
        ok = exists and bool(probe["ok"])
        required_ok = required_ok and ok
        rows.append((name, ok, str(path), str(probe["message"])))

    openmvs_required = args.mode == "full"
    bin_dir = Path(config.tools.openmvs_bin_dir)
    openmvs_ok = bin_dir.exists()
    rows.append(("OpenMVS bin", openmvs_ok, str(bin_dir), "exists" if openmvs_ok else "optional missing"))
    required_ok = required_ok and (openmvs_ok or not openmvs_required)
    for exe_name in CORE_OPENMVS:
        exe = bin_dir / exe_name
        exists = exe.exists()
        probe = run_probe(exe, ["--help"], bin_dir) if exists else {"ok": False, "message": "missing"}
        ok = exists and bool(probe["ok"])
        required_ok = required_ok and (ok or not openmvs_required)
        flags = []
        if probe.get("dll_error"):
            flags.append("DLL error")
        if probe.get("cuda_error"):
            flags.append("CUDA error")
        message = str(probe["message"])
        if flags:
            message = message + " [" + ", ".join(flags) + "]"
        if not ok and not openmvs_required:
            message = "optional missing; COLMAP-only mode will use Poisson fallback"
        rows.append((exe_name, ok, str(exe), message))

    print(f"Mode: {args.mode}")
    print(f"{'Tool':24} {'OK':3} {'Path'}")
    print("-" * 88)
    for name, ok, path, message in rows:
        print(f"{name[:24]:24} {'yes' if ok else 'no ':3} {path}")
        if message:
            print(f"{'':28}{message}")
    return 0 if required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
