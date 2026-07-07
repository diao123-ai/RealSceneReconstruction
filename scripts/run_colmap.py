from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from reconstruction.colmap_global import run_colmap_mode
from reconstruction.global_config import load_upgrade_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated legacy/global COLMAP sparse reconstruction.")
    parser.add_argument("--mode", choices=["legacy", "global"], required=True)
    parser.add_argument("--input", required=True, help="Image directory for COLMAP.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--config", default="configs/quality.yaml")
    args = parser.parse_args()
    config = load_upgrade_config(args.config)
    result = run_colmap_mode(args.mode, Path(args.input), args.scene, config)
    print(result)
    return 0 if result.get("status") != "skipped" else 2


if __name__ == "__main__":
    raise SystemExit(main())
