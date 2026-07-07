from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from reconstruction.global_config import load_upgrade_config
from reconstruction.keyframes import select_keyframes


def main() -> int:
    parser = argparse.ArgumentParser(description="Adaptive keyframe selection for video or image-folder input.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--config", default="configs/quality.yaml")
    parser.add_argument("--save-debug-preview", action="store_true")
    args = parser.parse_args()
    config = load_upgrade_config(args.config)
    result = select_keyframes(Path(args.input), args.scene, config, args.save_debug_preview)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
