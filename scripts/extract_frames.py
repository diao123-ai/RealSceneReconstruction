from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.config import load_config
from reconstruction.video_processing import extract_frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(extract_frames(load_config(args.config), dry_run=args.dry_run, force=args.force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
