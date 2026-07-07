from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from reconstruction.config import load_config
from reconstruction.mesh_processing import clean_mesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    parser.add_argument("--input")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reference-distance", type=float)
    parser.add_argument("--point-a", nargs=3, type=float)
    parser.add_argument("--point-b", nargs=3, type=float)
    args = parser.parse_args()
    print(clean_mesh(load_config(args.config), Path(args.input) if args.input else None, args.dry_run, args.reference_distance, args.point_a, args.point_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
