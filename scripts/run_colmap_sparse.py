from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.config import load_config
from reconstruction.colmap_pipeline import run_sparse


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-dense", action="store_true")
    args = parser.parse_args()
    print(run_sparse(load_config(args.config), dry_run=args.dry_run, force_dense=args.force_dense))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
