from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.gaussian_pipeline import write_gaussian_comparison
from reconstruction.global_config import load_upgrade_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Gaussian comparison reports.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--config", default="configs/gaussian_fast.yaml")
    args = parser.parse_args()
    print(write_gaussian_comparison(args.scene, load_upgrade_config(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
