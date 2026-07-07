from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.gaussian_pipeline import prepare_gaussian_dataset
from reconstruction.global_config import load_upgrade_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Gaussian training data from a COLMAP camera model.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--backend", choices=["3dgs", "2dgs"], default="3dgs")
    parser.add_argument("--camera-source", choices=["auto", "global", "vggt"], default="auto")
    parser.add_argument("--config", default="configs/gaussian_fast.yaml")
    args = parser.parse_args()
    print(prepare_gaussian_dataset(args.scene, args.backend, args.camera_source, load_upgrade_config(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
