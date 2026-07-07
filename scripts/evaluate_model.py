from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from reconstruction.evaluate_model import evaluate_sparse_model, write_comparison
from reconstruction.global_config import load_upgrade_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate COLMAP sparse model metrics.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mode", choices=["legacy", "global"], required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--config", default="configs/quality.yaml")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    config = load_upgrade_config(args.config)
    metrics = evaluate_sparse_model(args.scene, args.mode, Path(args.model_dir), config)
    print(metrics)
    if args.compare:
        print(write_comparison(args.scene, config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
