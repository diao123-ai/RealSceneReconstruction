from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run official VGGT demo_colmap.py with a local checkpoint.")
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--metrics-path", default="")
    parser.add_argument("demo_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(args.repo_path).resolve()
    checkpoint = Path(args.checkpoint_path).resolve()
    scene_dir = Path(args.scene_dir).resolve()
    if not (repo / "demo_colmap.py").exists():
        raise FileNotFoundError(f"demo_colmap.py not found under {repo}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not (scene_dir / "images").exists():
        raise FileNotFoundError(f"scene images directory not found: {scene_dir / 'images'}")

    original_loader = torch.hub.load_state_dict_from_url

    def load_local_checkpoint(url: str, *loader_args, **loader_kwargs):  # noqa: ARG001
        return torch.load(checkpoint, map_location="cpu")

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    torch.hub.load_state_dict_from_url = load_local_checkpoint
    start = time.perf_counter()
    try:
        sys.argv = [str(repo / "demo_colmap.py"), "--scene_dir", str(scene_dir), *args.demo_args]
        runpy.run_path(str(repo / "demo_colmap.py"), run_name="__main__")
    finally:
        torch.hub.load_state_dict_from_url = original_loader
    elapsed = round(time.perf_counter() - start, 3)
    if args.metrics_path:
        import json

        Path(args.metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_path).write_text(
            json.dumps(
                {
                    "scene_dir": str(scene_dir),
                    "checkpoint_path": str(checkpoint),
                    "repo_path": str(repo),
                    "total_time": elapsed,
                    "used_local_checkpoint": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
