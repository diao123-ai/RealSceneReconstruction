from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def fake_predictions(manifest: list[dict[str, object]], run_dir: Path) -> dict[str, object]:
    used = [row for row in manifest if row.get("used")]
    cameras = []
    confidence = []
    for idx, row in enumerate(used):
        width = int(row.get("width") or 640)
        height = int(row.get("height") or 480)
        intrinsics = [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]]
        c2w = np.eye(4)
        c2w[0, 3] = idx * 0.1
        cameras.append({"image_name": row["image_name"], "intrinsics": intrinsics, "camera_to_world": c2w.tolist()})
        confidence.append(0.9)
    points = [{"xyz": [float(i % 10), float(i // 10), 3.0 + float(i % 3) * 0.1], "rgb": [200, 200, 200], "confidence": 0.9} for i in range(max(20, len(cameras) * 5))]
    for folder in ["depth", "confidence", "pointmaps", "preview"]:
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(used):
        stem = Path(str(row["image_name"])).stem
        np.save(run_dir / "depth" / f"{stem}.npy", np.full((4, 4), 3.0 + idx * 0.1, dtype=np.float32))
        np.save(run_dir / "confidence" / f"{stem}.npy", np.full((4, 4), 0.9, dtype=np.float32))
        np.save(run_dir / "pointmaps" / f"{stem}.npy", np.zeros((4, 4, 3), dtype=np.float32))
    return {
        "backend": "fake",
        "coordinate_convention": {
            "pose": "camera_to_world",
            "matrix_order": "row_major",
            "axes": "OpenCV camera coordinates, +X right, +Y down, +Z forward",
            "scale": "relative",
            "image_coordinates": "pixel coordinates with origin at top-left",
        },
        "cameras": cameras,
        "points3D": points,
        "confidence": confidence,
        "valid_depth_ratio": 1.0 if cameras else 0.0,
        "segment_count": 1,
        "segment_alignment_error": "unavailable",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated VGGT worker.")
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request_path = Path(args.request)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    run_dir = Path(request["run_dir"])
    manifest = json.loads(Path(request["manifest_path"]).read_text(encoding="utf-8"))
    backend = request.get("backend", "real")
    if backend == "fake":
        result = fake_predictions(manifest, run_dir)
        (run_dir / "predictions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    checkpoint = request.get("checkpoint_path")
    if not checkpoint:
        print("VGGT checkpoint is missing. Set vggt.checkpoint_path or VGGT_CHECKPOINT.", file=sys.stderr)
        return 3
    repo = Path(str(request.get("repo_path") or ""))
    if not repo.exists():
        print(f"VGGT repo not found: {repo}", file=sys.stderr)
        return 4
    print("Real VGGT inference adapter is configured but not implemented in this bootstrap without the project-specific VGGT API.", file=sys.stderr)
    return 5


if __name__ == "__main__":
    raise SystemExit(main())
