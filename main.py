from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    parser = argparse.ArgumentParser(description="RealSceneReconstruction legacy/global/VGGT/Gaussian entrypoint.")
    parser.add_argument("--mode", choices=["legacy", "global", "vggt", "auto", "gaussian", "openmvs", "benchmark", "incremental_4_1", "global_4_1_sift"], default="global")
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "keyframes",
            "sparse",
            "preview",
            "compare",
            "env",
            "prepare",
            "train",
            "check-selected",
            "train-smoke",
            "train-medium",
            "interface",
            "dense",
            "mesh",
            "refine",
            "texture",
            "full",
            "render",
            "export",
            "final-report",
            "compare-gaussian",
            "cleanup-cache",
            "inventory-real-scenes",
            "evaluate",
        ],
        default="all",
    )
    parser.add_argument("--input", help="Video file or image directory.")
    parser.add_argument("--scene", required=False, default="scene01")
    parser.add_argument("--config", default="configs/quality.yaml")
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--save-debug-preview", action="store_true")
    parser.add_argument("--gaussian-backend", choices=["3dgs", "2dgs", "nerfstudio_splatfacto"], default=None)
    parser.add_argument("--camera-source", choices=["auto", "global", "vggt", "selected"], default="auto")
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--category", choices=["all", "python", "logs", "temp", "build", "editor", "frontend", "download"], default="all")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    from reconstruction.global_config import load_upgrade_config

    config = load_upgrade_config(args.config)
    if args.stage == "cleanup-cache":
        from reconstruction.cache_cleanup import scan_cache

        print(scan_cache(config, args.category, args.apply))
        return 0
    explicit_benchmark = bool(config.raw.get("scene", {}).get("use_explicit_directory") or config.raw.get("benchmark", {}).get("disable_auto_scene_selection"))
    if args.mode == "benchmark" or args.stage == "inventory-real-scenes" or (explicit_benchmark and args.mode in {"legacy", "global", "vggt", "incremental_4_1", "global_4_1_sift"} and args.stage == "sparse"):
        from reconstruction.benchmark import run_benchmark_stage

        input_path = Path(args.input) if args.input else None
        benchmark_stage = args.stage
        if benchmark_stage == "compare":
            benchmark_stage = "evaluate"
        requested_mode = args.mode if args.mode in {"legacy", "global", "vggt", "incremental_4_1", "global_4_1_sift"} else None
        print(run_benchmark_stage(args.scene, benchmark_stage, config, input_path, requested_mode=requested_mode))
        return 0
    if args.stage == "compare-gaussian":
        if args.mode == "openmvs":
            from reconstruction.openmvs_pipeline import run_openmvs_stage

            print(run_openmvs_stage(args.scene, args.stage, args.camera_source, config))
            return 0
        from reconstruction.gaussian_pipeline import write_gaussian_comparison

        print(write_gaussian_comparison(args.scene, config))
        return 0
    if args.stage == "env":
        from reconstruction.tooling import check_upgrade_environment

        env = check_upgrade_environment(config)
        if args.mode in {"vggt", "auto"}:
            from reconstruction.vggt_pipeline import VGGTReconstructor

            image_dir = Path(args.input) if args.input else config.path("paths.keyframes_dir") / args.scene
            env["vggt"] = VGGTReconstructor(config, args.scene, image_dir).check_environment()
        if args.mode == "gaussian":
            from reconstruction.gaussian_pipeline import check_gaussian_environment

            backend = args.gaussian_backend or config.raw.get("gaussian", {}).get("backend", "3dgs")
            env["gaussian"] = check_gaussian_environment(config, backend)
        if args.mode == "openmvs":
            from reconstruction.openmvs_pipeline import check_openmvs_environment

            env["openmvs"] = check_openmvs_environment(config)
        print(env)
        return 0
    if args.stage == "compare":
        from reconstruction.evaluate_model import write_comparison

        print(write_comparison(args.scene, config))
        vggt_metrics = config.reports_dir / f"{args.scene}_vggt_metrics.json"
        if vggt_metrics.exists():
            import json
            from reconstruction.vggt_pipeline import write_vggt_comparison

            print(write_vggt_comparison(args.scene, config, json.loads(vggt_metrics.read_text(encoding="utf-8"))))
        return 0
    if not args.input:
        if args.stage == "preview" and args.mode == "vggt":
            print({"status": "skipped", "reason": "Preview requires an existing VGGT run directory in this bootstrap."})
            return 0
        if args.mode not in {"gaussian", "openmvs"}:
            parser.error("--input is required for keyframes, sparse, and all stages")
    if args.mode == "gaussian":
        from reconstruction.gaussian_pipeline import run_gaussian_stage

        backend = args.gaussian_backend or str(config.raw.get("gaussian", {}).get("backend", "3dgs"))
        print(run_gaussian_stage(args.scene, backend, args.stage if args.stage != "all" else "prepare", args.camera_source, config, args.resume_checkpoint))
        return 0
    if args.mode == "openmvs":
        from reconstruction.openmvs_pipeline import run_openmvs_stage

        print(run_openmvs_stage(args.scene, args.stage if args.stage != "all" else "full", args.camera_source, config))
        return 0
    input_path = Path(args.input)
    if args.mode == "auto":
        from reconstruction.auto_mode import run_auto_mode

        print(run_auto_mode(args.scene, input_path, config))
        return 0
    if args.mode == "vggt":
        if args.stage == "preview":
            print({"status": "skipped", "reason": "Preview is generated during VGGT inference; no standalone renderer is required."})
            return 0
        from reconstruction.vggt_pipeline import run_vggt_pipeline

        print(run_vggt_pipeline(args.scene, input_path, config))
        return 0
    image_dir = input_path
    if args.stage in {"all", "keyframes"} and not args.skip_extraction:
        from reconstruction.keyframes import select_keyframes

        keyframe_result = select_keyframes(input_path, args.scene, config, args.save_debug_preview)
        print(keyframe_result)
        image_dir = Path(str(keyframe_result["keyframes_dir"]))
        if args.stage == "keyframes":
            return 0
    elif args.stage == "keyframes":
        from reconstruction.keyframes import select_keyframes

        keyframe_result = select_keyframes(input_path, args.scene, config, args.save_debug_preview)
        print(keyframe_result)
        return 0
    if args.skip_extraction and args.stage == "all":
        from reconstruction.keyframes import select_keyframes

        keyframe_result = select_keyframes(input_path, args.scene, config, args.save_debug_preview)
        print(keyframe_result)
        image_dir = Path(str(keyframe_result["keyframes_dir"]))
    if args.stage in {"all", "sparse"}:
        from reconstruction.colmap_global import run_colmap_mode
        from reconstruction.evaluate_model import evaluate_sparse_model, write_comparison

        run_status = run_colmap_mode(args.mode, image_dir, args.scene, config)
        print(run_status)
        model_path = Path(str(run_status.get("converted_model_path") or run_status.get("best_model_path") or ""))
        if model_path.exists():
            print(evaluate_sparse_model(args.scene, args.mode, model_path, config, run_status))
        if args.stage == "all":
            print(write_comparison(args.scene, config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
