from __future__ import annotations

import argparse
import sys
from typing import Callable

import _bootstrap  # noqa: F401
from reconstruction.colmap_pipeline import check_colmap_poisson_support, run_dense, run_poisson_fallback, run_sparse
from reconstruction.config import load_config
from reconstruction.environment import check_environment, resolve_executable
from reconstruction.exceptions import ReconstructionError, VideoMissingError
from reconstruction.image_quality import filter_frames
from reconstruction.logger import setup_logger
from reconstruction.mesh_processing import clean_mesh
from reconstruction.openmvs_pipeline import openmvs_status, run_openmvs
from reconstruction.preview import generate_preview
from reconstruction.reporting import generate_report
from reconstruction.utils import write_json
from reconstruction.video_processing import extract_frames, inspect_video


ORDER = ["inspect", "extract", "filter", "sparse", "dense", "mesh", "clean", "preview", "report"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    parser.add_argument("--stage", default="all", choices=ORDER + ["all"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-dense", action="store_true")
    parser.add_argument("--skip-environment-check", action="store_true")
    parser.add_argument("--quick-check", action="store_true")
    args = parser.parse_args()
    overrides = {"runtime": {"dry_run": args.dry_run, "resume": args.resume or True}}
    config = load_config(args.config, overrides=overrides)
    logger = setup_logger("pipeline", config.logs_dir / "pipeline.log")
    stages = ORDER if args.stage == "all" else [args.stage]
    results: dict[str, object] = {}
    try:
        if args.quick_check:
            results["quick_check"] = quick_check(config)
            write_json(config.reports_dir / "pipeline_status.json", results)
            return 0
        if not args.skip_environment_check:
            results["environment"] = check_environment(config)
        if not args.dry_run and not config.paths.input_video.exists() and any(s in stages for s in ["extract", "all"]):
            raise VideoMissingError(f"Input video not found: {config.paths.input_video}. Place the phone video at input/videos/scene01.mp4 or use --dry-run.")
        for stage in stages:
            logger.info("Stage: %s", stage)
            results[stage] = _run_stage(stage, config, args)
        write_json(config.reports_dir / "pipeline_status.json", results)
        return 0
    except VideoMissingError as exc:
        logger.error(str(exc))
        generate_report(config, initialization=True)
        print(str(exc))
        return 2
    except (ReconstructionError, RuntimeError, OSError) as exc:
        logger.error("%s", exc)
        write_json(config.reports_dir / "pipeline_status.json", {"error": str(exc), "partial_results": results})
        print(f"Pipeline failed: {exc}")
        print(f"Logs: {config.logs_dir}")
        return 1


def _run_stage(stage: str, config, args) -> object:
    dry = args.dry_run
    if stage == "inspect":
        return inspect_video(config, dry_run=dry)
    if stage == "extract":
        return extract_frames(config, dry_run=dry, force=args.force)
    if stage == "filter":
        return filter_frames(config, dry_run=dry)
    if stage == "sparse":
        return run_sparse(config, dry_run=dry, force_dense=args.force_dense)
    if stage == "dense":
        return run_dense(config, dry_run=dry)
    if stage == "mesh":
        openmvs = openmvs_status(config)
        if openmvs["available"]:
            result = run_openmvs(config, dry_run=dry)
        else:
            poisson = run_poisson_fallback(config, dry_run=dry)
            cleaned = clean_mesh(config, input_mesh=None, dry_run=dry) if poisson.get("status") in {"ok", "dry-run"} else {"status": "skipped", "reason": poisson.get("reason")}
            report = generate_report(config, initialization=dry or not config.paths.input_video.exists())
            result = {
                "mesh_method": "colmap_poisson",
                "textured_mesh_generated": False,
                "openmvs_available": False,
                "openmvs": openmvs,
                "poisson": poisson,
                "clean": cleaned,
                "report": {"status": report["status"], "path": str(config.reports_dir / "reconstruction_report.html")},
            }
        return result
    if stage == "clean":
        return clean_mesh(config, dry_run=dry)
    if stage == "preview":
        return generate_preview(config, dry_run=dry)
    if stage == "report":
        return generate_report(config, initialization=dry or not config.paths.input_video.exists())
    raise ValueError(stage)


def quick_check(config) -> dict[str, object]:
    env = check_environment(config)
    required = {tool["name"]: tool for tool in env["tools"] if tool["name"] in {"Python", "FFmpeg", "ffprobe", "COLMAP"}}
    missing_required = [name for name, tool in required.items() if not tool["found"]]
    output_dirs = [config.paths.outputs_dir, config.reports_dir, config.logs_dir]
    for path in output_dirs:
        path.mkdir(parents=True, exist_ok=True)
    poisson = check_colmap_poisson_support(config)
    dry_commands = {
        "sparse": run_sparse(config, dry_run=True).get("commands"),
        "dense": run_dense(config, dry_run=True).get("commands"),
        "poisson": run_poisson_fallback(config, dry_run=True).get("command"),
    }
    result = {
        "status": "ok" if not missing_required and poisson["supported"] else "warning",
        "missing_required_tools": missing_required,
        "input_video": str(config.paths.input_video),
        "video_exists": config.paths.input_video.exists(),
        "colmap": required.get("COLMAP", {}),
        "colmap_poisson": poisson,
        "openmvs": openmvs_status(config),
        "outputs_checked": [str(path) for path in output_dirs],
        "dry_run_commands": dry_commands,
        "note": "Quick check does not extract frames, reconstruct, mesh, or run vcpkg.",
    }
    write_json(config.reports_dir / "quick_check.json", result)
    print(f"Quick check: {result['status']}")
    if result["video_exists"]:
        print(f"Input video: {config.paths.input_video}")
    else:
        print(f"Input video not found yet: {config.paths.input_video}")
    print(f"COLMAP poisson_mesher: {'yes' if poisson['supported'] else 'no'}")
    print(f"OpenMVS available: {'yes' if result['openmvs']['available'] else 'no'}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
