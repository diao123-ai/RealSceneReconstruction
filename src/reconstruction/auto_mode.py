"""Quality gate and auto-mode selection between global and VGGT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .colmap_global import run_colmap_mode
from .evaluate_model import evaluate_sparse_model
from .global_config import UpgradeConfig, get_nested
from .vggt_pipeline import run_vggt_pipeline
from .utils import read_json, write_json


def quality_reasons(metrics: dict[str, Any], config: UpgradeConfig) -> list[str]:
    """Return human-readable reasons why global quality is insufficient."""

    thresholds = config.raw.get("auto_mode", {})
    reasons: list[str] = []
    checks = [
        ("registration_rate", "min_registration_rate", lambda value, limit: value < limit, "registration rate below threshold"),
        ("mean_reprojection_error", "max_mean_reprojection_error", lambda value, limit: value > limit, "mean reprojection error above threshold"),
        ("number_of_points3D", "min_points3D", lambda value, limit: value < limit, "3D point count below threshold"),
        ("mean_track_length", "min_mean_track_length", lambda value, limit: value < limit, "mean track length below threshold"),
    ]
    for metric_key, threshold_key, predicate, message in checks:
        value = metrics.get(metric_key)
        limit = thresholds.get(threshold_key)
        if limit is None:
            continue
        if not isinstance(value, (int, float)):
            reasons.append(f"{metric_key} unavailable")
        elif predicate(value, limit):
            reasons.append(f"{message}: {value} vs {limit}")
    return reasons


def score_metrics(metrics: dict[str, Any], config: UpgradeConfig) -> float:
    weights = get_nested(config.raw, "auto_mode.score_weights", {}) or {}
    score = 0.0
    score += float(metrics.get("registration_rate", 0) or 0) * float(weights.get("registration_rate", 50))
    score += min(float(metrics.get("number_of_points3D", 0) or 0) / 10000.0, 2.0) * float(weights.get("points3D", 15))
    score += min(float(metrics.get("mean_track_length", 0) or 0) / 5.0, 1.5) * float(weights.get("track_length", 20))
    reproj = metrics.get("mean_reprojection_error")
    if isinstance(reproj, (int, float)):
        score += max(0.0, 1.0 - float(reproj) / 5.0) * float(weights.get("reprojection_error", 15))
    return round(score, 6)


def run_auto_mode(scene: str, image_dir: Path, config: UpgradeConfig) -> dict[str, Any]:
    """Run global first, then VGGT only when quality gates require fallback."""

    report: dict[str, Any] = {"scene": scene, "global": {}, "vggt": {}, "selected_model": "", "reasons": []}
    try:
        global_status = run_colmap_mode("global", image_dir, scene, config)
        report["global"] = global_status
        model = Path(str(global_status.get("converted_model_path") or global_status.get("best_model_path") or ""))
        global_metrics = evaluate_sparse_model(scene, "global", model, config, global_status) if model.exists() else {}
        report["global_metrics"] = global_metrics
        reasons = quality_reasons(global_metrics, config)
    except Exception as exc:  # noqa: BLE001 - auto mode must preserve failure reason.
        report["global_error"] = str(exc)
        reasons = ["global command failed"]
    should_run_vggt = bool(reasons) and (
        bool(get_nested(config.raw, "auto_mode.run_vggt_on_global_failure", True))
        or bool(get_nested(config.raw, "auto_mode.run_vggt_on_low_quality", True))
    )
    report["reasons"] = reasons
    if not should_run_vggt:
        report["selected_model"] = "global"
        report["selection_reason"] = "Global quality gates passed; VGGT was not run."
        write_json(config.reports_dir / f"{scene}_auto_selection.json", report)
        return report
    try:
        vggt = run_vggt_pipeline(scene, image_dir, config)
        report["vggt"] = vggt
        global_score = score_metrics(report.get("global_metrics", {}), config)
        vggt_score = score_metrics(vggt.get("metrics", {}), config)
        report["scores"] = {"global": global_score, "vggt": vggt_score}
        report["selected_model"] = "vggt" if vggt_score > global_score else "global"
        report["selection_reason"] = "Selected by weighted quality score after VGGT fallback."
    except Exception as exc:  # noqa: BLE001
        report["vggt_error"] = str(exc)
        report["selected_model"] = "global" if report.get("global") else "none"
        report["selection_reason"] = "VGGT failed; global result was preserved if available."
    write_json(config.reports_dir / f"{scene}_auto_selection.json", report)
    return report
