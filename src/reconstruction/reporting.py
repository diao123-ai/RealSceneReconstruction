"""JSON and standalone HTML report generation."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Template

from .config import AppConfig
from .environment import check_environment
from .utils import read_json, write_json


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ project }} report</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#1f2937;background:#f8fafc}
main{max-width:1080px;margin:auto;background:white;padding:28px;border:1px solid #d1d5db;border-radius:8px}
h1{margin-top:0} table{border-collapse:collapse;width:100%;margin:16px 0}
th,td{border:1px solid #d1d5db;padding:8px;text-align:left;vertical-align:top}
th{background:#eef2f7}.ok{color:#047857}.warn{color:#b45309}.bad{color:#b91c1c}
code{background:#f3f4f6;padding:2px 4px;border-radius:4px}
</style>
</head>
<body><main>
<h1>{{ project }} - {{ scene }}</h1>
<p>Status: <strong>{{ status }}</strong></p>
<p>Reconstruction mode: <strong>{{ reconstruction_mode }}</strong></p>
<p>Input video: <code>{{ input_video }}</code> {% if video_exists %}<span class="ok">exists</span>{% else %}<span class="warn">not found yet</span>{% endif %}</p>
<h2>Next Step</h2>
<p>Place the phone video at <code>input/videos/scene01.mp4</code>, then run <code>python scripts/run_pipeline.py --config config/scene01.yaml --stage inspect</code>.</p>
<h2>Outputs</h2>
<table>
<tr><th>Available</th><td>Sparse point cloud, dense point cloud, Poisson mesh, cleaned mesh, simplified mesh</td></tr>
<tr><th>Unavailable</th><td>OpenMVS textured mesh</td></tr>
</table>
<h2>Environment</h2>
<table><tr><th>Tool</th><th>Found</th><th>Path</th><th>Version</th><th>Impact</th></tr>
{% for t in tools %}<tr><td>{{ t.name }}</td><td>{{ "yes" if t.found else "no" }}</td><td>{{ t.path }}</td><td>{{ t.version }}</td><td>{{ t.impact }}</td></tr>{% endfor %}
</table>
<h2>Pipeline Metrics</h2>
<table>
{% for k, v in metrics.items() %}<tr><th>{{ k }}</th><td>{{ v }}</td></tr>{% endfor %}
</table>
<h2>Notes</h2>
<ul>{% for note in notes %}<li>{{ note }}</li>{% endfor %}</ul>
</main></body></html>
"""


def generate_report(config: AppConfig, initialization: bool = False) -> dict[str, Any]:
    env = check_environment(config, write_report=True)
    openmvs_tools = [tool for tool in env["tools"] if tool["name"] in {"InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"}]
    openmvs_available = all(tool["found"] for tool in openmvs_tools)
    quality = _quality_counts(config.reports_dir / "frame_quality.csv")
    sparse = read_json(config.reports_dir / "sparse_summary.json", {})
    preview = read_json(config.paths.outputs_dir / "previews" / "model_summary.json", {})
    report = {
        "project": config.project.name,
        "scene": config.project.scene_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "Project initialized" if initialization or not env["video_exists"] else "Pipeline report",
        "input_video": str(config.paths.input_video),
        "video_exists": env["video_exists"],
        "reconstruction_mode": "OpenMVS" if openmvs_available else "COLMAP-only",
        "mesh_method": "openmvs" if openmvs_available else "colmap_poisson",
        "textured_mesh_generated": False,
        "openmvs_available": openmvs_available,
        "available_outputs": ["Sparse point cloud", "Dense point cloud", "Poisson mesh", "Cleaned mesh", "Simplified mesh"],
        "unavailable_outputs": ["OpenMVS textured mesh"] if not openmvs_available else [],
        "environment": env,
        "metrics": {
            "extracted_frames": len(list(config.paths.frames_dir.glob("*.*"))),
            "selected_frames": quality.get("selected", 0),
            "blur_frames": quality.get("blur", 0),
            "dark_frames": quality.get("dark", 0),
            "bright_frames": quality.get("bright", 0),
            "duplicate_frames": quality.get("duplicate", 0),
            "registered_images": sparse.get("registered_images", 0),
            "registration_rate": sparse.get("registration_rate", 0),
            "sparse_points": sparse.get("sparse_points", 0),
            "dense_points": preview.get("dense_pointcloud", {}).get("points", 0) if isinstance(preview, dict) else 0,
        },
        "notes": [
            "Code and project structure have been generated.",
            "No synthetic point cloud, OBJ, or mesh is generated.",
            "Current mode is COLMAP-only when OpenMVS is missing.",
            "OpenMVS is not installed, so automatic textured OBJ output is not generated. This does not block video frame extraction, camera pose recovery, sparse reconstruction, dense point cloud generation, or Poisson triangle mesh validation.",
        ],
    }
    write_json(config.reports_dir / "reconstruction_report.json", report)
    html = Template(HTML_TEMPLATE).render(
        project=report["project"],
        scene=report["scene"],
        status=report["status"],
        reconstruction_mode=report["reconstruction_mode"],
        input_video=report["input_video"],
        video_exists=report["video_exists"],
        tools=env["tools"],
        metrics=report["metrics"],
        notes=report["notes"],
    )
    (config.reports_dir / "reconstruction_report.html").write_text(html, encoding="utf-8")
    return report


def _quality_counts(path: Path) -> dict[str, int]:
    counts = {"selected": 0, "blur": 0, "dark": 0, "bright": 0, "duplicate": 0, "invalid": 0}
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("selected") == "True":
                counts["selected"] += 1
            else:
                reason = row.get("reject_reason") or "invalid"
                counts[reason] = counts.get(reason, 0) + 1
    return counts
