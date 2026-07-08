# RealSceneReconstruction

Windows automation project for reconstructing real outdoor scenes from phone video.

## Legacy And Global Modes

The original pipeline is kept as `legacy` mode. It still lives in `scripts\run_pipeline.py` and `src\reconstruction\colmap_pipeline.py`, and uses the existing sequential COLMAP/OpenMVS-compatible flow.

The upgraded first-stage pipeline is `global` mode:

`video -> initial frames -> adaptive keyframes -> COLMAP SIFT feature extraction -> matching -> global mapper if available, otherwise explicit configured fallback -> sparse model metrics -> legacy/global comparison report`

This first stage does not integrate VGGT, MASt3R, MVSFormer++, 3DGS, or 2DGS. Later sections document the isolated VGGT/auto and Gaussian display branches that were added without replacing the legacy/global flow.

Recommended new directories:

```text
data\videos
data\raw_images
data\keyframes
configs
reconstruction\legacy
reconstruction\colmap_global
outputs\reports
outputs\logs
outputs\pointcloud
outputs\mesh
```

## New Global Entrypoint

Use `main.py` for the upgraded flow. These commands work from PowerShell and CMD:

```powershell
python main.py --stage env --config configs\quality.yaml
python main.py --stage keyframes --input data\videos\tengwangge.mp4 --scene tengwangge --config configs\quality.yaml
python main.py --mode global --stage sparse --input data\keyframes\tengwangge --scene tengwangge --config configs\quality.yaml
```

Use existing images:

```powershell
python main.py --mode global --input data\raw_images\tengwangge --scene tengwangge --config configs\quality.yaml --skip-extraction
```

Run legacy sparse mode through the new wrapper:

```powershell
python main.py --mode legacy --stage sparse --input data\keyframes\tengwangge --scene tengwangge --config configs\legacy.yaml
```

Generate comparison files:

```powershell
python main.py --stage compare --scene tengwangge --config configs\quality.yaml
```

## Configuration

New YAML profiles live in `configs\fast.yaml`, `configs\quality.yaml`, `configs\legacy.yaml`, and `configs\colmap.yaml`.

External tools are resolved in this order:

1. YAML fields such as `paths.ffmpeg_path`, `paths.colmap_path`, and `openmvs.openmvs_bin_dir`.
2. Environment variables `FFMPEG_PATH`, `COLMAP_PATH`, and `OPENMVS_BIN_DIR`.
3. The system `PATH`.

`fast.yaml` selects fewer keyframes and lower SIFT feature counts for preview runs. `quality.yaml` keeps more frames and uses higher feature counts for final sparse reconstruction.

COLMAP matching defaults to `sequential`. Loop detection is configurable with `matching.loop_detection`; keep it disabled unless you also provide a local `matching.vocab_tree_path`, because some COLMAP builds try to download a vocabulary tree when loop detection is enabled.

## Adaptive Keyframes

`scripts\select_keyframes.py` and `main.py --stage keyframes` accept either a video file or an image folder. The selector records:

- Laplacian blur score.
- Mean brightness, dark-pixel ratio, and bright-pixel ratio.
- Thumbnail similarity for duplicate filtering.
- ORB feature count, match count, match rate, and median displacement from the previous selected keyframe.
- `min_time_gap` and `max_time_gap`, including forced retention after long gaps.

Reports are written to:

```text
outputs\reports\<scene>_keyframes.csv
outputs\reports\<scene>_keyframes.json
```

Add `--save-debug-preview` to write annotated thumbnails under `outputs\previews`.

## COLMAP Global Fallback

The wrapper queries `colmap help` and command help from the local COLMAP installation. If `global_mapper` is not available, global mode does not pretend to be a true global SfM run. If `mapping.allow_incremental_fallback: true`, it records a fallback to `mapper` in:

```text
outputs\reports\<scene>_global_colmap_status.json
```

If fallback is disabled, the run stops with a clear unsupported message.

Outputs are isolated:

```text
reconstruction\legacy\<scene>
reconstruction\colmap_global\<scene>
```

Each run stores a configuration snapshot and per-step logs with command, return code, stdout, stderr, and timing.

## Metrics And Reports

`scripts\evaluate_model.py` and `main.py --stage compare` generate:

```text
outputs\reports\<scene>_legacy_metrics.json
outputs\reports\<scene>_global_metrics.json
outputs\reports\<scene>_comparison.md
outputs\reports\<scene>_comparison.csv
```

Unavailable metrics are written as `unavailable`; they are not guessed.

## Real-Scene A/B/C Benchmark

Use `benchmark` mode to compare the same fixed real-scene keyframes across:

- `legacy`: existing COLMAP incremental sparse reconstruction.
- `global`: true global SfM only when `global_mapper` or `glomap` is actually available.
- `vggt`: VGGT initialization plus COLMAP refinement only when the local VGGT repo and checkpoint are configured.

The benchmark inventory excludes smoke-test, pytest, and unit-test folders. Ignatius is not excluded, and explicit image-directory config takes priority over auto discovery. It writes reports without deleting or overwriting existing data:

```powershell
python main.py --stage inventory-real-scenes --scene real_scene --config configs\real_scene_benchmark.yaml
python main.py --mode benchmark --stage sparse --scene real_scene --config configs\real_scene_benchmark.yaml
python main.py --mode benchmark --stage evaluate --scene real_scene --config configs\real_scene_benchmark.yaml
```

By default `configs\real_scene_benchmark.yaml` prepares a fixed keyframe set and evaluates available real outputs. It does not launch long external reconstruction jobs unless `benchmark.execute_reconstruction: true` is set. Missing global or VGGT backends are recorded as failed routes instead of being treated as successful fallback results.

For the Ignatius benchmark, use the explicit config. This config always reads `D:\RealSceneReconstruction\data\ignatius\frames` and does not auto-select `data\frames`:

```powershell
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode benchmark --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode benchmark --stage compare --scene ignatius --config configs\ignatius_benchmark.yaml
```

Single-route commands also use the shared Ignatius manifest when paired with `configs\ignatius_benchmark.yaml`:

```powershell
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode legacy --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode incremental_4_1 --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode global_4_1_sift --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode global --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode vggt --stage sparse --scene ignatius --input "D:\RealSceneReconstruction\data\ignatius\frames" --config configs\ignatius_benchmark.yaml
```

If only one route completes, the report writes `selection_status: provisional_single_valid_pipeline` and does not declare a formal `selected_pipeline`. A final selection is written only after at least two routes complete on the same manifest. Final selection also applies hard gates: registration rate below `0.98`, increased abnormal camera count versus legacy, or reprojection error more than `25%` worse than legacy cannot win by speed alone.

Current Ignatius 262-image benchmark summary:

| Pipeline | Status | Registered | Rate | Points3D | Track length | Reproj. err | Total time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| legacy | ok | 262/262 | 1.0 | 144430 | 5.376341 | 0.642023 | 451.759s |
| incremental_4_1 | ok | 262/262 | 1.0 | 143828 | 5.380503 | 0.640796 | 352.132s |
| global_4_1_sift | ok | 262/262 | 1.0 | 143480 | 5.293616 | 0.584767 | 264.390s |
| global | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| vggt | blocked | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |

`global_4_1_sift` is the selected pipeline for the current Ignatius benchmark. It uses COLMAP 4.1.0 `global_mapper` plus `view_graph_calibrator`, saves about `187.369s` versus the legacy baseline, preserves full registration, and lowers mean reprojection error by about `8.918%`. The legacy `global` route remains marked unavailable when the configured legacy COLMAP does not expose `global_mapper`; it is not emulated by incremental mapping.

The official VGGT repo and checkpoint are configured locally. The original Windows VGGT environment still fails on `import pycolmap`, but the isolated environment at `D:\RealSceneReconstruction.venv_vggt_pycolmap_clean` fixes the import matrix with `pycolmap==4.1.0`, `pyceres==2.6`, and `torch==2.3.1+cu121` under a clean PATH. The first 8-image Ignatius VGGT run did not finish within the 20 minute timeout, so 48-image VGGT, 48-image VGGT+BA, and 262-image VGGT remain gated off. The fixed 8-image and 48-image manifests are kept for reproducibility, and VGGT benchmark metrics are not fabricated.

## Ignatius Splatfacto Pipeline

`global_4_1_sift` is the official sparse mainline for Ignatius. The selected model is read from:

```text
reconstruction\selected\ignatius\selection_manifest.json
reconstruction\selected\ignatius\selected_model_txt
```

Use `configs\splatfacto_global.yaml` to route that selected Global model into Nerfstudio Splatfacto without rerunning COLMAP or modifying the source images:

```powershell
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage check-selected --scene ignatius --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage prepare --scene ignatius --camera-source selected --gaussian-backend nerfstudio_splatfacto --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage train-smoke --scene ignatius --camera-source selected --gaussian-backend nerfstudio_splatfacto --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage train-medium --scene ignatius --camera-source selected --gaussian-backend nerfstudio_splatfacto --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage render --scene ignatius --gaussian-backend nerfstudio_splatfacto --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage export --scene ignatius --gaussian-backend nerfstudio_splatfacto --config configs\splatfacto_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode gaussian --stage final-report --scene ignatius --config configs\splatfacto_global.yaml
```

The Splatfacto adapter writes reports under `outputs\reports`, prepares isolated run directories under `reconstruction\gaussian\ignatius\nerfstudio_splatfacto`, hardlinks the 262 Ignatius images into each Nerfstudio dataset run, and records `reran_colmap: false`. It sets `--load-3D-points False` so Nerfstudio does not prompt to mutate the COLMAP dataset, and `--viewer.quit-on-train-completion True` so smoke/medium training exits cleanly after saving checkpoints.

Current verified Splatfacto status:

- selected Global model check: ok.
- Nerfstudio Splatfacto environment: available with CUDA and `gsplat`.
- dataset preparation: ok, 262 images, 262 registered cameras.
- smoke training: ok, 300 iterations.
- medium training: ok, 3000 iterations.
- render preview: ok via `ns-render dataset`.
- Gaussian PLY export: ok via `ns-export gaussian-splat`.

## Ignatius OpenMVS Mesh Route

`configs\openmvs_global.yaml` routes the same selected `global_4_1_sift` sparse model back into OpenMVS. It does not rerun COLMAP, does not modify `data\ignatius\frames`, and writes each OpenMVS run under an isolated timestamped directory:

```text
reconstruction\openmvs\ignatius\global_4_1_sift\<run_id>
```

Supported commands:

```powershell
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage env --scene ignatius --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage interface --scene ignatius --camera-source selected --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage dense --scene ignatius --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage mesh --scene ignatius --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage refine --scene ignatius --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage texture --scene ignatius --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage full --scene ignatius --camera-source selected --config configs\openmvs_global.yaml
.\.venv_nerfstudio_win310\Scripts\python.exe main.py --mode openmvs --stage compare-gaussian --scene ignatius --config configs\openmvs_global.yaml
```

The current machine does not have the required OpenMVS executables configured in the project, `external_tools`, `OPENMVS_BIN_DIR`, or `PATH`, so OpenMVS execution is reported as `openmvs_not_configured`. Configure official OpenMVS binaries containing `InterfaceCOLMAP.exe`, `DensifyPointCloud.exe`, `ReconstructMesh.exe`, `RefineMesh.exe`, and `TextureMesh.exe`, then set `openmvs.openmvs_bin_dir` in `configs\openmvs_global.yaml`.

The OpenMVS route also generates:

```text
outputs\reports\openmvs_environment.json
outputs\reports\ignatius_global_selected_for_openmvs_check.json
outputs\reports\ignatius_global_openmvs_metrics.json
outputs\reports\ignatius_openmvs_vs_gaussian_visual_comparison.json
outputs\reports\ignatius_final_output_strategy.json
```

Current output strategy: keep both routes. Use OpenMVS textured mesh for crisp model output and 3D-print-oriented workflows once OpenMVS is configured; keep Splatfacto Gaussian for immersive free-viewpoint browsing. Gaussian clarity does not invalidate the selected Global SfM camera model.

Benchmark outputs:

```text
outputs\reports\real_scene_inventory.json
outputs\reports\real_scene_inventory.md
outputs\reports\ignatius_dataset_inventory.json
outputs\reports\ignatius_dataset_inventory.csv
outputs\reports\ignatius_dataset_inventory.md
outputs\reports\ignatius_full_manifest.json
outputs\reports\ignatius_benchmark_manifest.json
outputs\reports\ignatius_benchmark_manifest.csv
outputs\reports\colmap_4_1_environment.json
outputs\reports\colmap_4_1_environment.md
outputs\reports\ignatius_vggt_environment.json
outputs\reports\ignatius_vggt_environment.md
outputs\reports\ignatius_vggt_8_manifest.json
outputs\reports\ignatius_vggt_48_manifest.json
outputs\reports\<scene>_keyframe_manifest.json
outputs\reports\<scene>_keyframe_metrics.csv
outputs\reports\<scene>_benchmark.json
outputs\reports\<scene>_benchmark.csv
outputs\reports\<scene>_benchmark.md
reconstruction\benchmark\<scene>
reconstruction\selected\<scene>\selection_manifest.json
```

## Learned Features Placeholder

`colmap.feature_backend: sift` is the supported executable backend for this stage. A future `aliked_lightglue` backend can be integrated through hloc by exporting features and matches into COLMAP's database, but this repository does not install or invoke large learned-feature models in the current phase.

## VGGT Bootstrap Mode

The second-stage upgrade adds `vggt` and `auto` modes. VGGT is treated as a fast learned initializer, not as a replacement for verified photogrammetry. Without GPS, GCPs, known scale, or control distances, VGGT output is relative scale and must not be described as survey-grade or metric-accurate.

Supported commands:

```powershell
python main.py --mode vggt --stage env --scene tengwangge --config configs\vggt.yaml
python main.py --mode vggt --stage sparse --input data\keyframes\tengwangge --scene tengwangge --config configs\vggt_quality.yaml
python main.py --mode auto --input data\keyframes\tengwangge --scene tengwangge --config configs\auto_quality.yaml
```

The VGGT adapter is isolated in `scripts\vggt_adapter.py`. The main project launches it as a subprocess using:

1. `vggt.python_path` from YAML.
2. `VGGT_PYTHON`.
3. The current Python interpreter.

VGGT repo and checkpoint paths are resolved from `vggt.repo_path`, `vggt.checkpoint_path`, `VGGT_REPO`, and `VGGT_CHECKPOINT`. The default config sets `allow_model_download: false`; missing weights produce a clear error and no fake inference output.

Current bootstrap behavior:

- Builds a stable natural-sorted image manifest at `outputs\reports\<scene>_vggt_image_manifest.json`.
- Checks image dimensions, damaged files, extreme aspect ratios, and large resolution mismatches.
- Runs a subprocess adapter for VGGT.
- Exports VGGT-style predictions to COLMAP text files: `cameras.txt`, `images.txt`, and `points3D.txt`.
- Writes an initial PLY point cloud.
- Optionally invokes COLMAP `bundle_adjuster` when a valid model with observations is available.
- Writes metrics and comparison reports.

Large-scene batching is scaffolded but intentionally conservative. If the number of usable images exceeds `vggt.max_images_per_batch`, the bootstrap stops with a diagnostic instead of merging unrelated coordinate systems. Segment alignment helpers use Umeyama similarity transforms, but full multi-segment VGGT fusion should only be enabled after validating real VGGT shared-frame outputs.

VGGT coordinate convention recorded by the adapter:

- Pose matrix: `camera_to_world`.
- Matrix layout: row-major.
- Camera axes: OpenCV-style, +X right, +Y down, +Z forward.
- Image coordinates: pixel origin at top-left.
- Scale: relative unless `scale_calibration` is explicitly configured.

`auto` mode first runs global COLMAP, evaluates registration rate, reprojection error, 3D point count, and track length, then runs VGGT only when quality gates require fallback. If VGGT fails, the global result is preserved when available. Selection details are written to `outputs\reports\<scene>_auto_selection.json`.

VGGT outputs are isolated under:

```text
reconstruction\vggt\<scene>\<run_id>
outputs\reports\<scene>_vggt_environment.json
outputs\reports\<scene>_vggt_metrics.json
outputs\reports\<scene>_vggt_comparison.md
outputs\reports\<scene>_vggt_comparison.csv
```

Common VGGT issues:

- Missing checkpoint: set `vggt.checkpoint_path` or `VGGT_CHECKPOINT`.
- Missing repo: set `vggt.repo_path` or `VGGT_REPO`.
- CUDA OOM: lower `vggt.max_images_per_batch` or `vggt.resize_long_edge`. The bootstrap records the intended degradation settings but does not retry indefinitely.
- CPU fallback: disabled by default with `allow_cpu_fallback: false`.
- COLMAP BA failure: VGGT camera-only exports may lack reliable 2D observations; the run reports the failure instead of claiming full SfM success.

## Gaussian Display Branch

The third-stage upgrade adds `gaussian` mode for realistic display workflows. It prepares data for 3D Gaussian Splatting and 2D Gaussian Splatting, but it does not auto-install any third-party repository, CUDA extension, or large dependency.

Supported camera sources:

- `--camera-source global`: use `reconstruction\colmap_global\<scene>\model_txt`.
- `--camera-source vggt`: use the latest `reconstruction\vggt\<scene>\<run_id>\colmap\refined` or `initial` model.
- `--camera-source auto`: prefer `outputs\reports\<scene>_auto_selection.json`, then global, then VGGT.

Gaussian configs:

```text
configs\gaussian_fast.yaml
configs\gaussian_quality.yaml
configs\gaussian_2dgs.yaml
configs\gaussian_auto.yaml
```

Environment variables:

```powershell
$env:GAUSSIAN_PYTHON="D:\envs\gaussian\python.exe"
$env:GAUSSIAN_REPO="D:\third_party\gaussian-splatting"
$env:GAUSSIAN_BACKEND="3dgs"
```

Example commands:

```powershell
python main.py --mode gaussian --stage env --scene tengwangge --gaussian-backend 3dgs --config configs\gaussian_fast.yaml
python main.py --mode gaussian --stage prepare --scene tengwangge --camera-source auto --gaussian-backend 3dgs --config configs\gaussian_fast.yaml
python main.py --mode gaussian --stage train --scene tengwangge --camera-source auto --gaussian-backend 3dgs --config configs\gaussian_quality.yaml
python main.py --mode gaussian --stage train --scene tengwangge --camera-source auto --gaussian-backend 2dgs --config configs\gaussian_2dgs.yaml
python main.py --stage compare-gaussian --scene tengwangge --config configs\gaussian_quality.yaml
```

The adapter validates the COLMAP model, writes a Gaussian run manifest, splits train/validation images uniformly, stores command logs, and generates viewer metadata. If `third_party\gaussian-splatting` or `third_party\2d-gaussian-splatting` is missing, the run reports a clear missing-backend status. It does not pretend training succeeded.

Outputs:

```text
reconstruction\gaussian\<scene>\<backend>\<run_id>
outputs\reports\<scene>_3dgs_metrics.json
outputs\reports\<scene>_2dgs_metrics.json
outputs\reports\<scene>_gaussian_comparison.md
outputs\gaussian\<scene>\<backend>\viewer_manifest.json
```

3DGS is generally the standard real-time radiance-field display path. 2DGS keeps a separate backend interface for surface-oriented splats and later mesh extraction, but quality claims must come from actual metrics, not from backend name alone. SPZ export is not generated unless a real backend/tool supports it; standard PLY/checkpoint exports remain the baseline.

Common Gaussian issues:

- Backend repo missing: configure `gaussian_3dgs.repo_path` or `gaussian_2dgs.repo_path`.
- CUDA OOM: lower `gaussian.resolution_scale`; `resource_control` records retry policy, but CPU fallback is disabled by default.
- Resume: pass `--resume-checkpoint` explicitly. Existing checkpoints are not overwritten automatically.
- Relative scale: Gaussian display inherits the scale of the chosen camera model.

## Safe Cache Cleanup

Cache cleanup is project-local and conservative. The default command is dry-run only:

```powershell
python main.py --stage cleanup-cache --config configs\cleanup.yaml
```

Deletion requires explicit `--apply`:

```powershell
python main.py --stage cleanup-cache --category python --config configs\cleanup.yaml --apply
python main.py --stage cleanup-cache --category all --config configs\cleanup.yaml --apply
```

Reports:

```text
outputs\reports\cache_scan.json
outputs\reports\cache_scan.csv
outputs\reports\cache_scan.md
outputs\reports\cache_cleanup_result.json
outputs\reports\cache_cleanup_result.md
```

The cleaner may remove only whitelisted project-internal caches such as `__pycache__`, `.pytest_cache` internals, `.mypy_cache`, `.ruff_cache`, build artifacts, and explicit temporary files. It protects source code, configs, README files, Git metadata, Git-tracked files from `git ls-files`, virtual environments, third-party repositories, `data`, reconstruction outputs, COLMAP databases/models, PLY/OBJ/STL/GLB/SPZ exports, checkpoints, weights, reports, and recent logs. Direct commands such as `git clean -fd`, broad `Remove-Item`, and system cache deletion are intentionally not used.

The current recommended first-stage route is:

`phone video -> FFmpeg -> OpenCV -> COLMAP SfM -> COLMAP MVS -> COLMAP Poisson -> Open3D cleanup -> PLY/HTML report`

This repository currently generates code, configuration, checks, and dry-run behavior. It does not create fake point clouds, fake OBJ files, or fake 3D models.

## Principles

SfM estimates camera poses and a sparse point cloud from overlapping images. MVS densifies that reconstruction into a dense point cloud. Mesh reconstruction converts dense geometry into triangles. In the first verification phase, COLMAP Poisson Mesher produces an untextured triangle mesh and Open3D is used for statistics, cleanup, simplification, and optional scale calibration. OpenMVS texture mapping can be handled later after camera registration and point cloud quality are validated.

## Current Recommended Mode

Use the COLMAP-only route for the first reconstruction validation:

`FFmpeg -> OpenCV -> COLMAP SfM -> COLMAP MVS -> COLMAP Poisson -> Open3D`

This mode verifies that phone-video reconstruction works and can produce sparse point clouds, dense point clouds, and untextured triangle meshes. It does not generate an OpenMVS textured OBJ yet. There is no need to continue compiling OpenMVS, modify CUDA, or modify Visual Studio for this phase.

## Phone Capture Requirements

Use the rear main camera, keep one lens, avoid changing zoom mid-shot, prefer landscape video, and record 4K 30 fps or 1080p 30 fps. Move slowly, keep high overlap, capture normal height plus lower and higher angles, avoid quick turns and heavy motion blur, avoid large glass areas and plain white walls, reduce moving people or vehicles, prefer even light, keep the first scene around 20 to 80 meters, record 2 to 5 minutes, and include an object with known distance for scale.

## Put Video Here

Name the video:

```bat
scene01.mp4
```

Place it at:

```bat
input\videos\scene01.mp4
```

## Install

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

FFmpeg and COLMAP are external tools. The legacy configs use `config\*.yaml`; the upgraded configs use `configs\*.yaml`. OpenMVS is optional for sparse reconstruction and can be enabled later by setting `openmvs.openmvs_bin_dir`.

## Run Without Video

```bat
python scripts\check_environment.py --config config\scene01.yaml
python scripts\verify_external_tools.py --config config\scene01.yaml --mode colmap-only
python scripts\run_pipeline.py --config config\scene01.yaml --quick-check
python scripts\run_pipeline.py --config config\scene01.yaml --dry-run
python scripts\generate_report.py --config config\scene01.yaml
```

## Run After Adding Video

```bat
python scripts\run_pipeline.py --config config\scene01.yaml --stage inspect
python scripts\run_pipeline.py --config config\scene01.yaml --stage extract
python scripts\run_pipeline.py --config config\scene01.yaml --stage filter
python scripts\run_pipeline.py --config config\scene01.yaml --stage sparse
python scripts\run_pipeline.py --config config\scene01.yaml --stage dense
python scripts\run_pipeline.py --config config\scene01.yaml --stage mesh
python scripts\run_pipeline.py --config config\scene01.yaml --stage report
```

## Stage Examples

```bat
python scripts\run_pipeline.py --config config\scene01.yaml --stage inspect
python scripts\run_pipeline.py --config config\scene01.yaml --stage extract
python scripts\run_pipeline.py --config config\scene01.yaml --stage filter
python scripts\run_pipeline.py --config config\scene01.yaml --stage sparse
python scripts\run_pipeline.py --config config\scene01.yaml --stage dense
python scripts\run_pipeline.py --config config\scene01.yaml --stage mesh
python scripts\run_pipeline.py --config config\scene01.yaml --stage clean
python scripts\run_pipeline.py --config config\scene01.yaml --stage preview
python scripts\run_pipeline.py --config config\scene01.yaml --stage report
```

Useful flags:

```bat
--dry-run --resume --force --force-dense --skip-environment-check
--quick-check
```

## Important Outputs

- `outputs\pointcloud\fused.ply`: COLMAP dense point cloud.
- `outputs\mesh\scene01_poisson.ply`: COLMAP Poisson mesh.
- `outputs\mesh\scene01_cleaned.ply`: cleaned mesh.
- `outputs\mesh\scene01_simplified.ply`: simplified mesh when source has more triangles than the target.
- `outputs\textured_mesh\scene01_textured.obj`: OpenMVS textured mesh, unavailable until OpenMVS is installed.
- `outputs\reports\reconstruction_report.html`: standalone HTML report.

## Common Problems

- FFmpeg not found: install FFmpeg and ensure `ffmpeg` and `ffprobe` are on `PATH`.
- COLMAP not found: install COLMAP or set `tools.colmap` in legacy configs, or `paths.colmap_path` / `COLMAP_PATH` for the upgraded entrypoint.
- OpenMVS not found: expected in COLMAP-only mode; texture output is skipped and COLMAP Poisson is used for the first mesh.
- `global_mapper` not found: this COLMAP build does not provide a global mapper. Set `mapping.allow_incremental_fallback: true` to run incremental `mapper` and record the fallback, or set it to false to stop.
- Sequential matching fails while downloading a vocabulary tree: disable `matching.loop_detection` or set `matching.vocab_tree_path` to a local vocabulary tree file.
- Video missing: put `scene01.mp4` under `input\videos`.
- Low registration rate: improve overlap, reduce blur, use `--force-dense` only when you understand the risk.
- Too many blurry or duplicate images: reshoot slower with better light and more parallax.
- GPU memory too small: lower `dense.max_image_size`.
- Dense reconstruction slow: use NVIDIA GPU or reduce image size.
- Broken mesh or holes: improve capture coverage; OpenMVS refinement can be revisited after COLMAP-only validation.
- Texture misalignment: avoid motion blur, rolling-shutter turns, and moving objects.
- Chinese or space paths: supported through `pathlib` and subprocess lists, but some external tools may still have limitations.
- Disk space too low: clear regenerable folders with `clean_workspace.bat`.
- Model has no real scale: use `scripts\clean_mesh.py --reference-distance --point-a x y z --point-b x y z`.
