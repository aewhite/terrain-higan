# Terrain HiGAN Project Summary

Terrain HiGAN is a script-driven PyTorch project that learns to synthesize
elevation fields. A convolutional z0 generator turns noise into coarse terrain.
Successive neural upscalers double the resolution using the parent terrain and
fresh noise. Python inference generates heightfields on demand, and the web
demo displays an infinite planar map and a separate S2 globe.

## Terrain and data

Terrain is represented as single-channel elevation tensors. Raw ETOPO and
FABDEM shards store float32 elevations in meters. Training and inference use
shared z0 elevation normalization throughout the model chain.

ETOPO supplies measured patches through z10. Its configured patch sizes are
3×3 at z0, 4×4 at z1–z2, 6×6 at z3–z4, 8×8 at z5–z6, and 10×10 at z7–z10.
FABDEM supplies 10×10 measured patches for z11–z14. See the
[environment guide](environment.md#data-and-training) for preprocessing and
dataset settings.

## Code map

Source code lives under `src/terrain_higan/`.

| Area | Role |
|---|---|
| `etopo/` and `fabdem/` | Raster sampling, binary patch shards, and dataset statistics |
| `training/` | Stage execution, CUDA patch loading, calibration, losses, and checkpoints |
| `models/` | Shared layers and critic features |
| `projects/` | Model definitions, training entry points, and export code for each model family |
| `inference/` | Standalone checkpoint loading, coordinate-addressed noise, and region generation |
| `research/` | Offline patch reports, DCT diagnostics, and training diagrams |
| `demos/` | Python map-to-image demo and the ONNX-powered browser viewers |

## Artifacts

| Default path | Contents |
|---|---|
| `data/datasets/` | ETOPO and FABDEM patch shards |
| `data/stats/` | Dataset statistics, sampling PDFs, and fitted training calibration |
| `data/maps/` | Materialized map pools used to train successive upscalers |
| `data/analysis/` | Offline dataset reports |
| `data/models/` | Timestamped model runs, trained artifacts, and `latest` links |
| `runs/` | TensorBoard events, diagnostics, and previews |
| `.local/weights/` | Local weight snapshot for inference and packaging |

The [environment guide](environment.md#directories) defines the path overrides.
Training requires CUDA. Python inference and preprocessing also support CPU.

## Workflows

- [Environment and data setup](environment.md) covers preprocessing, dataset statistics, calibration commands, TensorBoard, and source and weight syncing.
- [Z0 generator training](../src/terrain_higan/projects/z0_generator/README.md) produces the coarse generator and the first map pool.
- [Map upscaler training](../src/terrain_higan/projects/zn_map_upscaler/README.md) covers predecessor maps, reference sources, training, and export through z20.
- [Stochastic patch refiners](../src/terrain_higan/projects/stochastic_patch_refiner/README.md) and the [patch refiner router](../src/terrain_higan/projects/patch_refiner_router/README.md) cover the auxiliary model workflows.
- [Research tools](research.md) cover offline reports and diagrams. The [profiling guide](zn-map-upscaler-profiling.md) covers CPU and CUDA training traces.
- [Inference](inference.md), [standalone releases](inference_releases.md), and the [web demo](../src/terrain_higan/demos/web/README.md) cover running and distributing trained models.
- [Testing](../tests/README.md) covers the maintained Python and web checks.
