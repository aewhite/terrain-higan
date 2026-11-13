# Terrain HiGAN Project Summary

## Overview

Terrain HiGAN (Hierarchical Infinite GAN) is an experimental PyTorch project for learning terrain and elevation generators from ETOPO2022 global elevation data. A coarse generator and successive neural upscalers synthesize terrain across zoom levels.

The repo is a script-driven proof of concept, not an application service. Paths default to this checkout's data, models, and runs. Training requires CUDA; inference and preprocessing also support CPU. See [environment setup](environment.md) for local overrides and prerequisites.

## Current Shape

- Source code lives under `src/terrain_higan/`.
- Project-specific model groups live under `src/terrain_higan/projects/`.
- Shared training, model, ETOPO, TensorBoard, and visualization helpers live in package subdirectories under `src/terrain_higan/`.
- Python-backed demos live under `src/terrain_higan/demos/`. The static web terrain explorer is in `src/terrain_higan/demos/web/`, with a 2D map and a separate S2 3D globe at `globe.html`. Its README documents controls, local serving, and browser checks.
- Generated data and run artifacts are expected outside `src/`, primarily under `data/`, `runs/`, and `models/`.
- `pyproject.toml` is the dependency manifest and package configuration.

## Core Ideas

- Terrain is represented as single-channel elevation tensors.
- Raw ETOPO values are stored in shard files as `float32` meters. The training loader applies the shared z0 elevation normalization immediately after reading them.
- ETOPO2022 patch shards are organized by zoom and patch size:

```text
data/datasets/etopo2022/15s/z{zoom}/{patch_size}x{patch_size}/shard-*
```

- The shared zoom constants define patch sizes for `z0` through `z10`:
  - `z0`: `3x3`
  - `z1-z2`: `4x4`
  - `z3-z4`: `6x6`
  - `z5-z6`: `8x8`
  - `z7-z10`: `10x10`
- All model inputs and outputs use z0’s mean/std for normalization; terrain visualization denormalizes them to raw meters. Scalar calibration is loaded from `<data>/stats/zN/stats.json` by `terrain_higan.dataset_stats`, while `terrain_higan.etopo.normalization` provides tensor transforms.

## Main Components

### Entry Point

`src/terrain_higan/main.py` configures PyTorch print/autograd settings, starts detached TensorBoard for `runs`, and trains the upscaler chain:

```python
train_z0_generator()
for z in range(1, 21):
    train_zn_map_upscaler(ZnUpscalerConfig(z_level=z))
```

For z1-z10, references default to real ETOPO patches; `--reference-source frozen`
uses frozen patch generators instead. At z11 and above, the frozen scale-invariant
patch upscaler produces 10x10 references from 5x5 crops of balanced predecessor
inputs. These levels skip per-level patch-generator training and reference shards.
Each project also has a direct entry point.

Generated levels first fit SIU input calibration from predecessor-map parents
and save it in `data/stats/zN/siu_input_scale.json`. SIU then generates reference
patches used to fit the destination critic and residual divisors in `stats.json`.
SIU does not read those output-derived divisors.

### ETOPO Data Loading

`src/terrain_higan/etopo/dataloader.py` contains the active reusable shard loader.

- `DEFAULT_ETOPO_BASE_DIR` points at `<data>/datasets/etopo2022/15s`, with `<data>` defaulting to this checkout's `data/` directory.
- `ETOPOShardIterableDataset` discovers shard files for one zoom level and patch size.
- `build_etopo_shard_dataloader()` wraps the iterable dataset in a `DataLoader` with `num_workers=1`, pinned memory, prefetching, and persistent workers.
- `PatchLoaderStage` in `src/terrain_higan/training/patch_loader_stage.py` moves normalized batches to CUDA on a separate stream and reshapes them to `(batch, 1, patch_size, patch_size)`.

### ETOPO Processing and Analysis

`src/terrain_higan/etopo/` contains one-off data scripts.

- `process_etopo.py` samples random LAEA-projected patches from an ETOPO2022 VRT, downsamples them into zoom levels `z0` through `z10`, writes binary shard files, and logs preview images to TensorBoard.
- `analyze_patches.py` scans physical z0-z10 shards and samples z11-z20 references from materialized predecessor maps using the frozen scale-invariant upscaler. It produces per-level and pooled statistics, histogram PNGs, a PDF report, and patch-mean PDF tensors. Training calibration is generated separately by `generate_dataset_stats(z)`, using the same mean-balanced predecessor-map 5x5 sampler for z11+. Both calibration and map training pass original parent elevations directly to SIU, which handles patch normalization and reconstruction internally and selects its fitted residual scale by destination zoom. Its shared patch-mean helpers are reused by generated input-map analysis and training.
- Each analyzed level produces one `zN_analysis.png` containing its applicable charts, each with linear and log views. Aggregate statistics remain in the PDF report. Signed log axes use symlog; empty frequency bins and bins touching zero on positive log axes are omitted, with omitted observations noted.
- `shuffle_shards.py` and `fixup_zero_samples.py` are maintenance utilities for generated shards.

To reshuffle only z0 through z4, preview with
`python -m terrain_higan.etopo.shuffle_shards --z-levels 0 1 2 3 4 --dry-run`,
then omit `--dry-run` to rewrite those levels. Omitting `--z-levels` processes all
discovered levels, including z1. Each zoom/patch-size directory is shuffled
independently; `--base-dir` selects the dataset root and `--seed` sets the random seed.

`process_etopo.py` defaults to this source VRT under the data root:

```text
data/etopo2022_15s/etopo_2022_15s_bedpref.vrt
```

### Shared Training Loop

Training is organized as explicit stage pipelines.

- `src/terrain_higan/training/training_loop.py` defines `TrainingContext`, the `TrainingLoopStage` protocol, and `TrainingLoop`.
- `TrainingLoop` creates fresh step data each step, runs stages in order, and appends `ProgressIndicatorStage`.
- `src/terrain_higan/training/patch_loader_stage.py` is the shared CUDA prefetching data stage.
- `src/terrain_higan/training/progress_indicator_stage.py` prints step count, elapsed time, percent complete, and step rate.

### Shared Models and Visualization

- `src/terrain_higan/models/builders.py` provides simple `deep_linear()` and `deep_conv2d()` builders.
- `src/terrain_higan/constants.py` holds model geometry, training settings, and the synthetic generation recipe. `terrain_higan.dataset_stats` loads dataset summaries, shared z0 normalization, and level-specific patch/residual calibration from disk. Checkpoints capture that calibration for standalone inference.
- `src/terrain_higan/models/responsive_clipper.py` provides fixed stats-derived clipping with inward gradients outside the bounds.
- `src/terrain_higan/models/zn_training_constants.py` stores configured patch sizes.
- `src/terrain_higan/visualization/terrain.py` converts elevation tensors into terrain-colored RGB images.
- `src/terrain_higan/visualization/grids.py` builds TensorBoard image grids.
- `src/terrain_higan/tensorboard_utils/tensorboard_helpers.py` starts TensorBoard detached.

## Active Project Packages

### `terrain_higan.projects.patch_generator_etopo`

Independent elevation-conditioned patch generators for z0-z20. Flat normal noise
and a target mean feed an MLP, a dense spatial reshape, and two valid convolutions.
The generator corrects the target mean before stats-derived responsive clipping. It returns both
elevation-space patches and canonical asinh inputs during
training, plus the removed mean for a drift penalty. A conditional critic,
sorted hyperplane-score distribution loss, and divisor-scaled drift loss
train against approximately elevation-balanced real patches. z11-z20 use DCT-scaled
z10 targets in the older spectral experiment. That experiment requires its own
saved DCT shift; z11+ map calibration now uses frozen-upscaler references instead.
After at least 50,000 steps, adjacent 10,000-step loss windows keep
training while generator adversarial or hyperplane loss falls, or critic loss
rises, up to a 250,000-step cap. Both patch training and upscaling use the shared
`terrain_higan.training.loss_trend.LossTrendStage` for these decisions.
Each level requires its generated dataset stats and patch-mean PDF. Hyperplane
projections are drawn and calibrated from each real batch. See the [project README](../src/terrain_higan/projects/patch_generator_etopo/README.md)
for training, checkpoint inference, and PT2/ONNX export details.

### `terrain_higan.projects.scale_invariant_upscaler`

A standalone shared 5x5-to-10x10 upscaler trained on z8, z9, and z10 by default.
`--z-levels` selects physical 10x10 levels from z7-z10, mixed in equal,
mean-balanced proportions. Inputs are average-pooled real targets.
The generator packs one 15x15 noise channel into nine 5x5 channels and encodes
them together with mean-centered, per-zoom asinh-normalized terrain into one 32-channel context.
The joint encoder also receives the original mean as its only scalar context. A
context-aware decoder sees upsampled terrain, noise, and coordinates; zero-mean 2×2-block
residuals reconstruct a patch-only output with the input mean
preserved and unconstrained residual std. There are no scalar adjustment heads.
The critic compares raw model residuals with matched real residuals, randomly
swapping pair slots per row and using opposite, slot-aware ELU losses for critic
and generator. A shared nearest-upscaled input supplies the
third spatial channel, with only the input mean as scalar context. Real
residuals invert reconstruction using fixed patch scales and each sample's zoom divisor.
Zoom labels select only the reconstruction/target scale and never enter learned layers.
Asinh residual hyperplane losses and an auxiliary loss on uncorrected decoder 2×2
means supplement adversarial training. Both real and generated residuals are
block-centered, and reconstruction preserves each parent cell's mean.
Fixed per-level asinh divisors replace per-patch std division; reconstruction stays linear. This project
has its own training entry point, TensorBoard logs, checkpoints, and PT2/ONNX
exports; it is not integrated into the existing chain. See the
[project README](../src/terrain_higan/projects/scale_invariant_upscaler/README.md).

### `terrain_higan.projects.z0_generator`

This is the coarse generator required before training the upscaler chain.

- `config.py` defines `Z0GeneratorConfig`.
- `models.py` defines:
  - `Z0Generator`: context convolutions with channels 32/64/128 and k3 dilations
    1/3/2, concatenated with center-cropped noise before a 64/16/4/1 finalization
    network. It retains an exact 17x17 receptive field and 16-pixel shrink.
  - `PatchCritic` (shared): an elevation-conditioned convolutional critic with unnormalized weights for `3x3` crops.
- `train.py` builds the field generator and shared critic on CUDA. References default to real ETOPO patches using capped inverse-PDF weights. `--reference-source frozen` opts into the frozen z0 patch generator conditioned on PDF-sampled means. Both sources receive random rotations and reflections.
- Z0 trains for at least 20,000 steps, up to a 100,000-step cap. Adjacent
  10,000-step loss windows continue training if critic total loss rises, generator
  adversarial loss falls, or elevation loss falls by at least 1% relative to the
  preceding window (configurable). Completed steps and early-stop
  status are saved in `training_state.json` with the model artifacts.
- `stages.py` implements GAN training and TensorBoard logging. The field generator uses stats-derived responsive clipping and combines ELU adversarial, calibrated hyperplane-distribution, and pixel-elevation distribution losses. The critic uses the symmetric ELU adversarial loss with per-column score centering and score L1 regularization. See the [z0 README](../src/terrain_higan/projects/z0_generator/README.md) for prerequisites and options.
- TensorBoard logs score histograms under `scores/critic_real` and `scores/critic_fake`, with separate `_mean` scalar tags. Elevation histograms use `elevations/real` and `elevations/generated`; total-loss histograms over each logging interval use `loss/generator_histogram` and `loss/critic_histogram`, distinct from scalar loss tags. Images use the upscaler names `images/output_maps`, `images/generated_patches`, and `images/real_patches`.
- Runs are written directly under `runs` in timestamped directories like:

```text
runs/z0_YYYYMMDD_HHMMSS
```

### `terrain_higan.projects.zn_map_upscaler`

Trains successive map upscalers using materialized predecessor maps and either frozen patch-generator or PDF-selected ETOPO references, exports model checkpoints, and rebuilds the current level's map pool for
the next level. `config.py` defines `ZnUpscalerConfig`; `train.py` is the direct
training entry point. See the workflow below for loading and profiling details.
The full architecture is defined by `ZnUpscalerConfig.model_layer_specs`: channels,
kernels, dilation, shuffle, and the final linear convolution share one string.
It is saved with optimizer settings and loss weights in `training_config.json`,
and in required safetensors checkpoint metadata for loading.

`ZnUpscalerModel` uses a single sequential network on nine coarse channels:
parent elevation, four sine/cosine features, and four noise channels. Its layer
spec is `c256/k3 c256/k3/d2 shuffle/2 c64/k3 c16/k3 c4/k1 c1/k1`;
the last convolution is linear. Convolutions accept `cCHANNELS/kKERNEL[/sSTRIDE][/dDILATION]` or positional
`channels/kernel[/stride[/dilation]]`, with stride and dilation defaulting to 1.
`shuffle/factor` inserts
pixel shuffle and updates the following layer's input channel count. All
convolution strides are 1 and padding is zero. Each output uses only the
containing parent cell plus four neighbors per axis (9×9), including all four
packed noise channels in that window. The output remains
`(2H - 16) × (2W - 16)`, preserving tiled inference. Training previews and standalone
inference load the saved spec directly from required safetensors metadata.

New upscalers derive sin/cos frequencies from the target level's critic divisor:
high frequency is `1 / (2 * sinh(1) * patch_deviation_divisor)`, and low is high/8.
One high-frequency cycle spans the critic's asinh-normalized [-1, +1] interval.
The pair is saved in checkpoint metadata and used by inference and feature previews.

Model builders default to LeakyReLU; upscaler generators use it in training and
eager inference as well. ReLU remains in losses for positive bound violations.
PT2/ONNX artifacts capture the configured architecture and activations at export.

Upscalers use the shared `PatchCritic` with unnormalized feature/context weights,
LeakyReLU, and an unrestricted score head. References default to real ETOPO patches selected with the analysis mean PDF.
For z1-z10, `--reference-source frozen` conditions the target-level patch generator
on detached means of selected predecessor metric crops. Physical references receive
random rotations and reflections. Z11+ uses frozen scale-invariant upscaler outputs
from matching 5x5 parent crops, retaining their orientation. Training uses shared symmetric ELU critic/generator
adversarial objectives and calibrated hyperplane losses, retaining residual bounds and
whole-map mean penalties. A parent-mean MSE (weight 0.1) compares complete 2x2 blocks
inside the selected output patch with aligned parent pixels. Critic score centering and L1 weights are 1.0 and 0.01.
See the [upscaler README](../src/terrain_higan/projects/zn_map_upscaler/README.md).

## Data and Artifacts

Default project-root-relative directories:

- `data/`: raw ETOPO source files, generated datasets, and analysis output when present.
- `data/datasets/etopo2022/15s/`: local relative shard path produced by `process_etopo.py`.
- `runs/`: TensorBoard logs and generated preview images.
- `data/models/`: durable model artifacts, with per-project timestamped runs and `latest` links.
- `.local/weights/`: inference/release/browser weight snapshot.
- `src/terrain_higan/demos/web/assets/models/`: local ONNX checkpoints required by the Web demo. They are generated artifacts and are intentionally ignored by Git.
- `docs/`: project documentation.
- `.local/plans/`: agent-created planning notes.

## Dependencies

`pyproject.toml` declares:

- Python `>=3.10`
- `affine`
- `gradio`
- `matplotlib`
- `mpmath`
- `numpy`
- `pyproj`
- `rasterio`
- `safetensors`
- `tensorboard`
- `torch`

CUDA is required by the active training pipeline, including `PatchLoaderStage`.

## Common Workflows

### Build Patch Data

After the raw ETOPO VRT exists at the path expected by `process_etopo.py`:

```bash
python -m terrain_higan.etopo.process_etopo
```

This writes shard files under `data/datasets/etopo2022/15s/` and logs previews under `runs/etopo_patches`.

### Analyze Datasets

```bash
python -m terrain_higan.etopo.analyze_patches
```

This reads `<data>/datasets/etopo2022/15s/` by default and writes
`patch_analysis.pdf`, one `zN_analysis.png` per analyzed level, and
`zN_patch_mean_pdf.pt` under `<data>/analysis/`. Each PNG combines the applicable
histograms and charts for that level, with adjacent linear and log views. The PDF
retains aggregate and per-level statistics as well as these chart pages. Pooled
physical statistics exclude synthetic levels. Training calibration is generated separately with `python -m terrain_higan.etopo.generate_dataset_stats N`.

The source-deviation histogram measures `source - mean(source)`, with the mean
computed separately for each patch and flat patches included. The source is the
target itself at physical z0-z10 and the selected 5x5 predecessor crop at z11-z20.
Training residuals measure `target - nearest(parent)`, using the pooled target
for physical levels and the selected parent for generated references. z0 shows source
deviations once, since its training residuals are identical; upscaler calibration
and downsampling detail charts are omitted there. Reconstruction residuals are
no longer collected.

The z1-z20 figures also show critic-input histograms from the full scan:
`asinh((target - mean(target)) / patch_deviation_divisor[z])`. These use the
critic's normalization helper on full-resolution targets, include flat patches,
and have adjacent linear and log views. Synthetic levels use their target
patches rather than their previous-level sources. Divisor fitting remains based
on pooled patches.

Downsampling charts compare original and pooled standard deviations for the same
non-flat patches, show retained standard-deviation ratios, and relate original
to pooled std in a two-dimensional histogram. Standard deviations use normalized
elevation; ratios are unitless. Ratios exclude flat originals and retain zero
when pooling removes all variation. z0 pools all nine pixels to one value.

Log views mask empty frequency bins; positive log axes omit bins touching zero
and annotate omitted counts without renormalizing the remaining observations.
Signed quantities use symmetric log axes to retain negative values and zero.
Obsolete individual chart PNGs for the analyzed levels and old aggregate PNGs
are removed when the report is written.

Use `--base-dir`, `--maps-dir`, and `--output-dir` for other locations. Explicit
`--z-levels` accepts z0-z20 and analyzes only those levels. Without it, analysis
includes available physical datasets and levels with materialized predecessor
maps. Use `--scale-invariant-upscaler-path` to override the frozen checkpoint.
`--device cpu --sample-size 1000 --batch-size 256` runs a small physical analysis;
for z11+, `--sample-size` is the generated reference count.
`--normalization-sample-count` and `--seed` control the independent z10
random-pixel estimate; the seed also controls generated reference sampling.

Generate training calibration with `python -m terrain_higan.etopo.generate_dataset_stats N`.
For z11+, first materialize the predecessor map pool and train/export the
scale-invariant upscaler. Calibration generates a fixed-seed sample of 2,000,000
references from uniformly random predecessor-map 5x5 crops, retaining each
original parent for residual bounds and divisor fitting. The same outputs supply
the patch-mean PDF and elevation moments.
Use `--maps-dir` and `--scale-invariant-upscaler-path` for custom sources.
Regenerate existing DCT-derived or mean-balanced high-zoom calibration before training with the
new references; the stats record the selected checkpoint and source map directory.

### Train the Generator and Upscalers

```bash
python -m terrain_higan.projects.z0_generator.train
```

Then train one upscaler level, or use `terrain_higan.main` for the complete chain:

```bash
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1
```

### Exercise z(n) Batch Production

Upscaler TensorBoard images include `images/critic_real_highest`,
`images/critic_real_lowest`, `images/critic_fake_highest`, and
`images/critic_fake_lowest` at each image-logging step. Each grid shows the
highest or lowest critic-scored patches from that step's training batch, ordered
from the selected extreme, with a score above each patch. Configure the number
per grid with `critic_extreme_patch_count` (default 16) or
`--critic-extreme-patch-count`; batches smaller than this show all available patches.

For CPU/CUDA profiling of the map-upscaler training loop, see
[`zn-map-upscaler-profiling.md`](zn-map-upscaler-profiling.md).

Generate predecessor maps on your selected device:

```bash
python -m terrain_higan.projects.zn_map_upscaler.generate_input_maps --z-level 0
```

Each training-loop step assembles `input_maps_per_batch` predecessor maps
(default 16,384), then uses input-map PDF selection to choose `patches_per_batch`
examples (default 512). The default real mode uses a separate ETOPO candidate pool and inverse-PDF
selection to produce 512 reference patches, matching the fake count. Optional
frozen mode supplies one generated reference per selected crop. At z11+, both
settings use the scale-invariant upscaler to refine a matching 5x5 crop from each
selected predecessor region into a 10x10 reference.
Configure counts with `--input-maps-per-batch` and `--patches-per-batch`. The separate
`input_map_generation_batch_size` controls inference batches when materializing
maps after training (default 512 per forward call). A group of 2,048 maps is
generated in four calls of 512 and assembled on the CPU for file writing.

Input-map batch assembly is independent of the number of maps per file. One
reader advances through sorted files and consecutive samples, retaining its file/sample cursor across
batches and wrapping only after the whole pool has been consumed. A partially
consumed file stays on the training device until exhausted, so a batch boundary
does not cause another read or upload of that file. Existing map
files do not need rebuilding when the training batch size changes. NumPy only
opens the map files. On CUDA, one coordinator owns the sequential file/sample
cursor, while `input_map_loading_workers` CPU workers (default 2) fill distinct
pinned buffers in parallel. The coordinator consumes their results in file order
and uploads the next batch asynchronously on a separate CUDA stream, alternating
between two reusable buffer sets. The training stream waits only for its batch's ready
event, and host buffers are not reused until their previous transfer completes.
Memory is bounded to the current and prefetched batches plus a partially consumed
file, rather than the map pool.
Each file transfers to the training device before batch assembly,
crop-coordinate sampling, crop extraction, and mean calculation.
PDF selection and gathering the selected context crops also stay on the device,
without copying selected indices back to the CPU. Each generated patch is sampled
from its selected metric crop's doubled footprint. This transfers full maps
rather than only selected crops (64 MiB per default 16,384-map batch of float32
32x32 maps, plus any unused maps in a partially consumed file).

Before training begins, `train_zn_map_upscaler()` rebuilds the z(n) input-map
PDF from the existing z(n-1) materialized map pool. After the model is saved, it
closes the loaders and writer and releases training state before rebuilding the
current z(n) map pool from that checkpoint for the next level. Materialization
crops parent maps and noise to the context needed by the saved output: 24×24
inputs for 32×32 maps. Centered crops preserve pixel phase and the full noise
draw, so saved maps and random-number progression match full-context inference.

Training compares mean critic loss and mean generator adversarial loss over
adjacent, non-overlapping windows of `loss_lookback_steps`
(`--loss-lookback-steps`). It continues if critic loss rises OR generator
adversarial loss falls, and stops when neither improves after at least
`minimum_steps` (`--minimum-steps`). Decisions occur at full-window boundaries
once two windows exist. `num_steps` (`--num-steps`) sets the hard cap and must
cover the minimum for normal training. See `ZnUpscalerConfig` for current defaults.
Loss sums stay on the training device and only transfer to CPU at window
boundaries. Profiling completes its capture before applying the stopping decision.

Generators use responsive clipping with fixed bounds measured during dataset
stats generation. Pixel bounds use the level’s observed normalized elevation
extrema. Patch-generator residual bounds use the asinh-transformed patch-deviation
extrema; upscaler residual bounds use the asinh-transformed training-residual
extrema. All bounds use shared z0 units and are saved as model buffers.

The forward pass hard-clamps to these bounds. Outside the range, backward passes
only gradients that move predictions inward; interior gradients pass unchanged.
There is no learned-bound MSE or `loss/clip_range`. Stats use format version 3;
regenerate calibration, rebuild predecessor maps, retrain, and re-export after
this change. Old learned-soft-clip checkpoints are incompatible. The residual bounds loss is
the mean squared violation divided by the level's residual divisor squared, making
its weight independent of batch size, patch size, and residual units. PDF selection
floors evaluated densities at the dtype's machine epsilon before inversion.
Large-map TensorBoard previews render z0 and every upscaler in overlapping input
crops stitched into 64x64 output tiles, retaining the full-map noise coordinates.
Partial z0 edge tiles reuse preceding context to satisfy the exported generator's
48-cell minimum input size, then crop back to the requested output region.

### Sync Source to Remote

`scripts/rsync_src_to_remote.sh` syncs a local source directory to a remote project `src/` directory:

```bash
scripts/rsync_src_to_remote.sh src <remote-host> <remote-project-dir>
```

The script excludes Python cache files and uses `--delete` for the remote `src/` target.

## Current Caveats

- The repo is experimental and requires supplied data/checkpoints for training/demo workflows.
- Active training requires CUDA and will fail on CPU-only machines.
- Development roots are centralized in `terrain_higan.paths`; personal Python overrides load automatically from ignored `src/overrides.py`.
- Maintained tests live under `tests/`, grouped by subsystem. `tests/web/` separates unit, integration, ONNX model, and browser checks. See [`tests/README.md`](../tests/README.md) for setup, pytest markers, and npm commands.
- The dependency manifest exists in `pyproject.toml`, but exact package versions are not pinned.
