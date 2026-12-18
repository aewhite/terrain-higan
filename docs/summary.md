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

`src/terrain_higan/main.py` configures PyTorch, starts TensorBoard, and trains
z0 followed by the z1–z10 upscalers. Each stage exports its model and rebuilds
its map pool. Use the single-level trainer for subsequent upscalers.

From z11–z20, the upscaler trains with a critic, hyperplanes, and a 2×2
parent-mean loss. At z11–z20, the trainer matches FABDEM samples to generated
parents by sampling close mean-centered 5×5 matches within a mean-elevation
tolerance, then matches remaining parents to z10 ETOPO. It caps ETOPO contrast
using the paired 5×5 ranges before scoring and shifts selected ETOPO targets to
the parent mean. FABDEM uses the target zoom through z14 and reuses z14 shards
with those same adjustments at z15–z20. The batch retains equal counts from
each source. At z1–z10, the trainer selects references from ETOPO shards.
Critic interpolation defaults to weight 1.0 with measured references. It matches the pooled
generated patch to a separate measured endpoint and aligns the endpoint's
mean before scoring the mirrored samples.
TensorBoard startup keeps the 25 newest timestamped runs across its log root.

### ETOPO Data Loading

`src/terrain_higan/etopo/dataloader.py` contains the active reusable shard loader.

- `DEFAULT_ETOPO_BASE_DIR` points at `<data>/datasets/etopo2022/15s`, with `<data>` defaulting to this checkout's `data/` directory.
- `ETOPOShardIterableDataset` discovers shard files for one zoom level and patch size.
- `build_etopo_shard_dataloader()` wraps the iterable dataset in a `DataLoader` with `num_workers=1`, pinned memory, prefetching, and persistent workers.
- `PatchLoaderStage` in `src/terrain_higan/training/patch_loader_stage.py` moves normalized batches to CUDA on a separate stream and reshapes them to `(batch, 1, patch_size, patch_size)`.

### ETOPO Processing and Analysis

Offline commands are listed in the [research guide](research.md).

`src/terrain_higan/etopo/` contains one-off data scripts.

`python -m terrain_higan.research.plot_dct_histograms --source raw` plots
mean-centered raw patches; `--source residual` uses patch-standardized
nearest-upscaling residuals. Both use the same mean-balanced z7–z10 sampling
and chart pipeline, including per-zoom spectral normalization and linear/log
correction plots. Raw patches use shared z0 elevation normalization, then
per-patch mean subtraction before spectral scaling, matching training units.
Before spectral scaling, the same selected datasets also fit one multiplier
`s` per zoom with pooled population `std(asinh(x * s)) = 1`. The shared asinh
divisor fitter supplies `s = 1 / divisor`. `*_asinh_scales.png` plots `s` and
`ln(s)` for z7–z10; `*_asinh_scales.csv` saves both, the divisor, and achieved
std. These diagnostics leave the DCT inputs unchanged.
Outputs default to `runs/raw_dct_histograms/` and `runs/residual_dct_histograms/`;
`raw_dct_predictions.csv` defaults to `data/analysis/`.
`--output-dir` directs all outputs to another directory. The former raw script's `--output`
single-image option is replaced by this directory of charts and CSVs. The
residual mode uses `--source residual`.

The DCT diagnostics fit each non-DC cell's original mean log magnitude through
z9 and z10. Normalized and pooled components are decomposed algebraically from
these same measurements, avoiding the extra floor effects from rescaling and
recomputing spectra. The combined function is
`log_mean(z) = log_at_10 + (z - 10) * log_slope`; exponentiating predicts
geometric-mean magnitude before spectral normalization. Each source writes
`*_dct_fits.csv` (99 cell functions), `*_dct_predictions.csv` (z11–z20), and
`*_dct_log_predictions.png` / `*_dct_magnitude_predictions.png`.
`*_dct_means_after_spectral_normalization.png` explicitly names the
spectrally normalized mean-log chart, replacing `*_dct_means.png`.
`*_dct_means_before_normalization.png` shows actual pre-scaling z7–z10 log
means and four labeled predictions (z11–z14), with shared linear axes and DC omitted.
The original-scale and prediction grids show the same numeric labels for their
measured points and carry a shared generation timestamp. `*_dct_plot_points.csv`
records the exact original-scale measured/predicted values for all non-DC cells
at z7–z20, with that timestamp, to compare charts from the same run. Prediction
grids use per-cell y ranges; the before-normalization grid shares its y range.
These extrapolate mean log magnitudes, not coefficient signs or full distributions.
Floored coefficients remain limited by the diagnostic's 1e-12 log floor.

- `process_etopo.py` samples random LAEA-projected patches from an ETOPO2022 VRT, downsamples them into zoom levels `z0` through `z10`, writes binary shard files, and logs preview images to TensorBoard.
- `fabdem.process_fabdem` uses shared projected windows for z11–z14 and samples each chunk into shuffled shards with the same format.
- `analyze_patches.py` scans ETOPO z0–z10 and FABDEM z11–z14 shards and produces statistics, histogram PNGs, a PDF report, and patch-mean PDF tensors.
- Each analyzed level produces one `zN_analysis.png`. The z1–z14 figures include linear histograms of asinh-transformed structure, residuals, and SI residuals, plus a direct histogram of SI structure. The report PDF includes the fitted scales and aggregate statistics.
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

- `terrain_higan.models.context_aware_conv2d.ContextAwareConv2d` applies a spatial
  convolution, concatenates broadcast context, then applies a 1×1 convolution and
  activation. The stochastic patch refiner uses this implementation. Its
  pointwise convolution replaces the previous gamma/beta
  projection; checkpoints using that older projection have incompatible weights.
- `src/terrain_higan/models/builders.py` provides simple `deep_linear()` and `deep_conv2d()` builders.
- `src/terrain_higan/constants.py` holds training geometry, settings, and the synthetic generation recipe. `terrain_higan.dataset_stats` loads training calibration from disk. The standalone inference package defines its own geometry and reads elevation calibration from the z0 checkpoint.
- `src/terrain_higan/models/responsive_clipper.py` provides fixed stats-derived clipping with inward gradients outside the bounds.
- `src/terrain_higan/models/zn_training_constants.py` stores configured patch sizes.
- `src/terrain_higan/visualization/terrain.py` converts elevation tensors into terrain-colored RGB images.
- `src/terrain_higan/visualization/grids.py` builds TensorBoard image grids.
- `src/terrain_higan/tensorboard_utils/tensorboard_helpers.py` starts TensorBoard detached.

## Active Project Packages

### `terrain_higan.projects.z0_generator`

This is the coarse generator required before training the upscaler chain.

- `config.py` defines `Z0GeneratorConfig`.
- `models.py` defines:
  - `Z0Generator`: a single odd-kernel convolution stack that concatenates center-cropped input noise before every convolution after the first. It has a 17x17 receptive field and 16-pixel shrink.
- `train.py` builds the field generator and shared five-channel convolutional critic on CUDA. It selects ETOPO reference patches using capped inverse-PDF weights with optional rotations and reflections (off by default).
- The z0 elevation loss and checkpoint score compare uniform pixel samples from unweighted ETOPO candidates and the generated fields.
- Z0 trains for at least 30,000 steps, up to a 100,000-step cap. Adjacent
  10,000-step loss windows continue training if critic total loss rises, generator
  adversarial loss falls, or elevation loss falls by at least 1% relative to the
  preceding window (configurable). Completed steps and early-stop
  status are saved in `training_state.json` with the model artifacts.
- `stages.py` implements GAN training and TensorBoard logging. The field generator uses stats-derived responsive clipping and combines ELU adversarial, calibrated hyperplane-distribution, and pixel-elevation distribution losses. The critic uses the symmetric ELU adversarial loss with per-column score centering and score L1 regularization. Optional directional interpolation toward the nearest real batch patch defaults to off. Critic total-loss logs and early-stopping trends include interpolation. See the [z0 README](../src/terrain_higan/projects/z0_generator/README.md) for prerequisites and options.
- TensorBoard logs score histograms under `scores/critic_real` and `scores/critic_fake`, with separate `_mean` scalar tags. Elevation histograms use `elevations/real` and `elevations/generated`; total-loss histograms over each logging interval use `loss/generator_histogram` and `loss/critic_histogram`, distinct from scalar loss tags. Images use the upscaler names `images/output_maps`, `images/generated_patches`, and `images/real_patches`.
- Runs are written directly under `runs` in timestamped directories like:

```text
runs/z0_YYYYMMDD_HHMMSS
```

Z0 checks elevation-distribution loss every batch from step 30,000. Zn checks
parent MSE every batch from step 50,000. Both retain absolute-best weights for
export and archive the baseline plus each 5% improvement over the last archive
under the model run's `checkpoints/` directory. Export selection is independent
of the 10,000-step early-stopping windows. All three maintained model groups
default real rotation/reflection augmentation to off (`--augment-real-patches`
enables it).

### `terrain_higan.projects.zn_map_upscaler`

Trains successive map upscalers using materialized predecessor maps, exports
model checkpoints, and rebuilds the current level's map pool for the next level.
`config.py` defines `ZnUpscalerConfig` and `train.py` is the direct
training entry point. See the workflow below for loading and profiling details.
The full architecture is defined by `ZnUpscalerConfig.model_layer_specs`: channels,
kernels, dilation, and the final linear convolution share one string.
It is saved with optimizer settings and loss weights in `training_config.json`,
and the exporter writes the instantiated layers into safetensors metadata for loading.

`ZnUpscalerModel` upsamples elevation 2× with bilinear interpolation before the
convolutions. The fine grid has six features per pixel (elevation, its four
signed cardinal differences, and one unpacked noise value). The network trims
one fine pixel per edge and concatenates a center crop of the six features before each
convolution after the first. The default layer spec is
`c128/k5 c128/k3/d2 c64/k5 c32/k3 c16/k1 c4/k1 c1/k1`. These valid, stride-1
convolutions preserve the
`(2H - 16) × (2W - 16)` output geometry. Training previews and standalone
inference rebuild the network from the saved layer descriptions in safetensors metadata.

Upscalers transform signed differences with `asinh(difference / divisor)`.
The per-zoom divisor targets unit standard deviation on valid bilinear neighbor
pairs from pooled target patches. Checkpoints store the divisor for inference
and feature previews. The outermost fine-grid centers can
read edge-padded bilinear samples through their neighbor differences.
The generator adds a sinh response to its bilinear parent baseline.
The response uses the zoom's residual calibration.
The raw output before ScaledSinh is trained toward zero mean and unit population
standard deviation across the batch.
The generator clips the residual to the reference range for the training run.
For measured z11–z14 runs, the absolute elevation clip uses extrema across
eligible target-zoom FABDEM candidates before reservoir sampling and eligible
z10 ETOPO shards before reference selection.
Checkpoints retain the resulting bounds.

Z0 and zn critics and hyperplanes use the original z0-normalized elevation and
four calibrated cardinal differences. A one-pixel replicate pad preserves the
target patch size, and each zoom fits a separate critic divisor on its target
patches.
Training uses symmetric ELU adversarial objectives, sorted hyperplane loss, and
a parent-mean penalty on all aligned 2×2 child blocks in the full metric window.
The parent-mean penalty divides the mean squared elevation error by the mean
absolute reference residual. Both models use LeakyReLU hidden layers.

At z1–z10, the trainer selects ETOPO reference patches with the patch-mean PDF
with optional rotations and reflections (off by default). At z11+, TensorBoard
logs the batch DCT magnitudes for reference and generated patches. Mixed FABDEM
runs also log match coverage and save the calibration distributions.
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
python -m terrain_higan.research.analyze_patches
```

This reads `<data>/datasets/etopo2022/15s/` by default and writes
`patch_analysis.pdf`, one `zN_analysis.png` per analyzed level, and
`zN_patch_mean_pdf.pt` under `<data>/analysis/`. The PDF includes aggregate
and per-level statistics alongside the chart pages. Training calibration is generated separately with
`python -m terrain_higan.etopo.generate_dataset_stats N`.

The analyzer adds independent zero-mean Gaussian noise with a standard deviation
of 1 mm per pixel before computing statistics, fitting curves, and exporting
patch-mean PDFs. It seeds the noise separately for each zoom for reproducible
runs on the same device with the same batch size. It counts flats before adding
noise and includes every flat patch in the analysis.

The source-deviation histogram measures each patch minus its own mean, including
flat patches. Training residuals subtract the nearest-neighbor upsampled pooled
patch from the original. At z0, pooling reduces the patch to its mean, so the
source-deviation chart also describes the training residuals.

For z1–z10, the asinh analysis uses sampled target patches in normalized
elevation units. Structure is the 2×2 average-pooled target minus its patch
mean. The residual is the full-resolution target minus the nearest-neighbor
upsampled pooled target. Adding the patch mean, upsampled structure, and
residual reconstructs the target. For each component, the script fits
`vs * asinh(vh * x)` with positive `vs` and `vh` to target a population
standard deviation of 1 and aims for a maximum absolute transformed value
of 5. It searches for `vh` in log space and chooses the closest peak found
on either side of 5. If peaks are tied within numeric tolerance, it prefers
the gain closest to mild compression. The fit includes flat patches.
The charts show linear histograms, and the report includes the achieved peak
or marks a constant component as unavailable. For each noisy patch, divide both the centered 2×2-pooled
structure and the full-resolution residual by that pooled patch's population
standard deviation. The SI structure histogram shows those standardized values
directly, over the possible range `[-sqrt(n - 1), sqrt(n - 1)]` for an
`n`-cell pooled grid. The SI residual histogram uses one asinh fit across the
scaled residual values at that zoom.

The other histograms have adjacent linear and log views. Log views mask empty
frequency bins. Positive log axes omit bins touching zero and annotate the
omitted counts. Signed axes use symlog.
For z1–z10, the report plots one period of the calibrated high-frequency sine
and cosine curves. It also shows example patches near the 25th and 75th
percentiles of sampled elevation range, their 2×2-pooled inputs, and the two
feature channels. The frequency uses the same full-scan calculation as the
calibration command.
Obsolete individual chart PNGs for the analyzed levels and old aggregate PNGs
are removed when the report is written.

Use `--base-dir` and `--output-dir` for other locations. Use `--z-levels` to
select levels from z0 through z10. By default, the analyzer scans every
available level in that range. `--sample-size` caps the fit sample at the
first N patches in shard order. The scan still reads every patch.
`--device cpu --sample-size 1000 --batch-size 256` uses a smaller fit sample and
scan batch.

### Generate Patch Calibration

```bash
python -m terrain_higan.training.patch_calibration 1 --device cuda:0
```

This writes `<data>/stats/z1/calibration.json`. Select a zoom from z1 through
z10. The command uses the same noise, sampling, and fitter as
`analyze_patches`. It saves the structure, residual, and SI residual asinh
parameters with their achieved standard deviation and peak. It also scans all
shards for minimum and maximum values before the asinh transform. The
`ranges` section covers globally normalized elevation, regular and SI
structure, and regular and SI residuals. `range_patch_count` records the scan
size. `residual_geometric_mean` uses all nonzero regular residual magnitudes
in that scan. The `sin_cos` section uses all patches in the same scan. It measures
nonzero horizontal and vertical steps on each noisy 2×2-pooled grid, which
represents the input resolution for the upscaler at the calibrated zoom.
It saves their count, their mean log magnitude `log_pixel_step`, and
`high_frequency = 0.25 * exp(-log_pixel_step)` in cycles per global normalized
elevation unit for the research plots. The `cardinal_difference_asinh_divisor`
uses up to 32,768 unjittered patches within `--sample-size` and includes all
valid horizontal and vertical steps after 2× bilinear interpolation of the
pooled targets, including zero steps. The report
command uses those fitting routines in memory. The calibration command can
write to a different stats root with `--stats-dir`.

Training code can read the file with
`terrain_higan.training.patch_calibration.load_patch_calibration(z_level)`.
Rerun the calibration command for any existing file missing the residual
geometric mean, the parent cardinal difference divisor, or the critic
cardinal difference divisor.
The stochastic patch refiner loads the SI residual fit for its selected zoom,
generating the calibration when it is missing. Its settings and artifacts are
described in the [refiner README](../src/terrain_higan/projects/stochastic_patch_refiner/README.md).

### Generate Dataset Stats

Generate training calibration with `python -m terrain_higan.etopo.generate_dataset_stats N`.
For z11+, first materialize the predecessor map pool and train/export the main
stochastic patch refiner for that zoom, capped at z14. Calibration generates a fixed-seed sample of 2,000,000
references from mean-balanced predecessor-map 5×5 crops, retaining each
original parent for residual bounds and divisor fitting. The same outputs supply
the patch-mean PDF and elevation moments.
Use `--maps-dir` to select a different predecessor map pool.
The stats record the required main refiner's checkpoint and source map directory.

### Train the Generator and Upscalers

Prepare shared z0 stats, each target zoom's patch-mean PDF, and the predecessor
map pool. Z11–z14 use measured FABDEM shards at the target zoom and ETOPO shards at z10.
Z15–z20 use the main z14 refiner.

```bash
python -m terrain_higan.projects.z0_generator.train
```

Then train one upscaler level, or use `terrain_higan.main` for the chain through z10:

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
examples (default 512). At z1–z10, a separate ETOPO candidate pool and inverse-PDF
selection supplies the same number of reference patches. At z11–z20, the
stochastic refiner supplies one reference per selected crop.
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
crops parent maps and noise to the context needed by the saved output: 26×26
inputs for 32×32 maps. The extra context preserves the cardinal differences at
the saved edges. Centered crops preserve pixel phase and the full noise draw.

Map upscaler training loads the zoom's `calibration.json` for the fixed asinh
fits, clipping bounds, residual geometric mean, and cardinal difference divisor. It
scales the aligned parent error by the residual geometric mean before squaring.
Starting at step 50,000, a finite per-batch parent MSE saves a generator snapshot
when it improves on the last snapshot by at least 5%, or establishes the first
snapshot. Early stopping uses non-overlapping
windows of `loss_lookback_steps` (`--loss-lookback-steps`). Once two windows exist and
`minimum_steps` (`--minimum-steps`) is reached, training continues only if
the window mean sets a new best for either generator hyperplane loss or
parent-mean loss. `num_steps` (`--num-steps`) sets the hard cap.
Loss sums stay on the training device and only transfer to CPU at window
boundaries. Profiling completes its capture before applying the stopping decision.

Upscaler training logs the raw generator and normalized real-patch moments
alongside the calibrated response scales and frequency. PDF selection floors
evaluated densities at the dtype's machine epsilon before inversion.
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
