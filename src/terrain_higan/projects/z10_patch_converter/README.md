# Z10 patch converter

Train independent deterministic 10×10 converters from real z10 patches to
extrapolated z11–z20 DCT statistics. Every target starts with fresh model and
optimizer weights. There is no predecessor-model chain or adversarial critic.

From the project root, with an explicitly selected CUDA device:

```sh
python -m terrain_higan.projects.z10_patch_converter.train --device cuda:0
```

The command recalculates calibration once at startup, then trains z11 through
z20 sequentially. Use `--no-recalculate-stats` to reuse compatible saved stats
instead. Resuming always uses the checkpoint's saved calibration.
Start with a short z11 pilot:

```sh
python -m terrain_higan.projects.z10_patch_converter.train \
  --device cuda:0 --z-levels 11 --num-steps 200
```

Use `--z-levels 11 12 13` for a subset, `--patches-per-batch` for the selected
batch size, and `--candidates-per-batch` for its oversampled candidate pool.
Defaults are 50,000 steps per target, 1024 selected patches from 16,384 candidates,
Adam learning rate 1e-4, and difference weight 0.01. These are initial tunable
settings. Inspect both raw and weighted loss terms during the pilot.

Physical shards must exist under
`data/datasets/etopo2022/15s/z{9,10}/10x10/shard-*`. Shared z0 calibration and
z9/z10 `patch_mean_pdf.pt` artifacts belong under `data/stats/zN/`.
Paths use local overrides; `--base-dir`, `--analysis-dir`, and `--stats-path`
select alternate artifacts. Training requires CUDA; calibration and inference
support CPU. The PDF grid uses shared z0-normalized elevation units.

Both calibration and training globally normalize elevations once, exclude
candidates with population patch std below 1e-12 in those units, use the shared
capped inverse-PDF patch-mean sampler, and apply random
rotations/reflections. This matches the map-upscaler selection policy, with
low-std filtering required by this calibration. Patches retain their original
means until they enter the converter. There are no spatial z9/z10 pairings.

Generate calibration separately with:

```sh
python -m terrain_higan.projects.z10_patch_converter.calculate_stats
```

The default output is `data/stats/z10_patch_converter/stats.json`. It records the
z0 normalization, sampling policy, PDFs, measured endpoints, achieved asinh stds,
and predicted functions. Calibration defaults to 2M random candidates and
125,000 selected patches per level. Set `--candidates-per-level` and
`--selected-per-level` for the standalone script; training exposes
`--calibration-candidates` and `--calibration-selected`. Selection parameters
`--central-fraction` and `--cap-stddevs` must match between calibration and training.

Earlier calibration files using equal-bin quotas, exact-flat filtering, direct
unstandardized DCT measurement, or unsmoothed training targets are incompatible. Regenerate
with the standalone script or `train --recalculate-stats`. Changes to global
normalization or sampling settings also require recalibration. Checkpoints keep
the calibration/PDF snapshot used for that run.

For globally normalized, per-patch mean-centered deviations x, calibration fits:

```text
std(asinh(x * s)) = 1                  # pooled population standard deviation
s(z) = s10 + (z - 10) * (s10 - s9)     # linear in s, not ln(s)
log_mean_cell(z) = log_mean_cell_10 + (z - 10) * (log_mean_cell_10 - log_mean_cell_9)
```

DCT measurements use orthonormal DCT-II and natural log. The original mean-log
fit uses a 1e-15 magnitude floor to define each frequency's geometric scale.
DC `(0,0)` is excluded; the other 99 cells have row-major order. DCT statistics
and losses are measured before asinh or spectral normalization. Exponentiating
an original mean-log prediction gives geometric-mean magnitude, not mean absolute
magnitude. The training loss uses smoothed log magnitudes as described below,
not sorted distributions or their variance.
Extrapolation beyond z10 is an assumption; nonpositive predicted asinh scales
are rejected before training.

For numerical stability, each patch is mean-subtracted and divided
by its own population std before applying DCT. Restore its log scale per sample
before averaging across the batch:

```text
standardized = (patch - patch_mean) / patch_std
log_magnitude = log(abs(DCT(standardized))) + log(patch_std)
```

For non-DC cells this is mathematically the original-unit log magnitude.
Original fit measurements retain the coefficient floor in global units.
For training, smooth the log near zero with one epsilon per frequency:

```text
epsilon(z) = 0.01 * exp(original_log_mean(z))
smooth_log(c) = log(hypot(c, epsilon(z)))  # = 0.5 * log(c*c + epsilon(z)**2)
```

The implementation uses `hypot` on standardized coefficients with `epsilon/std`,
then adds `log(std)`. This avoids squaring tiny values and gives a continuous
coefficient derivative. Calibration measures the same smooth statistic at z10.
For higher zooms, the reference coefficients and epsilon shift by the original
z9→z10 per-cell spectral gain; the smooth target therefore shifts by that same
original log slope. It is not compared against an unsmoothed mean-log target.
The original DCT slope and linear-in-s asinh prediction remain unchanged.

Calibration and training use float64 DCT arithmetic. The convolutions and
internal difference loss retain their model dtype; `sinh`, reconstruction, and
the returned elevation patches use float64 so adding the input mean does not
round away small decoded variations.

Low-std filtering is solely
an input-selection/calibration responsibility. The DCT function preserves every
supplied row, so every generated output contributes to the DCT batch mean.
For constant patches a unit divisor avoids division by zero; smoothed non-DC log
magnitudes equal `log(epsilon)`. The model's internal difference loss
also covers the complete selected input batch.

The context branch expands to 128 channels, uses kernels 3/2/4 with strides
1/2/1, and produces 32 context features incorporating the original patch mean.
The output branch upsamples to 20×20, appends fixed x/y coordinates, and expands
to 128 channels. A context-aware convolution concatenates spatial features and
broadcast context before a 1×1 convolution and LeakyReLU. Spatial kernels 4/3/4 with
dilations 1/2/1 reduce to 16×10×10. The original normalized input is concatenated,
then a 17→4→1 head produces a signed output. Hidden activations use LeakyReLU
with PyTorch's default negative slope of 0.01.
The converter reuses the shared
`terrain_higan.models.context_aware_conv2d.ContextAwareConv2d` layer.

The model consumes and returns shared z0-normalized elevation patches:

```text
mean = spatial_mean(input)
u = asinh((input - mean) * s10)
v = network(u, mean)                   # direct signed output; no residual addition
raw_deviations = sinh(v) / s_target
output = mean + raw_deviations - spatial_mean(raw_deviations)
difference_loss = mean((v - u) ** 2)
dct_loss = mean((batch_mean(smooth_log_magnitudes)_non_DC - smooth_target) ** 2)
total_loss = dct_loss + difference_weight * difference_loss
```

The DCT expression uses the calibrated smoothing described above. Centering after sinh preserves
the original input mean. The single `forward` returns `(patch, difference_loss)`
when `model.training` is true and just the patch after `model.eval()`.
Input/output asinh scales are model buffers.
All layers use standard random initialization, with no residual addition around
the network or special identity initialization of the final head.

Artifacts are stored under:

```text
data/stats/z10_patch_converter/stats.json
runs/z10_patch_converter/zN/<run>/
<data>/models/z10_patch_converter/zN/<run>/config.json
<data>/models/z10_patch_converter/zN/<run>/stats.json
<data>/models/z10_patch_converter/zN/<run>/checkpoint.pt
```

TensorBoard records losses, a `dct/log_magnitude_heatmap` figure with target,
actual, and signed-error panels, mean preservation, output std, and a quantitative
`images/patch_comparison` figure, all from
training batches. Nonfinite losses/gradients abort the run. There is no
mixed precision, spectral clipping, or automatic early stopping.
Large finite gradients are clipped to `--max-grad-norm` (default 1.0);
`gradient/norm_before_clipping` records their original norm.

The DCT heat map compares the smooth statistic, masks DC, and shares a color scale between target and actual;
its error panel has a symmetric scale around zero. It replaces the per-cell
scalar charts and is logged at `--image-every-steps` intervals (default 1,000),
without an extra step-one heat map.
`images/patch_comparison` replaces the old input/output, difference, and
mean-subtracted previews. Up to six patch pairs each occupy a large row:

1. Input height relative to its patch mean, in meters.
2. Output height relative to its patch mean, using the same color scale as input.
3. Output minus input, in meters, with a labeled symmetric difference scale.
4. Input structure divided by its own population std.
5. Output structure divided by its own population std, using the input structure's
   color scale. This reveals shape even when output amplitudes are much smaller.
6. Output structure minus input structure, in std units.

Every row has its own color bars. Captions show physical std, output/input std
ratio, physical difference RMSE and mean change, shape correlation, and shape
RMSE. Shape-only views deliberately remove amplitude differences; the physical
panels and captions retain them. Constant outputs are labeled as flat with
undefined correlation. No smoothing or interpolation-generated terrain detail is
introduced: display interpolation is nearest. Each figure uses 18 inches of width
at 120 DPI and is logged at step one and image intervals (default 1,000 steps).
Meter conversion uses the run's saved global normalization.
`patch/output_std` averages the population spatial std of each reconstructed
output patch across the batch. `patch/mean_error` is the maximum absolute
input/output patch-mean difference across the batch. Both use shared
z0-normalized elevation units, before asinh or spectral normalization.

Resume one target with its saved training settings and a larger total step count:

```sh
python -m terrain_higan.projects.z10_patch_converter.train \
  --device cuda:0 --z-levels 11 --num-steps 60000 \
  --resume data/models/z10_patch_converter/z11/<run>/checkpoint.pt
```

Resume restores model/optimizer/RNG state and replays shard reads to recover the
candidate position. The shard contents/order and training/sampling settings must
remain unchanged. Replaying reads can take time for long runs. Model and run
root options should point at the original directories. Periodic checkpoints
are replaced atomically; the final step always writes a checkpoint.

Load a checkpoint for inference without training data or local calibration:

```python
import torch
from terrain_higan.projects.z10_patch_converter.checkpoints import load_converter

model, metadata = load_converter("path/to/checkpoint.pt", device="cpu")
normalization = metadata["elevation_normalization"]
inputs = (patches_in_meters - normalization["mean_m"]) / normalization["std_m"]
with torch.inference_mode():
    output = model(inputs)  # shape (B, 1, 10, 10)
meters = output * normalization["std_m"] + normalization["mean_m"]
```

Run project checks with `python -m pytest tests/projects/z10_patch_converter`.
CUDA smoke coverage uses `-m cuda` on an explicitly selected CUDA machine.
