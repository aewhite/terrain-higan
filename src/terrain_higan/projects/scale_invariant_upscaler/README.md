# Scale invariant patch upscaler

One shared model learns 5×5 → 10×10 refinement from mean-balanced real patches
at z8, z9, and z10 by default; z7 is also supported. Each batch contains equal
counts from its selected levels. Exactly flat 10×10 targets are excluded, but
nonflat targets whose pooled parents are flat or arbitrarily small are retained.

Normalization uses exactly the map critic's transform:
`asinh((patch - mean(patch)) / divisor[z])`, where `patch_scale[z] = 1 / divisor[z]`.
The fixed divisor is fitted so population std after asinh is one, over the
calibration population. There is no division by an individual patch's std.

| Zoom | Fixed input multiplier (shared z0 elevation units) |
|---|---:|
| 7 | 12.61101385849501 |
| 8 | 16.806962752719166 |
| 9 | 25.409010467293626 |
| 10 | 36.84281135108094 |

These values use 125,000 mean-balanced nonflat targets selected from 2M
candidates per level, fitting population std after asinh on 5×5 pooled parents.
Reproduce the measurements with:

```sh
python -m terrain_higan.projects.scale_invariant_upscaler.calibrate_patch_scales
```

The generator packs one 15×15 Gaussian noise channel into nine 5×5 channels.
Together with the normalized parent these form a 10-channel context input.
Its first context-aware convolution receives the original mean as its only
scalar feature. No patch std or scale is provided as a network feature.
Zoom itself never enters learned layers;
it selects preprocessing and reconstruction scales. Different zoom scales can
therefore change raw predictions for the same unscaled terrain.

| Branch | Layers | Spatial sizes | Final channels |
|---|---|---|---:|
| Joint context | Context-aware `c64/k3`, then `c128/k3 c32/k1` | 5→3→1→1 | 32 |
| Residual decoder | Context-aware `c64/k3`, then `c64/k3 c16/k1 c16/k2 c4/k1 c1/k1` | 15→13→11→11→10→10→10 | 1 |

The decoder sees nearest-upsampled normalized terrain, original noise, and an
x/y coordinate mesh over [-2, 2]. There is no padding or noise interpolation.
The reconstruction and real-target inverse are:

```text
normalized = asinh((input - mean(input)) * patch_scale[z])
raw = decoder(normalized, mean(input), noise)
block_means = avg_pool_2x(raw)
residual = raw - repeat_2x(block_means)
residual_scale[z] = exp(-0.08132507479226513 * z - 0.47442925933976243)
residual_divisor[z] = 1 / residual_scale[z]
baseline = nearest_upsample(input, scale_factor=2)
output = baseline + residual / residual_divisor[z] / patch_scale[z]
real_residual = (real_target - baseline) * patch_scale[z] * residual_divisor[z]
real_residual -= repeat_2x(avg_pool_2x(real_residual))
real_loss_input = asinh(real_residual - mean(real_residual))
generated_loss_input = asinh(residual - mean(residual))
parent_mean_loss = mean(block_means ** 2)
```

SIU always uses nearest upscaling for reconstruction, real residual targets,
and critic bases; there is no selectable baseline mode.

The residual-scale fit uses asinh divisors in fixed parent-scaled units:
0.348172, 0.331215, 0.297489, and 0.275176 at z7–z10, respectively.
The residual-scale function extrapolates beyond z10; the input asinh divisor
is measured anew from predecessor maps at each generated level.
A flat parent no longer forces the output residual to zero. Hard block centering
still preserves every parent cell's mean, including flat inputs.

`ScaleInvariantUpscaler(z_level=10)` records the construction zoom.
All forward methods require a `[B]` `z_levels` tensor and derive input and residual
scales from it. Training uses checkpointed physical scales; map reference loaders
register generated-map calibration once with `set_patch_scale(z_level, scale)`
before inference. An uncalibrated zoom is rejected in native inference.
For generated levels, this parent-only calibration lives in `zN/siu_input_scale.json`;
it is computed before SIU inference and does not require destination `stats.json`.
`forward_with_residuals` returns centered raw model residuals before output scaling.
Input and output elevation units remain the shared z0 units. Reconstruction
uses linear residuals, with no sinh expansion or clipping.

Checkpoint format **11** stores fixed patch scales, residual-scale coefficients,
and the mean-only context policy. Earlier models require retraining;
publish the newly trained model to `latest`, then regenerate z11+ map stats.
The generator's parent-mean auxiliary loss remains in raw model units before
hard correction. Real targets, critic inputs, and hyperplanes use the same fixed
normalization and inverse reconstruction scales, without individual-std division.
Asinh compresses loss inputs; block centering and reconstruction stay linear.
Fixed recursive training previews reuse their initial level's calibration;
future generated-map calibration is only available when that map level exists.

Each critic row contains two asinh-transformed 10×10 residual slots and their common
10×10 `critic_base` as three spatial channels. The original 5×5 input mean
provides the only scalar context value. The base,
real residuals, and scalar context are detached. A fresh independent coin flip
swaps the residual slots within each row; both slots keep the same base.
Samples are never shuffled between rows.

The critic emits one unrestricted score per pair: positive prefers the first
slot as real. Paired ELU objectives use the slot label to orient that score:

```text
label = 1 if the real patch occupies the first slot, otherwise 0
margin = (2 * label - 1) * pair_score  # positive prefers the real member
critic_adversarial = mean(ELU(-margin))
generator_adversarial = mean(ELU(margin))
```

With real first, the critic uses `ELU(-score)` and generator `ELU(score)`;
with generated first, those signs reverse. Each model receives the linear
penalty when losing and a saturating exponential tail when winning. Both
adversarial losses are zero at a tied score and can become negative.
Critic centering and L1 score regularization remain. The generator learns to
make its own member of each pair preferred over its matched real target.
Generated residuals retain direct generator gradients in either slot, before
reconstruction scaling. Hyperplanes compare asinh-transformed real/generated
residuals using fresh random unit directions. Scores are raw dot products with
no per-patch or projection standardization. The generator combines
adversarial loss, sorted hyperplane-score MSE, and the configurable auxiliary
loss on the decoder's uncorrected block means.

Each batch of matched pairs uses one critic forward pass. Separate
`torch.autograd.grad` calls select each model's parameter gradients before either
optimizer updates its weights. The adversarial and hyperplane gradients act on
block-centered residuals; the parent-mean loss acts on pre-correction block means.
Critic parameters stay trainable throughout. `forward_for_training` returns
`(output, block_centered_residuals, uncorrected_block_means)` in one decoder pass. Public
forward and exports return only the reconstructed patch.

## Training

Runs default to 50,000 steps, including the existing 50,000-step minimum.

Use the configured CUDA environment. Supply 10×10 shards under
`<data>/datasets/etopo2022/15s/zN/10x10/` and mean PDFs under
`<data>/stats/zN/patch_mean_pdf.pt` for each selected level, plus shared z0
elevation calibration. Unselected levels need no data or PDFs. Model construction
and checkpoint inference do not read calibration files; the training loader and
terrain-color previews use global z0 calibration. See
[environment setup](../../../../docs/environment.md).

```sh
python -m terrain_higan.projects.scale_invariant_upscaler.train --device cuda:0
# Train on only z10 instead of the default equal z8/z9/z10 mixture:
python -m terrain_higan.projects.scale_invariant_upscaler.train --device cuda:0 --z-levels 10
```

Useful controls include `--z-levels` (one or more distinct levels),
`--patches-per-batch` (divisible by the number of selected levels),
`--candidates-per-level`, `--parent-mean-loss-weight`, `--hyperplane-loss-weight`,
`--num-steps`, `--minimum-steps`, and `--loss-lookback-steps`. Every config field
has a corresponding CLI flag. Defaults select 1,536 patches, all from z10;
with three selected levels, that batch contains 512 per level.
Each level must have enough nonflat candidates; otherwise training reports its
count and requests a larger candidate pool or smaller batch. Window-based
stopping continues while critic loss rises or generator adversarial/hyperplane
loss falls, subject to minimum duration and hard step cap.

Training performs an export preflight and writes TensorBoard events under
`runs/scale_invariant_upscaler/<timestamp>/`. Artifacts go under
`data/models/scale_invariant_upscaler/<timestamp>/`, respecting local overrides.
Periodic checkpoints and final generator/critic/optimizer state are saved before
final export validation. Export failure preserves the saves and propagates the
exception. Successful export updates `latest`; failed export leaves it pointing
to the previous successful run. CPU export and parity validation run in a separate
process with one OpenMP/BLAS thread, leaving training's thread settings unchanged.
This reduces thread-dependent rounding differences. ONNX output parity uses
`abs(actual - expected) <= 1e-5 + 1e-4 * abs(expected)`, controlled by
`ONNX_PARITY_ATOL` and `ONNX_PARITY_RTOL` in `export.py`. Trained context layers
can amplify float32 backend differences even with one thread. PT2 parity and
parent-mean preservation retain their tighter `atol=2e-6`, `rtol=1e-4` checks.
Each run retains `export.log`, including maximum/RMS ONNX output error, maximum
error relative to the allowed budget (must be at most 1), meter error when
elevation normalization is supplied, and the traceback when export fails.

TensorBoard uses the existing map-upscaler loss/score conventions:
`loss/generator_hyperplane`, `loss/generator_parent_mean`,
`loss/generator_parent_mean_weighted`. Pair scores use `scores/critic_pair`;
`scores/critic_pair_margin` orients each score so positive always prefers the
real member, regardless of slot order. `scores/critic_pair_accuracy` reports
the fraction of correctly identified real slots. These replace the unary
`scores/critic_real` and `scores/critic_fake` distributions. Loss components have scalar and histogram summaries;
Total losses remain scalars.
Parent-loss histograms use the same squared uncorrected block means as their scalar losses.
The `preservation/parent_errors` diagnostic remains in global elevation units.
Raw centered generator residuals and their per-patch moments use
`residuals/model`, `residuals/means`, `residuals/sums`, and `residuals/stds`.
Comparable real residual targets use `residuals/real_model`.
The block means before correction, after correction, and from real targets use
`residuals/block_means_before`, `residuals/block_means_after`, and `residuals/real_block_means`.
The removed scalar heads and residual-moment loss have no logging tags.

Raw probe scores use `probes/{index}/real` and `probes/{index}/generated`.
Elevation distributions use `elevations/real`, `elevations/generated`, and
corresponding mean/std tags. Logs include per-level sampling, parent errors,
fixed-noise terrain/normalized previews, and repeated refinement of center crops.
Logging follows configured scalar/image intervals. Start TensorBoard against
the configured runs root using the existing workflow.

## Inference and export

```python
from pathlib import Path
import torch
from terrain_higan.projects.scale_invariant_upscaler.export import load_generator

model = load_generator(Path("data/models/scale_invariant_upscaler/latest/generator.pt"))
patches = torch.randn(3, 1, 5, 5)  # globally normalized elevations
noise = torch.randn(3, 1, 15, 15)
z_levels = torch.tensor([8, 9, 10])
with torch.inference_mode():
    refined = model(patches, noise, z_levels)  # [3, 1, 10, 10]
```

For model-space diagnostics, `model.forward_with_residuals(patches, noise, z_levels)`
returns `(refined, raw_residuals)`, each shaped `[B,1,10,10]`.
The required level tensor has dtype `torch.long` and must be on the same device
as the patches. Previews retain each sample's zoom calibration, including recursive previews.

PT2 and ONNX accept `patches [B,1,5,5]`, `noise [B,1,15,15]`, and int64
`z_levels [B]`, returning `elevation_normalized [B,1,10,10]`. Batch size is dynamic,
and each row can select a different calibrated zoom. Export metadata lists the
supported levels; only registered levels may be passed to exported models.
The residual critic has three spatial inputs and one shared mean context value.
The mean-only generator and critic require fresh training.
Training state records `critic_type="paired_residual"`.
The checkpoint and `generator.json` capture architecture, reconstruction, and
training elevation calibration.
The training config, generator checkpoints, and export metadata record selected
levels. Standalone `export_generator` calls can supply `training_z_levels`;
omitting it records unknown provenance instead of assuming training levels.
Export validates eager/PT2/ONNX parity, including flat inputs and multiple batch
sizes, using a CPU copy. Do not call `.eval()` on
modules returned by `torch.export.load(...).module()`.

## Validation

```sh
python -m pytest tests/projects/scale_invariant_upscaler
python -m pytest tests/projects/scale_invariant_upscaler -m export
python -m pytest tests/projects/scale_invariant_upscaler -m cuda
```

Tests use synthetic data and temporary artifacts, not developer datasets. CUDA
checks require an explicitly selected CUDA host. Training quality and higher-zoom
generalization require a full experiment; these tests check mechanics.
