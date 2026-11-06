# Elevation-conditioned ETOPO patch generator

Train a separate generator and critic for any level from z0 through z20:

```sh
python -m terrain_higan.projects.patch_generator_etopo.train --z-level 0 --device cuda:0
```

Training requires CUDA, the level's physical shards (z10 shards for synthetic
z11-z20), and these artifacts from `terrain_higan.etopo.analyze_patches`:

```text
data/analysis/zN_patch_mean_pdf.pt
data/analysis/zN_patch_hyperplanes.pt
```

The probe export supplies the patch-deviation divisor, including the fitted z0
divisor. It must match the training level, patch shape, and universal elevation
normalization. Synthetic targets use the existing mean-preserving z10 deviation
scales. Re-run analysis after changing preprocessing; do not mix artifacts fitted
with different normalization settings.

Each selected real patch supplies its mean elevation as the generator condition.
Before training, each selected real patch independently receives one of the eight
quarter-turn rotation/reflection orientations, preserving its pixel values and mean.
Selection uses capped inverse patch-mean density, approximating uniform sampling
by elevation. Independent standard-normal noise has shape `[B,1,H+4,W+4]`.
Two coordinate channels span [-2, 2], including endpoints: x increases across
columns and y increases down rows. Both generator branches receive the same
noise and coordinates as `[B,3,H+4,W+4]`.

The context encoder begins with an elevation-conditioned `ContextAwareConv2d`
and uses valid convolutions to reach `[B,C,1,1]`. Flattening produces one context
vector per patch; concatenating elevation produces `[B,C+1]`. Defaults are:

| Target patch size | Encoder layer specs | C |
| --- | --- | --- |
| 3 | `c64/k3 c16/k3 c4/k3` | 4 |
| 4 | `c128/k3 c32/k2/s2 c8/k3` | 8 |
| 6 | `c128/k3 c32/k2/s2 c32/k3 c12/k2` | 12 |
| 8 | `c128/k3 c64/k2/s2 c32/k3 c16/k3` | 16 |
| 10 | `c128/k3 c64/k3/s2 c32/k3 c32/k3` | 32 |

The local generator starts with another `ContextAwareConv2d`, using that vector
as context. Its default is `c64/k3 c16/k3 c4/k1 c1/k1`: two valid 3x3
convolutions reduce the enlarged input to H×W, followed by a 1x1 tail. The final
asinh prediction has no activation; generator layers do not use spectral norm.
Each output has a direct 5x5 noise neighborhood, plus learned context from the
encoder. Context modulation starts at zero, following the shared layer's
initialization; the encoder starts receiving gradients once generator modulation
weights learn to use it.

Inverse sinh outputs are centered in elevation space before adding the requested
mean. Learned soft compression acts on residual predictions and the composed elevation patch.
Target elevations and elevation outputs use universal normalized units,
not meters. Noise remains unit Gaussian.

Training uses an ELU critic objective:
`critic_adversarial = mean(ELU(fake_scores)) + mean(ELU(-real_scores))` and
`generator_adversarial = mean(ELU(-fake_scores))`, plus MSE between independently sorted
real/generated probe-score columns (weight 0.1), and a drift loss on the per-patch mean removed
after inverse sinh: `mean((drift / patch_deviation_divisor)**2)`. Its configurable
weight defaults to 1.0. Mean correction enforces the requested patch mean before
global soft compression, while this loss penalizes the offset it would otherwise hide.
Each batch draws fresh unit-length hyperplane directions and calibrates projection
means and standard deviations on that batch's real references. Both populations
use the same directions and statistics, with a projection std floor of `1e-4`.
The analysis-exported probe count and patch-deviation divisor remain unchanged.

The critic also receives small centering and score-magnitude penalties:
`critic = critic_adversarial + critic_center_loss_weight * critic_center + critic_l1_loss_weight * critic_l1`,
where `critic_center = mean(mean(cat(real_scores, fake_scores), dim=0)**2)` and
`critic_l1 = mean(abs(cat(real_scores, fake_scores)))`.
This centers each score column across the combined real/fake batch without
penalizing their separation. Its weight defaults to 0.001 and is configurable
with `--critic-center-loss-weight`. TensorBoard logs the total as `loss/critic`,
the ELU adversarial component as `loss/critic_adversarial`, and the unweighted
centering penalty as `loss/critic_center`. The L1 term also shrinks large scores
of opposite signs that can cancel in a joint mean. Its weight defaults to `1e-5`,
configurable with `--critic-l1-loss-weight`; its unweighted value is logged as
`loss/critic_l1`. These penalties are separate from generator drift.

Useful options:

```sh
python -m terrain_higan.projects.patch_generator_etopo.train \
  --z-level 11 --device cuda:0 \
  --encoder-layer-specs 'c128/k3 c64/k3/s2 c32/k3 c32/k3' \
  --generator-layer-specs 'c64/k3 c16/k3 c4/k1 c1/k1' \
  --candidates-per-batch 16384 --patches-per-batch 512 \
  --hyperplane-loss-weight 0.1 --drift-loss-weight 1 \
  --num-steps 250000 --minimum-steps 50000 --loss-lookback-steps 10000
```

Use `--base-dir`, `--analysis-dir`, `--model-dir`, and `--run-root` to override
configured project-relative artifact paths. `--critic-layer-specs` supplies a
quoted string of `cCHANNELS/kKERNEL[/sSTRIDE][/dDILATION]` entries. The first entry becomes an
elevation-conditioned `ContextAwareConv2d`; `deep_conv2d` builds the remaining
layers, leaving the final score channels linear. Prefix fields may appear in any
order; stride and dilation default to 1, including on the context-aware layer.
Legacy positional `channels/kernel[/stride[/dilation]]` entries are also accepted;
the third positional number now specifies stride, not dilation. Spatial kernels are 3x3
or 2x2, with a 1x1 score tail and no channel reduction greater than 4x.
The selected kernels and dilations must fit the patch; spatial score maps are
allowed and every output position is retained. The critic consumes normalized
residuals directly. All critic convolutions and the context projection use
ordinary unnormalized weights; no critic layer uses spectral normalization. The
context projection starts with small nonzero weights so elevation conditioning is
active immediately. Critic weights are frozen during generator updates. Default specs are:

| Patch size | Critic layer specs |
| --- | --- |
| 3 | `c128/k3 c64/k1 c16/k1 c4/k1 c1/k1` |
| 4 | `c128/k3 c64/k2 c16/k1 c4/k1 c1/k1` |
| 6 | `c128/k3 c64/k2/s2 c16/k2 c4/k1 c1/k1` |
| 8 | `c128/k3 c64/k2/s2 c16/k3 c4/k1 c1/k1` |
| 10 | `c128/k3 c64/k2/s2 c16/k3 c4/k2 c1/k1` |

The critic flattens its final `[B,C,H,W]` map to `[B,C*H*W]`. These strided defaults
produce one score per patch at every level; custom spatial score maps are still
supported. Every score participates in the existing mean adversarial losses.
Convolution-token parsing is shared with `deep_conv2d` through
`terrain_higan.models.builders.parse_conv2d_layer_spec`.

Generators use learned soft ranges: two global bounds for z0, and four bounds
(global and residual min/max) for patch generators and upscalers. A weight-one
range MSE fits detached current real-batch extrema. Global targets are individual
pixel elevations in universal normalized units. Patch-generator residual targets
are asinh-normalized deviations from the patch mean; upscaler residual targets
are asinh-normalized differences from the real patch's nearest-upsampled 2x2
pooled parent. Bounds receive gradients only from this MSE, not other losses.
TensorBoard records `loss/clip_range`.

Soft clipping leaves the learned interval unchanged. Above the upper bound `b`,
it returns `b + s * log1p((x - b) / s)`, with a mirrored lower tail and
`s = 0.01 * (max - min)` (floored at dtype epsilon for a collapsed range).
This is monotonic, unbounded, continuous with slope one at each boundary, and
keeps out-of-range values beyond the corresponding bound. Residual compression
occurs before inverse sinh; global compression follows elevation composition.
Global compression can shift a patch's requested mean. Critic inputs are unrestricted.
The learned bounds are saved in checkpoints and exports; older checkpoints
without bound parameters initialize them from model defaults.

The default minimum is 50,000 steps, with a hard cap of 500,000 per level. At each
10,000-step boundary, compare the completed window's mean losses with the
immediately preceding, non-overlapping window. Once the minimum is reached,
continue if generator adversarial loss decreased or critic loss increased;
otherwise stop. Hyperplane and drift losses remain in the generator objective
and logs, but neither extends training on its own.
Decisions require two complete windows, and a minimum between boundaries waits
until the next complete window. Configure these with `--minimum-steps`,
`--num-steps`, and `--loss-lookback-steps`. Saved training state records the actual
completed steps, including early stops.

`--encoder-layer-specs` and `--generator-layer-specs` configure generator layouts
using the same c/k/s/d syntax. Custom encoders must end at 1x1. Generators must
start with two stride-one, dilation-one 3x3 layers and end in a 1x1 tail producing
one channel. Kernels are at most 3 and channels decrease by at most 4x per layer.
Noise always has one channel; its spatial size follows the selected patch size.

TensorBoard logs under `runs/patch_generator_etopo/zN/<timestamp>/` include
real/generated terrain previews, selected means, critic/probe scores, and
individual losses, including `loss/drift`, `drift/rms`, and `drift/rms_meters`.
The fixed preview repeats four noise patches across N target elevations, with
N controlled by `--preview-elevation-count` (default 16). Targets are equally spaced
strictly inside the selected level's mean-PDF grid bounds:
`minimum + i * (maximum - minimum) / (N + 1)` for i=1 through N. These are bounds
of the exported, KDE-padded mean-PDF range, rather than exact observed extrema.
Each row uses one elevation; columns retain the same four noise patches. All N
rows appear in both views, including when the preview contains more than 16 patches.

Every terrain preview has a companion with the `_mean_and_delta` suffix, including
real patches, generated patches, and the fixed-noise/elevation grid. In these RGB
views, red encodes the patch's mean elevation (the same fixed meter range as the
terrain palette), green encodes `asinh((patch - mean(patch)) / divisor)` mapped
from [-5, 5] to [0, 1], and blue is zero. Green is 0.5 at the patch mean, darker
below it, and brighter above it. The zoom-specific exported divisor preserves
visible detail at high zoom levels; it is identical for real and generated data.
Only display colors are clipped. Layout and tile order match the terrain view.

Models are written under `data/models/patch_generator_etopo/zN/<timestamp>/`:

- `generator.pt`: checkpoint with architecture and normalization buffers;
- `generator.pt2` and `generator.onnx`: inference exports with dynamic batch size;
- `generator.json`: input/output and preprocessing metadata;
- `patch_hyperplanes.pt`, `patch_mean_pdf.pt`: exact training calibration;
- `training_config.json` and `training_state.pt`: configuration and final optimizer/critic state.

A per-level `latest` link advances only after successful final exports. Periodic
generator checkpoints are saved during training. Export parity is checked on CPU
before training and again for the trained generator. These files do not replace
or integrate with the existing z0 generator or map-upscaler chain.

CPU inference from a checkpoint:

```python
import torch
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator

model = load_patch_generator("data/models/patch_generator_etopo/z0/latest/generator.pt")
noise = torch.randn(8, *model.noise_shape)
target = torch.zeros(8, 1)  # Universal normalized elevations, not meters.
with torch.inference_mode():
    patches, normalized_patches, drift = model(noise, target)
```

`forward` returns elevation-space patches, their corrected asinh representation,
and the differentiable mean removed before adding the target. Drift has shape
`[B,1,1,1]` and uses universal normalized elevation units. The inverse-sinh mean
correction changes the normalized representation, so asinh is recomputed from
the final soft-compressed patch to keep the critic and probe inputs consistent.

PT2 and ONNX take `noise: [B, 1, H+4, W+4]` and `target_elevation: [B, 1]` and return
`elevation_normalized: [B, 1, H, W]`. Spatial sizes and latent width are fixed per
model; a thin export wrapper keeps these inference files patch-only. Use
`torch.inference_mode()` with loaded PT2 modules; do not call `.eval()`
on them.

Existing checkpoints loaded through the Python model now apply their saved zoom's
pixel bounds. Direct `PatchGenerator` construction requires `z_level`; the checkpoint
loader supplies it from the checkpoint metadata, preserving the existing state layout.
Existing PT2/ONNX files keep their captured behavior; regenerate those exports
to include the new limits. New JSON metadata records both meter and normalized limits.

Spatial-noise checkpoints and JSON metadata use format version 2. Older dense
generator checkpoints are incompatible; train a new generator for this architecture.
Metadata records the encoder/generator specs, spatial noise shape, and coordinate
orientation and range. The coordinate grid is also saved in checkpoint buffers.

Tests:

```sh
python -m pytest tests/projects/patch_generator_etopo
python -m pytest -m export tests/projects/patch_generator_etopo
python -m pytest -m cuda tests/projects/patch_generator_etopo
```
