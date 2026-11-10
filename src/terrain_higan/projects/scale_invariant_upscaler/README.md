# Scale invariant patch upscaler

One shared model learns 5×5 → 10×10 terrain refinement from real patches at
configured zoom levels, defaulting to z10 only. Physical 10×10 levels z7–z10
are supported through `--z-levels`. Exactly flat real candidates are removed before selection at each
level. Patches with any nonzero variation are retained, even if average pooling
removes that variation. Each training batch has equal counts from the selected
levels, selected with capped inverse-PDF weights to approximately balance patch
means within each level. Inputs are 2×2 average-pooled real targets. This
experiment is independent of the existing map-upscaler chain.

The network receives a patch standardized by its own mean and population standard
deviation, one 15×15 Gaussian noise channel, and the original mean. Pixel-unshuffle
by three losslessly packs noise into nine 5×5 channels. Those channels and the
terrain patch form one 10-channel 5×5 input to a single context encoder. Mean
conditions its first context-aware convolution. Standard deviation and zoom are never
inputs to learned generator layers.

| Branch | Layers | Spatial sizes | Final channels |
|---|---|---|---:|
| Joint context | Context-aware `c64/k3`, then `c128/k3 c32/k1` | 5→3→1→1 | 32 |
| Residual decoder | Context-aware `c64/k3`, then `c64/k3 c16/k1 c16/k2 c4/k1 c1/k1` | 15→13→11→11→10→10→10 | 1 |

The decoder concatenates the nearest-upsampled normalized terrain, the original
15×15 noise, and an x/y coordinate mesh spanning [-2, 2]. Its first convolution
uses the encoded 32-value context. There is no padding or noise interpolation.
All convolutions have unit stride and dilation;
every input and intermediate spatial cell contributes to its context output.
All convolutional channel reductions use 1×1 kernels and decrease by at most 4×.

The model predicts a linear 10×10 residual, centers it separately per patch,
and reconstructs elevations using the original input std:

```text
normalized = (input - mean(input)) / max(std(input), 1e-12)
residual = decoder(normalized, mean(input), noise)
centered_residual = residual - mean(residual, spatial_dims)
output = nearest_upsample(input) + centered_residual * std(input)
```

There are no mean-adjustment or std-scale heads. Residual sums are zero to
floating-point precision, preserving the mean and sum of the upsampled baseline.
The 10×10 output sum is four times the 5×5 input sum. Residual amplitude/std is
unconstrained: no unit-std loss or further residual normalization is applied.
The soft 2×2 parent-mean loss divides each pooled-output error by that input
patch's population std, floored at `1e-12`, before squaring and averaging.
This penalizes relative drift consistently across terrain scales. The input
target and normalization denominator are detached; gradients act on generated
output. Individual parent means are not hard-corrected.

Epsilon only protects normalization denominators. Reconstruction uses the
original elevation baseline, avoiding a normalization round trip for tiny
variation. All patches use the same formulas, including flat patches. There are
no per-level patch-stat divisors, stats-derived clipping, or sinh/asinh transforms.
Input/output elevations use the existing global z0-normalized linear units.

The critic compares each generated patch directly with the real 10×10 target
whose pooled 5×5 patch produced that sample. Each row contains both patches as
two spatial channels, each standardized by its own moments, plus their actual
means and natural-log stds as four scalar context values. The critic uses
`log(max(std, 1e-12))`, retaining gradients through generated stds above the
floor and keeping flat-patch logs finite. Patch normalization and generator
reconstruction still use linear std. A fresh independent coin flip
swaps the two slots in each row, moving pixels and scalar context together.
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
Real tensors are detached; generated pixels and both slot positions' generated
moment context retain generator gradients. Hyperplanes compare standardized
real/generated patches using fresh random unit directions. Scores are raw dot
products with no projection centering or std scaling. The generator combines
adversarial loss, sorted hyperplane-score MSE, and the configurable parent-mean
loss comparing `avg_pool2d(output, 2)` against the 5×5 input in input-std units.

Each batch of matched pairs uses one critic forward pass. Separate
`torch.autograd.grad` calls select each model's parameter gradients before either
optimizer updates its weights. Generated pixels and std retain generator
gradients; critic parameters stay trainable throughout. Training obtains output
and centered residual diagnostics from one `forward_with_residuals` call. Public
forward and exports return only the reconstructed patch.

## Training

Use the configured CUDA environment. Supply 10×10 shards under
`<data>/datasets/etopo2022/15s/zN/10x10/` and mean PDFs under
`<data>/stats/zN/patch_mean_pdf.pt` for each selected level, plus shared z0
elevation calibration. Unselected levels need no data or PDFs. Model construction
and checkpoint inference do not read calibration files; the training loader and
terrain-color previews use global z0 calibration. See
[environment setup](../../../../docs/environment.md).

```sh
python -m terrain_higan.projects.scale_invariant_upscaler.train --device cuda:0
# Mix levels in equal proportions instead of training on z10 alone:
python -m terrain_higan.projects.scale_invariant_upscaler.train --device cuda:0 --z-levels 8 9 10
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
to the previous successful run. Parity tolerances are unchanged.

TensorBoard uses the existing map-upscaler loss/score conventions:
`loss/generator_hyperplane`, `loss/generator_parent_mean`,
`loss/generator_parent_mean_weighted`. Pair scores use `scores/critic_pair`;
`scores/critic_pair_margin` orients each score so positive always prefers the
real member, regardless of slot order. `scores/critic_pair_accuracy` reports
the fraction of correctly identified real slots. These replace the unary
`scores/critic_real` and `scores/critic_fake` distributions. Loss components have scalar and histogram summaries;
Total losses remain scalars.
Parent-loss histograms use the same std-normalized errors as their scalar losses.
The `preservation/parent_errors` diagnostic remains in global elevation units.
Centered residuals and their per-patch moments use
`residuals/normalized`, `residuals/means`, `residuals/sums`, and `residuals/stds`.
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
with torch.inference_mode():
    refined = model(patches, noise)  # [3, 1, 10, 10]
```

PT2 and ONNX accept `patches [B,1,5,5]` and `noise [B,1,15,15]`, returning
`elevation_normalized [B,1,10,10]`. Only batch size is dynamic. Checkpoint format
version 5 records the joint context encoder with packed 15×15 noise; earlier
checkpoints require retraining.
The paired critic has its own new architecture and requires a fresh critic;
generator checkpoint and inference contracts are unchanged by paired training.
Training state records `critic_type="paired_patch"`.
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
