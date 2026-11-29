# High-zoom patch generator

Project 2 generates terrain directly from noise and mean elevation. A 34×34
random field produces an 18×18 valid map, from which training samples a random
10×10 patch. One critic and random hyperplane projections compare its pooled
5×5 structure with predecessor-map crops. A separate conditional critic compares
its detail with a refinement of that same parent from the frozen Project 1 model.
A second independent hyperplane stage compares the full generated 10×10 crop
with that teacher output.

This learns statistical compatibility with the preceding zoom level. It does
not align output to a particular parent map or recover measured z11+ terrain.

## Train one level

Prerequisites are shared z0 elevation normalization, materialized predecessor
maps, and a trained refiner checkpoint compatible with the installed
`stochastic_patch_refiner` architecture. No z11+ ETOPO shards or per-level zN
dataset calibration are needed.

```sh
python -m terrain_higan.projects.high_zoom_patch_generator.train \
  --z-level 11 --device cuda:0 \
  --predecessor-dir data/maps/z10 \
  --refiner-path data/models/stochastic_patch_refiner/z10/latest/generator.pt
```

Training requires a selected CUDA host and an explicit device index. Inference,
map materialization, and the calibration helper also support CPU. Paths default
through `terrain_higan.paths` and personal overrides, as in the other projects.

Important controls are `--patches-per-batch`, `--candidates-per-batch`,
`--calibration-samples`, `--num-steps`, `--learning-rate`, and the individual
`--coarse-loss-weight`, `--hyperplane-loss-weight` (coarse probes),
`--fine-hyperplane-loss-weight`, `--detail-loss-weight`, and
`--mean-loss-weight`, plus `--raw-std-loss-weight`. Run `--help` for all options. Each run starts fresh and gets
its own directory; an existing model-run directory cannot be overwritten.

The default z11 predecessor directory is `<data>/maps/z10`. At z12 and beyond,
the default is `<data>/high_zoom_patch_generator/maps/z(N-1)`. Override it with
`--predecessor-dir` when choosing a different source. Training and generated maps
are kept separate from the existing map-upscaler workflow; the main chain entry
point is not changed.

## Predecessor pipeline and calibration

Map pools contain sorted `maps_*.npy` files with shape `[B,1,H,H]` and float32
elevations already in **shared z0-normalized linear units**, not raw meters.
`--source-map-size` defaults to 32 and must match H. The shared memmap reader
retains its file/sample cursor across batches, wraps at the end of the pool, and
does not load the whole pool into RAM.

At startup, calibration reads a configured number of maps sequentially and
draws one uniform random 5×5 crop from each using an independent fixed seed.
Flat crops are retained. Startup fits a mean PDF and one fixed divisor `d`
satisfying approximately `population_std(asinh((crop - mean(crop)) / d)) = 1`
on those actual 5×5 samples. Only mean control uses this divisor; critic inputs
come from the generator, while projection-loss units come from real-batch
projection stds. An entirely flat calibration pool cannot supply this divisor.

Each training step reads a fresh candidate batch, samples 5×5 crops including
flats, and uses the shared capped inverse-PDF selector to approximately balance
means. Square rotations/reflections augment selected references. Each selected
reference supplies one generator mean context and two independent generated
maps at that exact context. The first supplies one random 10×10 crop for critic
and probe comparisons; the second supplies the independent mean-control draw.
Crop starts cover 0–8 in both axes, including odd and even phases.
Overlapping crops are not forced to mean the supplied context exactly.

Newly materialized pools have `metadata.json`; the trainer verifies their zoom
and elevation normalization. Existing pools without metadata are accepted under
the documented shared-z0-unit convention, and that assumption is recorded in
provenance. Each run records predecessor filenames/sizes/timestamps, source
metadata when available, calibration seed/count/divisor, and the resolved
refiner checkpoint path and SHA-256.

## Models and objectives

The main generator uses valid convolutions with a **17×17 receptive field**:

1. A mean-conditioned 3×3 convolution maps noise to 32 channels.
2. `deep_conv2d` layers `c64/k3/d3 c128/k3/d2` build spatial context.
3. A centered local noise path is concatenated with those 128 context channels.
4. `c64/k3 c16/k3 c4/k1 c1/k1` produces the scalar terrain deviation.
5. Reconstruct with `mean_context + exp(output_scale) * sinh(raw * exp(sinh_scale))`.
   Both log scales are learned scalars initialized to zero (unit multipliers).
   No predecessor divisor or zN output calibration enters this transform.

The total shrink is 16: eight noise cells per side. All output cells have full
context. There is no spatially global recentering or absolute coordinate grid,
so matching noise/context crops produce matching overlapping output tiles.
The unscaled raw output has a training target of population std 1 within each
generated map. This fixes the network's internal spread while `sinh_scale`
controls nonlinear tail expansion and `output_scale` controls overall amplitude.
Both scales learn through the critic and hyperplane objectives. For small sinh arguments
their effects overlap. The std target applies before either scale and before `sinh`.
The final scaled deviation has an expected zero-mean target at each context.
For each requested mean, independent maps give errors `e1` and `e2`; the mean
objective is `mean((e1 / d) * (e2 / d))`, in the fixed predecessor-relative
units used for mean guidance. Independence gives
`E[e1 * e2 | context] = E[e | context]²`, without
penalizing the finite maps' sampling variance. Different contexts are paired
separately, so opposite conditional biases do not cancel in expectation.
For this mean-control branch only, raw predictions are decoded with detached
`sinh_scale` and `output_scale`. Its values still measure the post-sinh physical
mean error, while its gradients correct the raw network's bias without directly
shrinking either amplitude scale. The ordinary generator output and both
hyperplane paths keep their amplitude gradients live.
The estimator can be negative on an individual batch. Both maps also contribute
to the raw-std target. These are training targets, not exact normalization
operations during inference.
There is no final clipping based on extrapolated zN elevation bounds.

Both critics use the inverse of the generator's deviation transform:

```text
model_space(deviation) = asinh(deviation / exp(output_scale)) / exp(sinh_scale)
```

The same detached snapshot of the generator's learned log scales applies to
both populations throughout a training step. Critics have no independent
normalization scales. Detaching the scales avoids cancelling the generator's
amplitude gradients through the inverse; generated terrain remains differentiable.
The transform is invertible and preserves amplitude differences. It removes the
extra parent-std amplification of tiny detail, but does not impose a minimum
detail size a critic can distinguish.

The **coarse critic** accepts 5×5 patches transformed with
`model_space(patch - mean(patch))`, plus their actual scalar mean. A 3×3
context-aware layer and a `deep_conv2d` tail produce unrestricted scores. Shared
`RandomHyperplanes(patch_size=5)` compares these coarse populations. A separate
`RandomHyperplanes(patch_size=10)` compares **full 10×10 generated patches with
the teacher's full 10×10 output**, rather than residual-only patches. Each
population is centered by its own patch mean in linear elevation units before
applying the generator's inverse transform. Neither patch std nor generated
projection std is independently normalized away.

For each stage and probe, the detached reference-population projection mean
and population std standardize both populations:

```text
reference_z = (reference_projection - reference_mean) / reference_std
generated_z = (generated_projection - reference_mean) / reference_std
loss = sorted_hyperplane_loss(generated_z, reference_z)
```

Coarse references are real predecessor 5×5 crops; fine references are frozen
teacher 10×10 outputs. Moments are computed in float64. Every varying reference
direction has mean 0 and std 1, even if its original values are tiny. Exactly
constant reference directions stay zero and use `1e-4` as the comparison scale.
Generated values approach the reference distribution through training; their
mean and std are not forced to match by preprocessing. Both losses use the
exact same standardized tensors logged as probe histograms. Matching probes
remains a marginal constraint, not proof of matching every mean band.

The **detail critic** accepts the live 10×10 residual
`candidate - nearest(avg_pool2d(candidate, 2))`, plus the shared parent's
centered spatial structure. Pooling remains differentiable in the residual
channel, so fine feedback has zero gradient along each 2×2 block's mean.
Parent structure and scalar conditioning are detached. Both channels
use `model_space` without division by parent std. Scalar context contains the
parent's actual mean and `log1p(std(model_space(parent - mean(parent))))`.
The latter is zero for a flat parent and remains finite without a std floor.
Its own context-aware convolution and deep tail are separate from the coarse
critic and from the refiner's training critic.

For detail references, the pooled generated patch is detached, its actual mean
is computed, and fresh independent refiner noise is drawn. The refiner is frozen
and inference runs under `torch.no_grad()`. The detail critic's parent/context
branch is also detached; the generated residual and its own pooled baseline
remain differentiable. Each
critic is trained with the shared symmetric ELU objective and score-center/L1
regularization. Only explicitly selected parameter gradients reach each optimizer.

The main generator objective is:

```text
w_coarse * coarse_adversarial
+ w_hyperplane * coarse_standardized_sorted_projection_loss
+ w_fine_hyperplane * fine_standardized_sorted_projection_loss
+ w_detail * detail_adversarial
+ w_mean * mean((mean_error_1 / d) * (mean_error_2 / d))
+ w_raw_std * mean((population_std(raw, spatial_axes) - 1) ** 2)
```

No pixelwise loss forces a generated patch to equal one random refiner sample.
The refiner supplies a conditional distribution, not a paired reconstruction.
Its current parent-relative amplitude rule is used directly; no extra zoom
extrapolation of fine-detail amplitude is introduced here.

Generator checkpoints and export metadata use format version 3, including both
learned scales in the weights. Earlier fixed-output-scale and single-scale
checkpoints use a different reconstruction and must be retrained rather than
loaded as this model.

A generated parent can be flat, as can real predecessor references. Such rows
receive an expanded-parent detail reference without invoking
the refiner. Critic normalization needs no special flat-parent scale or fallback.
Coarse adversarial/projection losses continue
to penalize missing structural variation. Monitor the logged flat fraction.

## Artifacts and standalone inference

Artifacts live at `<models>/high_zoom_patch_generator/zN/<run>/`; TensorBoard
events live at `<runs>/high_zoom_patch_generator/zN/<run>/`.

- `generator.pt`: versioned weights, learned scales, z0 normalization,
  mean-context PDF, and reference provenance. Loading it needs no refiner or maps.
- `generator.pt2`: PyTorch export with dynamic batch and spatial dimensions.
- `generator.json`: geometry, shapes, units, mean policy, and provenance.
- `calibration.pt`, `training_config.json`, `provenance.json`: reproducible
  sampling/calibration and resource information.
- `training_state.pt`: periodic/final generator, both critics, three optimizer
  states and RNG state, for inspection or future continuation tooling.

Eager weights/state are saved periodically and on the final step. Export parity
is checked before training and after the final checkpoint. `zN/latest` advances
only after final export succeeds. The training CLI currently starts fresh runs.

```python
import torch
from terrain_higan.projects.high_zoom_patch_generator.export import load_generator

model = load_generator("data/models/high_zoom_patch_generator/z11/latest/generator.pt")
normalization = model.elevation_normalization
mean = torch.tensor([[(1000.0 - normalization["mean_m"]) / normalization["std_m"]]])
with torch.inference_mode():
    terrain = model(torch.randn(1, 1, 34, 34), mean)  # [1,1,18,18]
```

The public inputs are `(noise, mean_context)`. Mean context has shape `[B,1]`.
For H×W output, supply `[B,1,H+16,W+16]` noise. Exported inputs have a minimum
size of 26, giving at least 10 output pixels per axis. PT2 modules loaded via
`torch.export.load(path).module()` must not receive `.eval()` calls; run them
under inference mode.

## Materialize maps for the next level

```sh
python -m terrain_higan.projects.high_zoom_patch_generator.generate_maps \
  data/models/high_zoom_patch_generator/z11/latest/generator.pt \
  --device cuda:0 --total-samples 1048576 --map-size 32 \
  --output-dir data/high_zoom_patch_generator/maps/z11

python -m terrain_higan.projects.high_zoom_patch_generator.train --z-level 12 --device cuda:0
```

Materialization samples mean contexts from the saved predecessor mean PDF and
uses a reproducible seed. It requires an empty output directory and writes a
new pool plus normalization/zoom/checkpoint metadata. Default map size is 32,
using 48×48 noise; an 18×18 pool is also possible with matching
`--source-map-size 18` in the subsequent trainer. CPU materialization is supported.

## TensorBoard outputs

At `--log-every-steps`, scalar tags include:

| Tag | Meaning |
| --- | --- |
| `loss/generator` | Weighted sum of the six main-generator objectives. |
| `loss/coarse_generator`, `loss/detail_generator` | Unweighted ELU adversarial objectives against the respective critics. |
| `loss/coarse_hyperplane` | Unweighted sorted-projection MSE between pooled generated 5×5 and real predecessor 5×5, using shared real-projection mean/std normalization. |
| `loss/fine_hyperplane` | Unweighted sorted-projection MSE between full generated 10×10 and full teacher 10×10, using shared teacher-projection mean/std normalization. |
| `loss/mean_control` | Unbiased independent-pair estimate of squared conditional mean bias divided by `d²`. May be negative for one batch. |
| `loss/raw_std` | Mean squared distance of each map's unscaled raw population std from 1, before its weight. |
| `generator/raw_std` | Mean raw std over both independent draws at each context; target 1. |
| `generator/deviation_mean` | Average final scaled deviation mean over both draws in shared z0 units; target 0. Opposite conditional biases can cancel in this diagnostic; the paired loss addresses each context. |
| `generator/map_mean_rms` | RMS map-mean error over both draws in shared z0 units. Includes natural sampling variation; diagnostic only. |
| `generator/sinh_scale`, `generator/sinh_multiplier` | Learned log scale and its positive multiplier inside `sinh`, before this step's update. |
| `generator/output_scale`, `generator/output_multiplier` | Learned log scale and its positive multiplier applied to the sinh output, before this step's update. |
| `loss/coarse_critic`, `loss/detail_critic` | Each critic's complete objective. |
| `loss/{coarse,detail}_critic_adversarial` | Adversarial component of that critic's loss. |
| `loss/{coarse,detail}_critic_center`, `loss/{coarse,detail}_critic_l1` | Unweighted score regularizers. |
| `preservation/teacher_parent_max_error` | Largest difference between pooled teacher output and its supplied parent, in shared z0 units. |
| `sampling/generated_flat_fraction` | Fraction of generated pooled patches that required the flat-parent fallback. |

At the same cadence, `scores/coarse_real`, `scores/coarse_generated`,
`scores/detail_reference`, and `scores/detail_generated` show critic-score
histograms. Scores are unrestricted, not probabilities. `coarse/reference_means`,
`coarse/generated_means`, `coarse/reference_stds`, and `coarse/generated_stds`
compare actual coarse population moments in shared z0 units.

At `--image-every-steps`, probe histograms show the exact standardized values
used in the losses:

- `probes/coarse/{index}/real` and `probes/coarse/{index}/generated`.
- `probes/fine/{index}/teacher` and `probes/fine/{index}/generated`.

Each varying real/teacher reference distribution has mean 0 and population std
1. Generated distributions share that reference normalization, so differences
in means or spreads show a mismatch. Exactly flat reference directions have
std 0. The two stages draw independent directions each training step, so compare
populations at the same step/index rather than treating an index as a persistent
feature.

Image previews use fixed noise, mean contexts, crop coordinates, and refiner noise:

- `images/generated_terrain`: absolute-elevation views of whole generated 18×18 maps.
- `images/generated_patches_normalized`: full selected 10×10 preview crops,
  shown as `2 * asinh((patch - mean(patch)) / std(patch))` with population std.
  Each row is normalized independently to reveal its terrain shape, and is
  labeled with its actual mean and std in meters. Flat patches show neutral
  gray. This view includes coarse structure and fine detail; it is not a
  residual-only view. Its independent contrast removes amplitude differences,
  so use the std labels and comparison panels to assess physical amplitude.
- `images/coarse_structure_comparison`: columns labeled **Predecessor terrain**
  and **Generated terrain, pooled**. The selected predecessor 5×5 patch and the
  generated patch's 5×5 pooled structure are each centered by their own mean.
  Both columns use the predecessor patch's maximum absolute deviation as the
  display range, so even very low-relief references have visible contrast while
  underpowered generated structure remains visibly weaker.
  Their mean contexts correspond, but they are not pixelwise reconstruction pairs.
- `images/fine_detail_comparison`: columns labeled **Frozen refiner detail** and
  **Main generator detail**. Both have the same expanded parent subtracted and
  use the frozen refiner residual's maximum absolute value as their shared
  display range. Residual means are retained. Blue means negative, white zero,
  red positive.

Comparison panels use linear elevation/residual units with a shared reference
range per row. Each row labels that range and both stds in meters. If the
reference is exactly flat, its generated counterpart supplies the labeled
range; an entirely flat pair stays neutral. Values beyond the reference range
saturate. These contrast choices are independent of the critic normalization
and learned generator scales. They preserve amplitude comparisons within a row;
use the meter labels to compare physical amplitude across rows or steps.

The full-patch view retains its `2 * asinh` transform and ±3 display range.
All three panels use nearest-neighbor rendering and the same fixed
preview crop positions and example order, so corresponding rows can be compared
across panels and training steps.

Preview examples come from training, not a held-out source. Training score/probe
metrics describe the current batch before its update; previews use updated
weights. Local statistics alone do not establish larger-scale drainage or
geological coherence. No trained terrain-quality claim follows from the tests.

## Verification

```sh
python -m pytest tests/projects/high_zoom_patch_generator
python -m pytest tests/projects/high_zoom_patch_generator -m export
python -m pytest tests/projects/high_zoom_patch_generator -m cuda
```

The suite checks geometry/tile consistency, crop phases, amplitude sensitivity,
map sampling/provenance, frozen-reference isolation, gradient ownership, safe
publication, CUDA training, export parity, and standalone map materialization.
