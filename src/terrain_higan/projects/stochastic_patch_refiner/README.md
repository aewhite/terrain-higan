# Stochastic patch refiner

This independent project learns plausible 10×10 terrain refinements from a 5×5
parent, its mean elevation, and independent Gaussian noise. Training uses only
real z10 ETOPO patches. The exported generator is a fixed reference resource for
future high-zoom patch training; it does not alter the existing scale-invariant
upscaler or map-upscaler chain.

## Training

Use the configured interpreter on a selected CUDA host. Generate the shared z0
normalization and z10 mean PDF first if they are not already available:

```sh
python -m terrain_higan.etopo.generate_dataset_stats 0
python -m terrain_higan.etopo.generate_dataset_stats 10
python -m terrain_higan.projects.stochastic_patch_refiner.train --device cuda:0
```

Training reads `<data>/datasets/etopo2022/15s/z10/10x10/shard-*` and
`<data>/stats/z10/patch_mean_pdf.pt`. The `terrain_higan.paths` roots and local
overrides apply. `--base-dir` selects the shard root, and `--analysis-dir` selects
the PDF root. The model does not read z10 patch/residual divisors. Shared z0
normalization remains the linear elevation unit at the loader and inference
interfaces; internal normalization is calculated separately for every parent.

Capped inverse-PDF selection balances target means approximately. Random square
symmetries are applied before pooling the target into its parent. Flat targets
and targets whose pooled 5×5 parent is flat are excluded before selection. If too
few eligible examples remain, increase `--candidates-per-batch`. Training and
held-out evaluation use nonflat pairs to measure stochastic detail.

Useful controls include `--num-steps`, `--candidates-per-batch`,
`--patches-per-batch`, `--learning-rate`, `--scalar-learning-rate`, `--hyperplane-loss-weight`,
`--log-every-steps`, `--image-every-steps`, and `--checkpoint-every-steps`.
Run `--help` for all settings. A run name identifies a new artifact directory;
existing model-run directories are not overwritten.

## Model and losses

Each patch is transformed with `asinh(2 * (patch - mean) / s)`, where `s`
is the patch's population standard deviation (`correction=0`) floored at the
dtype's epsilon. The scalar features are `[mean, log(s)]`, with the underlying
statistics measured in shared z0 elevation units. Training computes the parent
statistics once and passes them to the generator and critic. Public inference
accepts the actual parent mean as `[B, 1]` and computes the parent std once.

The context network concatenates the transformed parent and all nine noise
channels at 5×5, then uses `deep_conv2d` with `c128/k3 c64/k3 c32/k1`:

```text
[B, 10, 5, 5] -> [B, 128, 3, 3] -> [B, 64, 1, 1] -> [B, 32, 1, 1]
```

Concatenating mean/log-std gives 34 channels at 1×1. A pointwise 34→16 convolution
and LeakyReLU produce the learned `[B, 16]` context for the first spatial layer.
This gives every generated pixel access to the whole coarse patch and noise field.

The spatial generator has four 15×15 input channels:

- Nearest-neighbor 3× expansion of the transformed 5×5 terrain.
- Nine 5×5 independent Gaussian noise channels mapped losslessly to one 15×15
  channel by `PixelShuffle(3)`. `PixelUnshuffle(3)` reverses this mapping.
- Two fixed coordinate channels: x runs from −1 to 1 across columns and y runs
  from −1 to 1 down rows. They identify absolute position within the patch.

A 16-context-channel-aware 3×3 convolution produces 256 channels at 13×13. The `deep_conv2d`
tail uses `c128/k3 c64/k2 c16/k1 c4/k1 c1/k1`, reaching 11×11 and then 10×10.
All convolutions are valid (no padding); hidden activations are LeakyReLU and the
last convolution is linear. The coordinate grid is a model buffer, so it follows
the model's device/dtype and is captured in exports.

Raw decoder outputs pass through the shared learned `ScaledSinh` response.
A linear head sees the learned context and parent scalars and predicts one
log scale per patch, initialized to zero. Reconstruction uses the exponential
of that log scale and corrects the 2×2 means in linear space.

```text
prediction = nearest(parent) + center_2x2(exp(log_scale) * ScaledSinh(raw)) * std(parent)
```

The final multiplication uses the raw parent std. Each generated 2×2 block
averages to its parent cell, within floating-point precision.

The critic receives the normalized 10×10 candidate alongside the nearest-expanded
normalized 5×5 parent. Each spatial input uses its own patch statistics. The
critic's context-aware convolution receives the candidate and parent mean/log-std
pairs, so it can compare their relief scales after local normalization.

Training combines symmetric ELU adversarial objectives with sorted random
hyperplane projections of the same normalized candidates supplied to the critic.
Critic mean-score and L1 penalties stabilize its scores. Generator and critic
gradients are assigned separately.

## Artifacts and frozen use

Artifacts live under `<models>/stochastic_patch_refiner/<run>/`, with TensorBoard
events under `<runs>/stochastic_patch_refiner/<run>/`. Model artifacts include:

- `generator.pt`: self-contained, versioned inference weights and metadata.
- `generator.pt2`: dynamic-batch PyTorch exported program.
- `generator.json`: shapes, units, noise convention, patch normalization, context,
  and reconstruction rule.
- `training_config.json` and `patch_mean_pdf.pt`: normalization/sampling provenance.
- `training_state.pt`: periodic/final generator, critic, optimizer and RNG state
  for inspection or future continuation tooling; the trainer currently starts
  fresh runs.

Eager weights and training state are saved periodically and at the final step.
PT2 parity and parent preservation are checked before training and at final
export. `latest` advances only after final export succeeds.

Adam uses `--scalar-learning-rate` for the two response log scales. New runs
reuse these values from `<models>/stochastic_patch_refiner/scalar_parameters.json`
and initialize the remaining weights and optimizer state afresh. If the cache
is missing, training seeds it from the newest compatible refiner checkpoint.
The cache records finite values at checkpoint intervals and on exit, including
Ctrl+C.

```python
import torch
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator

model = load_generator("data/models/stochastic_patch_refiner/latest/generator.pt")
# parent: nonflat [B, 1, 5, 5], in shared z0-normalized elevation units.
mean = parent.mean((2, 3))
with torch.no_grad():
    noise = torch.randn(len(parent), *model.noise_shape, device=parent.device)
    reference = model(parent.detach(), mean.detach(), noise)
```

Pass `device=` when loading for CUDA inference. The loader disables parameter
gradients and returns an ordinary evaluation-mode module. The checkpoint embeds
normalization; no local training statistics or critic are needed. A consumer can
pass `expected_normalization={"mean_m": ..., "std_m": ...}` to reject incompatible
units. Disabling parameter gradients does not disable gradients through inputs:
use `torch.no_grad()` for detached training references as shown above.

For PT2, use `torch.export.load(path).module()` under detached inference; do not
call `.eval()` on that exported module. Inputs have the same order as the eager
model: `(parent, mean_context, noise)`.

This is a z10-trained conditional detail prior whose output amplitude scales
with each parent's standard deviation. It has no explicit z11+ scale-extrapolation
rule. Checkpoint format **6** records the learned output response and canonical
patch normalization. Retrain with the current refiner to produce format-5 weights.

## Diagnostics and held-out evaluation

TensorBoard records separate generator/critic/hyperplane losses, candidate and
score histograms, and parent-preservation error. At the image cadence it also
records paired real/generated probe-value histograms (`probes/0/real`,
`probes/0/generated`, etc.) and two comparison figures: locally scaled
elevations and signed residuals relative to the parent. Corresponding real and
generated columns share a fixed real-derived scale, so subtle detail is visible
without hiding amplitude differences. Fixed parents and two fixed noise draws
make previews comparable across steps.

See the [TensorBoard output guide](TENSORBOARD.md) for every tag, its cadence,
units, formulas, and interpretation. These measurements do not establish trained
quality by themselves.

Evaluate on a separately held-out shard root, using CPU or a selected CUDA device:

```sh
python -m terrain_higan.projects.stochastic_patch_refiner.evaluate \
  data/models/stochastic_patch_refiner/latest/generator.pt \
  --base-dir data/held_out_etopo2022/15s \
  --device cpu --output runs/stochastic_patch_refiner/held_out.json
```

The report compares real/generated residual RMS, slope RMS, and all 10×10
residual DCT power coefficients. It also reports parent error and diversity from
two independent refinements per parent. Evaluation uses saved normalization and
natural held-out frequencies without augmentation or inverse-PDF selection.
It excludes flat targets and flat pooled parents, includes partial final batches,
and reports the number evaluated and how many scanned examples were excluded.
Choose held-out terrain independently of the training population; the command
does not create a spatial split or establish source independence automatically.

Tests live in `tests/projects/stochastic_patch_refiner/`:

```sh
python -m pytest tests/projects/stochastic_patch_refiner
python -m pytest tests/projects/stochastic_patch_refiner -m export
python -m pytest tests/projects/stochastic_patch_refiner -m cuda
```
