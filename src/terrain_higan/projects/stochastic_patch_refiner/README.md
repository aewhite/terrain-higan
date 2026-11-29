# Stochastic patch refiner

The refiner learns stochastic 2× terrain refinement from ETOPO patches at z1–z10.
Each model is trained at one zoom. The pooled parent grid is 2×2 at z1–z2, 3×3
at z3–z4, 4×4 at z5–z6, and 5×5 at z7–z10.

## Training

Use the configured interpreter on a selected CUDA host. Generate the shared z0
normalization and the target zoom's patch-mean PDF if needed:

```sh
python -m terrain_higan.etopo.generate_dataset_stats 0
python -m terrain_higan.etopo.generate_dataset_stats 1
python -m terrain_higan.projects.stochastic_patch_refiner.train --z-level 1 --device cuda:0
```

Omit `--z-level` to train z1 through z10 in order. Other training options apply
to every zoom in the run.

Training reads each selected zoom's ETOPO shards and
`<data>/stats/zN/patch_mean_pdf.pt`. It loads the fixed SI residual response
from `<data>/stats/zN/calibration.json` and generates that calibration from
the selected zoom's shards if the file is missing. `--base-dir` selects the
shard root and `--analysis-dir` selects the stats root.

The loader uses shared z0-normalized elevation units. Training adds independent
1 mm Gaussian noise to every candidate pixel before PDF-weighted selection and
pooling, so formerly flat patches participate with nonzero parent variance.
Random square symmetries preserve the target's pairing with its 2×2-pooled parent.

Useful controls include `--num-steps`, `--candidates-per-batch`,
`--patches-per-batch`, `--learning-rate`, `--hyperplane-loss-weight`,
`--parent-mean-loss-weight`, `--critic-interpolation-loss-weight`,
`--log-every-steps`, `--image-every-steps`, and `--checkpoint-every-steps`.
Run `--help` for the full list.

## Model and losses

Let `P` be the pooled parent, `s` its population standard deviation, and `T`
the full-resolution target. The SI structure is `(P - mean(P)) / s`. The
calibrated real residual is `vs * asinh(vh * (T - nearest(P)) / s)`, where
`vs` and `vh` come from the zoom's SI residual calibration.

The generator conditions on SI structure, parent mean and log standard
deviation, and nine Gaussian noise channels per parent cell. The context
encoder covers the entire parent grid. PixelShuffle(3) puts the noise on a
3× grid alongside expanded structure and two coordinate channels. Valid
convolutions produce the 2× child grid.

The decoder predicts in calibrated SI residual units. Inside the generator,
the inverse transform `sinh(prediction / vs) / vh` gives the linear SI
residual. Subtracting each 2×2 block mean preserves each parent cell on
reconstruction. During training the generator returns the refined patch,
the calibrated projected residual, and the signed mean subtracted from each
block in linear SI units. The generator loss includes the mean square of
these corrections with a default weight of 1.0.

The critic scores real and generated residuals using the same parent mean,
log standard deviation, and SI structure as context. Both populations share
one critic forward. Training uses the map upscaler's symmetric ELU
losses, mean-score and L1 penalties, and separately assigned generator and
critic gradients. Sorted hyperplane projections consume the same residual
tensor as the critic.

For pairs whose real score exceeds their generated score, a second
critic forward scores two points on the real–generated line. One point lies a
uniformly random fraction of the way from generated to real, and the other is
its mirror about the generated sample. Both points preserve each parent cell
mean by using linear SI residuals before the calibrated asinh transform. The
loss uses the detached generated score as the threshold for both points. It
penalizes scores below the threshold toward the real sample and scores above it
in the opposite direction. It averages both penalties over eligible pairs and
updates only the critic. Its weight defaults to 1.0. Set
`--critic-interpolation-loss-weight 0` to disable it.

## Artifacts and frozen use

Per-zoom model runs live under `<models>/stochastic_patch_refiner/zN/<run>/`
and TensorBoard events under `<runs>/stochastic_patch_refiner/zN/<run>/`.
Training records the calibration and z0 normalization in
`training_config.json` and copies the sampling PDF into the model run.
`training_state.pt` holds periodic and final model, optimizer, and RNG state.

`generator.pt` embeds the zoom, fixed SI response, and global elevation
normalization. The loader returns an evaluation-mode module.
`generator.pt2` supports dynamic batch size, and `generator.json` describes
the inputs and output. The per-zoom `latest` link advances after a successful
final export. Retrain older checkpoints to produce format 7.

```python
import torch
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator

model = load_generator("data/models/stochastic_patch_refiner/z10/latest/generator.pt")
# parent: [B, 1, model.parent_size, model.parent_size] in z0-normalized units
with torch.inference_mode():
    noise = torch.randn(len(parent), *model.noise_shape, device=parent.device)
    refined = model(parent, parent.mean((2, 3)), noise)
```

Eager inference and PT2 both return a single globally normalized patch tensor.
For PT2, use `torch.export.load(path).module()` under `torch.inference_mode()`.
The input order is `(parent, mean_context, noise)`. The z11+ reference pipelines
use the z10 refiner by default.

## Diagnostics and held-out evaluation

TensorBoard shows adversarial and hyperplane losses, conditioned residual and
score histograms, parent-preservation error, and fixed-parent comparisons with
two noise draws. See the [TensorBoard output guide](TENSORBOARD.md).

```sh
python -m terrain_higan.projects.stochastic_patch_refiner.evaluate \
  data/models/stochastic_patch_refiner/z10/latest/generator.pt \
  --base-dir data/held_out_etopo2022/15s \
  --device cpu --output runs/stochastic_patch_refiner/held_out.json
```

Evaluation selects the shard geometry from the checkpoint. It reports real and
generated residual RMS, slope RMS, DCT power, parent error, and diversity on
unaugmented held-out pairs with nonflat parents. It includes partial final
batches. Supply terrain held out from training.

```sh
python -m pytest tests/projects/stochastic_patch_refiner
python -m pytest tests/projects/stochastic_patch_refiner -m export
python -m pytest tests/projects/stochastic_patch_refiner -m cuda
```
