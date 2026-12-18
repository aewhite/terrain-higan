# Z0 field generator

Train the continuous field generator after generating its
[z0 dataset statistics and patch-mean PDF](../../../../docs/environment.md#dataset-statistics-and-patch-mean-pdfs).

```sh
python -m terrain_higan.projects.z0_generator.train --device cuda:0
```

Training requires CUDA. Inference and export also support CPU. Paths use the
project roots configured through `terrain_higan.paths` and local overrides.

Training uses `stats/z0/stats.json` and `stats/z0/patch_mean_pdf.pt` under
the data root. Override the PDF with `--patch-mean-pdf-path`. Hyperplane directions
and their projection moments are generated from each real training batch.

Each step loads 16,384 candidates by default from the ETOPO root
(`--base-dir`) and selects `patches_per_batch` using the
existing capped inverse-PDF weights to approximately balance patch mean elevations.
Configure the pool with `--real-candidates-per-batch`, and the weighting with
`--inverse-pdf-weight-central-fraction` and `--inverse-pdf-weight-cap-stddevs`.
The selected patches retain their original pixel elevations and supply the
critic and hyperplane losses. The elevation loss draws pixels uniformly without
replacement from the full candidate pool and from the generated fields. It
compares as many pixels per side as the selected patch batch contains.
The shared selection stage also serves upscaler training.
Real rotations and reflections are off by default. Enable the eight square
symmetries with `--augment-real-patches` (config: `augment_real_patches=True`).

The field generator uses LeakyReLU throughout its hidden layers and retains its
convolution geometry and input-noise clamp.

The generator uses responsive clipping with fixed pixel bounds measured during
dataset stats generation. The bounds use shared z0 units and are saved as
model buffers.

The forward pass hard-clamps to these bounds. Outside the range, backward passes
only gradients that move predictions inward; interior gradients pass unchanged.
There is no learned-bound MSE or `loss/clip_range`. Stats use format version 3;
regenerate calibration, rebuild predecessor maps, retrain, and re-export after
this change. Old learned-soft-clip checkpoints are incompatible.

The generator uses one stack, `c32/k5 c64/k3/d2 c128/k3/d2 c64/k3 c16/k3 c4/k1 c1/k1`.
Before each convolution after the first, it concatenates a centered crop of
the original clamped noise. Hidden layers use LeakyReLU and the final layer is linear.
Each output has a dense 17x17 receptive field.
Output dimensions remain `H-16` by `W-16`, preserving tiled-inference alignment.

Export metadata uses format version 3 and records the input-concatenation
architecture and shared z0 normalization. Train and export the full chain together;
checkpoints must contain the current architecture and fixed bounds.
The critic and hyperplanes receive five channels for each generated or reference
3×3 crop. The first channel is elevation in shared z0 units. The other four
are signed north, east, south, and west neighbor-minus-center differences.
A one-pixel replicate pad preserves patch size and gives zero differences for
missing neighbors. Training fits an asinh divisor on up to 32,768 ETOPO
patches so the four transformed difference channels have unit pooled
population standard deviation, including boundary zeros.

The critic uses plain convolutions with LeakyReLU hidden activations and a
linear score head. Hyperplanes are redrawn each batch and their projections are
standardized on its real references (projection std floor `1e-4`).
The generator combines `mean(ELU(-fake_scores))`,
sorted hyperplane-score MSE, and the existing sorted pixel-elevation loss. The
critic uses `mean(ELU(fake_scores)) + mean(ELU(-real_scores))`, score centering,
and score L1 regularization. Critic weights are not spectrally normalized.
The ELU term is logged under `loss/critic_adversarial`.
Real and generated patches share one critic forward pass. Separate
`torch.autograd.grad` calls select generator and critic parameter gradients
from their respective losses before either optimizer updates its weights.
Critic parameters remain trainable, with no second scoring pass.

Each step generates four independent 188x188 fields and randomly selects 256
non-overlapping 3x3 patches from each. The total is 1,024 fake patches and 1,024
reference patches, shared by critic and generator training. Non-overlapping
output patches can still share receptive-field noise; independent fields and
sparser selection reduce correlation. The elevation loss uses all four fields.

Configure these independently with `--generated-size`,
`--generated-images-per-batch`, and `--patches-per-batch`. Counts must be at least
1,024 per population, divisible by the number of fields, and fit within the
available non-overlapping crops. Increasing field size spreads a fixed patch
count over more area; increasing field count adds independent noise realizations.
Both increase generator compute and memory. The four-field default processes
four times as many field pixels as the earlier single-field default.

Use `--generated-size` and `--num-steps` to control field memory and training
duration, and `--seed` for random initialization/sampling. Loss weights are
available as `--generator-adversarial-loss-weight`,
`--generator-hyperplane-loss-weight`, `--generator-elevation-loss-weight`,
`--critic-center-loss-weight`, and `--critic-l1-loss-weight`.
The hyperplane loss weight defaults to 0.1. Critic interpolation defaults to zero;
set `--critic-interpolation-loss-weight` to enable it.

Training runs for at least 30,000 steps, with a 100,000-step cap. At each
10,000-step boundary, compare the completed window's mean losses against the
preceding non-overlapping window. Continue if critic total loss increased, or
generator adversarial loss decreased, or generator elevation loss decreased by
at least 1% relative to the preceding window (`current <= previous * 0.99`).
Otherwise stop once the minimum is reached. Equal losses do not count as
improvement; hyperplane loss does not control stopping. The first decision is
at step 30,000 with the defaults. The cap applies even while losses improve.
Configure these with `--minimum-steps`, `--num-steps`, and
`--loss-lookback-steps`. Decisions require two complete windows; a minimum
between boundaries waits for the next boundary. `training_state.json` records
the completed step count and whether training stopped early. Normal model
export and input-map generation also run after an early stop.
Set `--elevation-min-improvement-percent` to change the elevation threshold
(default `1.0`; `0` accepts any strict decrease). A zero or flat elevation loss
does not qualify. Critic and adversarial improvements have no percentage threshold.

From step 30,000, every batch is checked using its elevation-distribution loss
on the uniform pixel samples. `best_generator.safetensors` retains each strict
new best. The baseline and
each improvement of at least 5% over the last archived score also go into
`checkpoints/generator_step_NNNNNN.safetensors`. Weights are captured before the
optimizer update that follows the scored forward pass. Final exports and map
materialization use the absolute best eligible weights, including gains below 5%.
`training_state.json` records `export_step` and `export_elevation_loss`.

Runs retain the resolved source paths, the critic difference divisor in
`training_config.json`, and a copy of the patch-mean PDF. TensorBoard
compares equal-sized critic patch batches in `elevations/real` and
`elevations/generated`. The elevation loss uses the uniform pixel samples.
It keeps separate objective components, elevation and score histograms, and calibrated
hyperplane histograms under `probes/<index>/real` and `probes/<index>/generated`
at the normal logging interval. Probe values come from the same pre-update batch
used by the hyperplane loss. It also keeps full-field
previews, and reference/generated patch grids. Both patch grids select random
patches using a separate preview RNG, without changing the training RNG stream.
The `real_patches` image tag shows the selected ETOPO reference patches.

Successful training exports safetensors, PT2, and ONNX artifacts, updates the
z0 model's `latest` link, and rebuilds the z0 input-map pool for upscaling.
New eager inference and exports apply the same global elevation limits; existing PT2/ONNX
files retain the behavior captured when they were exported.

Critic interpolation matches each fake to the closest real patch in the current
PDF-selected augmented batch by Euclidean distance across normalized elevations.
For targets scoring above their fake, it penalizes score decreases toward the
target and score increases away from it. Each neighbor supplies its own mean.
The detached endpoints keep this term confined to critic gradients.
When enabled, `--critic-interpolation-loss-weight` scales this term.
TensorBoard logs `loss/critic_interpolation`; critic totals and the critic
early-stopping trend include its weighted contribution. New z0 weights must be trained.
