# Z0 field generator

Train the continuous field generator after training the z0 patch generator and
preparing the analysis artifacts:

```sh
python -m terrain_higan.projects.z0_generator.train --device cuda:0
```

Training requires CUDA. Inference and export also support CPU. Paths use the
project roots configured through `terrain_higan.paths` and local overrides.

By default, `--reference-source frozen` generates reference patches with
`<models>/patch_generator_etopo/z0/latest/generator.pt`. Override this checkpoint
with `--patch-generator-path`. Each reference gets independent spatial noise and
a target elevation sampled from the saved z0 patch-mean PDF. The reference model
is frozen. Its level, patch size, and deviation calibration must match training.
Frozen mode does not read ETOPO shards.

Both sources require `analysis/z0_patch_mean_pdf.pt` and
`analysis/z0_patch_hyperplanes.pt` under the data root. Override them with
`--patch-mean-pdf-path` and `--hyperplanes-path`.

With `--reference-source real`, each step loads 16,384 real candidates from the
ETOPO root (`--base-dir`) and selects `patches_per_batch` using the
existing capped inverse-PDF weights to approximately balance patch mean elevations.
Configure the pool with `--real-candidates-per-batch`, and the weighting with
`--inverse-pdf-weight-central-fraction` and `--inverse-pdf-weight-cap-stddevs`.
The selected patches retain their actual pixel elevations; they are not shifted
or regenerated. Every real distribution, including the elevation loss, uses this
selected batch. The shared selection stage also serves upscaler training.
For either source, every reference patch independently receives a uniformly sampled
quarter-turn rotation and reflection. These eight orientations preserve its
pixel elevations and mean without interpolation.

The field generator uses LeakyReLU throughout its hidden layers and retains its
convolution geometry and input-noise clamp.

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

The context network is `c32/k3 c64/k3/d3 c128/k3/d2`, with valid stride-one
convolutions and a dense 13x13 receptive field. Crop six pixels from each edge
of the clamped input noise and concatenate it with the context's 128 channels.
The 129-channel tensor feeds finalization layers `c64/k3 c16/k3 c4/k1 c1/k1`.
Hidden layers use LeakyReLU; the last 1x1 layer is linear.
Each output depends on exactly a 17x17 input window through the context branch
and a centered 5x5 window through the direct noise branch. There is no spatial
normalization or pooling that could introduce dependencies outside that window.
Output dimensions remain `H-16` by `W-16`, preserving tiled-inference alignment.

This topology requires a fresh training run: older single-network state
dictionaries are incompatible. New export metadata uses format version 3 and
records the context/finalization architecture. Regenerate PT2/ONNX and inference
weights together; existing standalone exports keep their captured topology.
The shared critic also uses LeakyReLU hidden activations.
Generated 3x3 crops and reference patches use the same
mean-centered asinh representation for the shared elevation-conditioned critic
and hyperplanes redrawn each batch and calibrated on its real references
(projection std floor `1e-4`). The generator combines `mean(ELU(-fake_scores))`,
sorted hyperplane-score MSE, and the existing sorted pixel-elevation loss. The
critic uses `mean(ELU(fake_scores)) + mean(ELU(-real_scores))`, score centering,
and score L1 regularization. Critic weights are not spectrally normalized.
The ELU term is logged under `loss/critic_adversarial`.
Each patch's mean remains an explicit critic input with gradients to generated
elevations, so the adversarial objective can improve mean selection as well as shape.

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
The hyperplane loss weight defaults to 0.1.

Training runs for at least 20,000 steps, with a 100,000-step cap. At each
10,000-step boundary, compare the completed window's mean losses against the
preceding non-overlapping window. Continue if critic total loss increased, or
generator adversarial loss decreased, or generator elevation loss decreased by
at least 1% relative to the preceding window (`current <= previous * 0.99`).
Otherwise stop once the minimum is reached. Equal losses do not count as
improvement; hyperplane loss does not control stopping. The first decision is
at step 20,000 with the defaults. The cap applies even while losses improve.
Configure these with `--minimum-steps`, `--num-steps`, and
`--loss-lookback-steps`. Decisions require two complete windows; a minimum
between boundaries waits for the next boundary. `training_state.json` records
the completed step count and whether training stopped early. Normal model
export and input-map generation also run after an early stop.
Set `--elevation-min-improvement-percent` to change the elevation threshold
(default `1.0`; `0` accepts any strict decrease). A zero or flat elevation loss
does not qualify. Critic and adversarial improvements have no percentage threshold.

Runs retain the resolved source paths in `training_config.json` and export
metadata, along with copies of the PDF and hyperplane calibration. TensorBoard
compares equal-sized reference/generated training patch batches in
`elevations/real` and `elevations/generated`, rather than logging every field pixel.
It keeps separate objective components, elevation and score histograms, and calibrated
hyperplane histograms under `probes/<index>/real` and `probes/<index>/generated`
at the normal logging interval. Probe values come from the same pre-update batch
used by the hyperplane loss. It also keeps full-field
previews, and reference/generated patch grids. Both patch grids select random
patches using a separate preview RNG, without changing the training RNG stream.
The `real_patches` image tag shows reference patches from the selected source.

Successful training exports safetensors, PT2, and ONNX artifacts, updates the
z0 model's `latest` link, and rebuilds the z0 input-map pool for upscaling. The
reference source and analysis artifacts are needed only for training.
New eager inference and exports apply the same global elevation limits; existing PT2/ONNX
files retain the behavior captured when they were exported.
