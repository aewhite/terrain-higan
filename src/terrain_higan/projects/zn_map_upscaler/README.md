# Map upscaler training

Train one target zoom using materialized predecessor maps, a frozen patch generator,
and that zoom's dataset stats (`python -m terrain_higan.etopo.generate_dataset_stats 1`):

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

Upscaler checkpoints use safetensors with required architecture and frequency
metadata, shared by training previews and standalone inference.

Set the complete architecture on `ZnUpscalerConfig.model_layer_specs` in `config.py`:

```python
model_layer_specs = "c256/k3 c256/k3/d2 shuffle/2 c64/k3 c16/k3 c4/k1 c1/k1"
```

Each convolution specifies its channel count and kernel together; `d2` is dilation
and `shuffle/2` doubles spatial resolution. The last convolution is linear; hidden
layers use LeakyReLU. Keep the existing 16-pixel shrink and 2x scale required by
map alignment. There is no separate channel-size tuple to synchronize. Override
the string with `--model-layer-specs` if needed. The full spec and loss weights are
saved in `training_config.json`; safetensors checkpoints also store the spec
in metadata so loading uses the saved architecture.

The sequential network receives nine coarse channels: parent elevation, its four
sin/cos features, and four noise channels. The middle shuffle is followed directly
by the fine convolutions. Final dimensions are `(2H-16) x (2W-16)`, with a 9x9
maximum parent receptive field.

The sin/cos feature frequencies are derived per target z level and exposed by
`config.sin_cos_frequencies` in `(low, high)` order. With the critic's patch-deviation
divisor `d`, its normalized range [-1, +1] spans elevations [-sinh(1)*d, +sinh(1)*d]
relative to the patch mean. One high-frequency cycle covers that interval:

```text
high_frequency = 1 / (2 * sinh(1) * d)
low_frequency = high_frequency / 8
phase = 2 * pi * frequency * normalized_elevation
```

Training, eager inference, exports, and TensorBoard feature previews use the same
frequencies. Checkpoints retain the pair in required metadata.
Changing the feature frequencies requires training new weights for those features.

The trainer rebuilds the input-map PDF from the predecessor pool, samples metric
crops with their convolution context, and performs the existing capped inverse-PDF
selection. Defaults remain 16,384 candidate maps and 512 selected maps per step.
By default, `--reference-source frozen` loads
`<models>/patch_generator_etopo/zN/latest/generator.pt`; override it with
`--patch-generator-path`. Each selected predecessor metric crop supplies its
detached mean as the target elevation for one independently generated reference
patch. Convolution context outside the metric crop is excluded. Targets are
computed before upscaling, so they contain no upscaler bias. The reference model
is frozen, and its level, patch size, and deviation calibration are validated.
Synthetic levels use their own z11 through z20 checkpoints without extra scaling.
Frozen mode requires neither ETOPO shards nor a real patch-mean PDF.

With `--reference-source real`, the trainer independently loads 16,384 real patch candidates and selects 512 using the
analysis patch-mean PDF and the same capped inverse-density policy. Both populations
always have the same count. `--input-maps-per-batch` controls both candidate pools;
`--patches-per-batch` controls selected patches per population.

In real mode, physical levels z1-z10 read their own ETOPO shards. Synthetic z11-z20 read z10
10x10 patches and apply the existing mean-preserving deviation scale directly
from z10 to the target zoom before selection. These are the same synthetic targets
used by patch analysis. Each target zoom uses its own calibration and PDF.
Upscaler model/map directories keep their `z11s` through `z20s` names.

Use `--base-dir` to override the ETOPO root. Calibration and PDFs live under
`<data>/stats/zN/`; override the PDF with `--patch-mean-pdf-path`. Hyperplane
directions and moments are generated from each real batch for both sources. Real patch selection is independent of selected input means and
upscaler outputs. For either source, each reference patch independently receives one of the eight quarter-turn
rotation/reflection orientations before critic and hyperplane evaluation. This
preserves its pixel elevations and mean without interpolation.

Training samples final generated elevation patches using the existing output
coordinates. Both populations use canonical
`asinh((patch - mean(patch)) / divisor)` inputs for the shared `PatchCritic` and
hyperplane projections redrawn each batch and calibrated on its real references
(projection std floor `1e-4`). Each population's actual mean is a separate critic
feature. Fake means remain differentiable during the upscaler update; real targets
are detached. The critic uses the shared patch-size layer specifications, ordinary
unnormalized weights, LeakyReLU hidden activations, and an unrestricted score head.

The critic updates first using detached fake patches. The generator then scores
its original fake patches with the updated critic's parameters frozen. The objectives are:

```text
critic = mean(ELU(fake_scores)) + mean(ELU(-real_scores))
       + 1.0 * score_column_centering + 0.01 * score_L1

generator = mean(ELU(-generator_fake_scores))
          + 0.1 * sorted_hyperplane_MSE
          + residual_bounds_weight * residual_bounds_loss
          + map_mean_weight * whole_map_residual_mean_loss
          + 0.1 * parent_mean_MSE
```

Residual bounds and whole-map mean losses use their configured weights directly.
Configure the distribution terms with
`--generator-hyperplane-loss-weight`, `--critic-center-loss-weight`, and
`--critic-l1-loss-weight`. Existing upscaler early stopping remains unchanged.

The parent-mean loss compares complete parent-aligned 2x2 blocks inside each selected
output patch with their input parent pixels. Odd patch offsets leave partial blocks
at patch edges; those blocks are excluded, so this loss has no gradients outside
the selected patch. It uses MSE in shared z0-normalized elevation
units, with `generator_parent_mean_loss_weight=0.1` in the
config. TensorBoard logs the unweighted term as `loss/generator_parent_mean`.

TensorBoard logs individual loss terms (including `loss/critic_adversarial` for
the ELU term), critic scores, equal-sized pixel
histograms under `elevations/real` and `elevations/generated`, actual patch means
under `elevations/real_means` and `elevations/generated_means`, and per-probe
histograms under `probes/<index>/real` and `probes/<index>/generated`.
Normalized previews use the same calibrated tensors as training. Critic-extreme
previews and output-parent drift diagnostics remain available. The former
reference-generator target/error diagnostics have been removed.

Generators use learned soft ranges: two global bounds for z0, and four bounds
(global and residual min/max) for patch generators and upscalers. A weight-one
range MSE fits detached current real-batch extrema. Global targets are individual
pixel elevations in shared z0-normalized units. Patch-generator residual targets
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
The learned bounds are required checkpoint parameters and are captured in exports.
`load_zn_map_upscaler(path)` reads the level and calibration from required checkpoint
metadata, so loading does not depend on the filename or directory layout.
Distribution matching does not enforce a paired reconstruction of parent terrain. The parent-mean penalty softly encourages each
2x2 child block to retain its parent elevation; it does not impose exact equality.

Normal runs save `training_config.json` with the selected source and resolved artifact paths,
`dataset_stats.json`, and `training_state.json` with completed
steps. Real mode also saves `patch_mean_pdf.pt`. Profiling includes reference generation
or real loading/selection, normalization, and hyperplane
ranges; `--profile-only` skips durable model artifacts and map materialization.
After normal training, export and map-pool materialization follow the existing
workflow. Generator architecture, noise inputs, receptive field, tiled geometry,
and inference/export signatures are independent of the reference source.
The reference source and calibration are training-only dependencies.
