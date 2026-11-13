# Map upscaler training

Train one target zoom using materialized predecessor maps, real or generated references,
and that zoom's dataset stats (`python -m terrain_higan.etopo.generate_dataset_stats 1`):

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

Upscaler checkpoints use safetensors with required architecture and frequency
metadata, shared by training previews and standalone inference.

Map models always reconstruct on a 2× nearest-neighbor baseline in training,
native inference, and exports. There is no configurable baseline mode or
baseline-mode checkpoint metadata.
Stats generation and residual analysis use nearest-neighbor baselines too;
regenerate any calibration produced with the bilinear map baseline before training.
The scale-invariant reference model uses its saved baseline; new SIU models use nearest too.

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
For z1-z10, `--reference-source frozen` loads
`<models>/patch_generator_etopo/zN/latest/generator.pt`; override it with
`--patch-generator-path`. Each selected predecessor metric crop supplies its
detached mean as the target elevation for one independently generated reference
patch. Convolution context outside the metric crop is excluded. Targets are
computed before upscaling, so they contain no upscaler bias. The reference model
is frozen, and its level, patch size, and deviation calibration are validated.
Frozen mode requires neither ETOPO shards nor a real patch-mean PDF.

For z1-z10, the default `--reference-source real` independently loads 16,384 real patch candidates and selects 512 using the
analysis patch-mean PDF and the same capped inverse-density policy. Both populations
always have the same count. `--input-maps-per-batch` controls both candidate pools;
`--patches-per-batch` controls selected patches per population.

For z11-z20, both settings use the frozen scale-invariant patch upscaler at
`<models>/scale_invariant_upscaler/latest/generator.pt`. Override it with
`--scale-invariant-upscaler-path`. After balancing the predecessor metric crops,
select one 5x5 parent crop within each selected 6x6 region. Upscale it with fresh
1-channel 15x15 noise to create its 10x10 real reference. Both training and
calibration pass the destination z-level to the teacher so it selects that
level's fitted residual divisor, without feeding zoom into learned layers. The map generator's
10x10 crop uses the same parent-aligned location. References retain their original
orientation. Both paths pass the original 5x5 parent elevations directly to
`SIU(parent, noise, z)`. The reference loader registers `siu_patch_scale` for the
destination zoom once before inference. SIU subtracts the parent mean and selects
the level's fixed patch scale internally. Only the original mean conditions the
network as a scalar; reconstruction returns to the input units.
Training and statistics generation share this SIU loader. Training records the
registered destination scale in the reference architecture before the loop starts.
Its checkpoint's residual zoom scale is applied exactly once. Flat parents may
receive zero-mean detail while preserving all parent means.
The checkpoint's elevation
normalization must match the map inputs.
These levels require neither reference shards, a real patch-mean PDF, nor per-level
patch generators. They still use their level's existing model and hyperplane
calibration. Model/map directories keep their `z11s` through `z20s` names.

Generate z11+ calibration from the same frozen model and mean-balanced 5x5
predecessor crops before training each level. Candidate maps and crop origins
are sampled uniformly. Each batch selects without replacement using inverse
occupancy weights across 100 parent-mean bins. Training retains its existing
mean-balanced selection of predecessor metric regions:

```sh
python -m terrain_higan.etopo.generate_dataset_stats 11 --device cuda:0
```

Before SIU inference, calibration makes a first pass over these balanced parents
and fits a divisor so `std(asinh((parent - mean(parent)) / divisor)) = 1`
across the population; `siu_patch_scale = 1 / divisor`. A second
pass reuses the same seeded parent crops to generate references with that one
fixed scalar. The first pass writes `zN/siu_input_scale.json` before SIU runs.
This calibration depends only on predecessor parents, never on destination
residual statistics. Map training and reference sampling load their input scale
from this separate file. `stats.json` records the same scale alongside the
output-derived critic and residual divisors after the second pass.
Map training loads this exact scale; it does not recalibrate per batch or
extrapolate input normalization from physical zoom levels. Each generated level
therefore needs its own predecessor-map calibration.
Running dataset stats generation bootstraps both files when destination stats
do not exist; only z0 elevation calibration, predecessor maps, and the SIU checkpoint
are needed. Regenerate stats to create the separate input calibration for existing levels.

Use `--maps-dir` and `--scale-invariant-upscaler-path` to override the map pool
and checkpoint. The predecessor pool must exist: z11 reads `maps/z10`, z12
reads `maps/z11s`, and so on. Calibration generates 2,000,000 references with a
fixed seed. Extrema, elevation moments, fitted divisors, and the patch-mean PDF
use those exact outputs; residuals are measured against their original 5x5
parents using the nearest-neighbor baseline. `stats.json` records the
source map directory, checkpoint, and reference z-level. Regenerate
z11+ calibration generated with external patch normalization before training
with these directly conditioned references.

The chain entry point uses `scale_invariant_upscaler/latest/generator.pt` for both
calibration and training. `latest` advances after successful export. If a final
export fails, the saved weights and training state remain available for recovery;
finish the export and publish it to `latest` before continuing the chain.

Use `--base-dir` to override the ETOPO root. Calibration and PDFs live under
`<data>/stats/zN/`; override the PDF with `--patch-mean-pdf-path`. Hyperplane
directions and moments are generated from each real batch. For z1-z10, real patch selection is independent of selected input means and
upscaler outputs. Each z1-z10 reference patch independently receives one of the eight quarter-turn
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

Real and generated patches share one critic forward pass. Both losses use those
scores; `torch.autograd.grad` selects generator and critic parameter gradients
separately before either optimizer updates its weights. Critic parameters stay
trainable throughout, and fake pixels and means retain generator gradients.
The objectives are:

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
the selected patch. It divides each parent error by the level's calibrated residual
divisor before squaring, so the loss remains relative to that level's residual
amplitude, with `generator_parent_mean_loss_weight=0.1` in the config.
TensorBoard logs the unweighted term as `loss/generator_parent_mean`.

TensorBoard logs individual loss terms (including `loss/critic_adversarial` for
the ELU term), critic scores, equal-sized pixel
histograms under `elevations/real` and `elevations/generated`, actual patch means
under `elevations/real_means` and `elevations/generated_means`, and per-probe
histograms under `probes/<index>/real` and `probes/<index>/generated`.
Normalized previews use the same calibrated tensors as training. Critic-extreme
previews and output-parent drift diagnostics remain available. The former
reference-generator target/error diagnostics have been removed.

Generators use responsive clipping with fixed bounds measured during dataset
stats generation. Pixel bounds use the level’s observed normalized elevation
extrema. Patch-generator residual bounds use the asinh-transformed patch-deviation
extrema; upscaler residual bounds use the asinh-transformed training-residual
extrema. All bounds use shared z0 units and are saved as model buffers.

The forward pass hard-clamps to these bounds. Outside the range, backward passes
only gradients that move predictions inward; interior gradients pass unchanged.
There is no learned-bound MSE or `loss/clip_range`. Stats use format version 3;
regenerate calibration, rebuild predecessor maps, retrain, and re-export after
this change. Old learned-soft-clip checkpoints are incompatible.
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
