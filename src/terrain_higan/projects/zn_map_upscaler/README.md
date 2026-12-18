# Map upscaler training

Train one target zoom from z1 through z20 on your selected CUDA host. Each run
uses the [shared z0 statistics](../../../../docs/environment.md#dataset-statistics-and-patch-mean-pdfs)
and the previous zoom's map pool. Large-map previews also load the z0 PT2
export and the safetensors checkpoints of all earlier upscalers.

## Train the upscaler chain

Start with the [z0 generator](../z0_generator/README.md), which exports the
coarse model and builds `<data>/maps/z0/`. Train the upscalers in increasing
zoom order. Each completed run exports its model, updates `latest`, and
materializes maps for the next zoom.

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

Set `--z-level` to the level you want to train. The checked-in
[`terrain_higan.main`](../../main.py) script starts TensorBoard and runs the
fixed sequence z15–z20 with the default reference settings. That sequence
starts from `<data>/maps/z14s/` and needs the earlier model exports.

## Reference sources

| Target zoom | Default reference patches |
|---|---|
| z1–z10 | ETOPO shards at the target zoom, sampled using that zoom's patch-mean PDF. |
| z11–z14 | Same-zoom FABDEM first, then adjusted z10 ETOPO. |
| z15–z20 | Adjusted z14 FABDEM first, then adjusted z10 ETOPO. |

Map and model artifacts for z11–z20 use the names `z11s` through `z20s`.
At z1–z10, generate the [target zoom's dataset statistics and PDF](../../../../docs/environment.md#dataset-statistics-and-patch-mean-pdfs)
before training. Use `--patch-mean-pdf-path` to select another ETOPO PDF.

### Measured FABDEM and ETOPO references

Prepare [10×10 FABDEM shards and sampling metadata](../../../../docs/environment.md#fabdem-patches)
and 10×10 z10 ETOPO shards. Use `--fabdem-base-dir` to override the FABDEM root
and `--base-dir` to override the ETOPO root at any zoom. The trainer uses
inverse-PDF selection of 6×6 input crops and
draws an aligned 5×5 parent crop from each selected input. It draws up to twice
`--patches-per-batch` from the predecessor-map candidate pool, giving 1,024
parents to match at the default batch size.

CUDA matches the 5×5 parents against 2×2-average-pooled reference candidates.
It matches FABDEM first and then uses z10 ETOPO for the remaining parents.
Each candidate can be selected once per step. A pair's mean elevations must
be within `--reference-mean-tolerance-m` (50 m by default). Both means must
be at or above `--fabdem-min-mean-m` (−500 m) for FABDEM, or at or below
`--etopo-max-mean-m` (+100 m) for ETOPO.

Within those limits, each pass subtracts the 5×5 mean from each patch and
ranks candidates by distance across all 25 aligned cells. Initial references
are sampled from the eight closest candidates, with weights that decay
exponentially with 5×5 RMSE. The `--reference-match-temperature-m` option
controls that decay and defaults to 5 m. A value of zero restores best-match
selection. The assignment keeps wider fallback lists and can reassign a
candidate to retain maximum coverage. The critic interpolation lookup ranks
by distance directly. Optional rotations and reflections are applied before
ranking so the matched orientation is used in training.

The trainer adjusts each selected 10×10 ETOPO patch, and each selected FABDEM
patch at z15–z20, using the paired 5×5 statistics. It shifts the patch to the
parent's mean and shrinks its contrast around that mean when the pooled range
exceeds the parent's range. The matcher applies the same range cap when scoring
centered candidates.
The trainer randomly retains up to half of `--patches-per-batch` from each
source along with the corresponding generator crops. When a source has fewer
matches, the other source is trimmed to the same count. A batch with zero
matches from either source skips the optimizer update.

`<analysis-dir>/zN/fabdem_coverage/<run>/` contains common-grid patch-mean PDFs,
counts of matched and retained pairs by source, counts of unmatched parents, and a coverage plot. The plot
compares the z10 baseline, the immediate predecessor, the selected parent
population, and candidates from both sources. It also shows the standard
deviations of retained FABDEM pairs by elevation band. TensorBoard logs source
fractions before trimming and matched and retained counts for each source.
The `references/` and `critic_interpolation/` range-scale histograms show the
contrast multipliers by source for retained training pairs and matched endpoints.

### Main refiner comparison

Pass `--no-fabdem-references` at z11–z20 to use a frozen main refiner for
training targets. The trainer uses the target zoom's main refiner through z14
and the z14 refiner at z15–z20. The checkpoint comes from
`<models>/stochastic_patch_refiner/zN/latest/generator.pt`. Generate it using
the [main refiner training guide](../stochastic_patch_refiner/README.md#main-refiners-at-z11z14)
before running the comparison. This mode fits its own calibration from
unblurred refiner outputs.

## Model architecture

Upscaler checkpoints use safetensors with an ordered list of PyTorch layers in
their JSON metadata. Training previews and standalone inference rebuild the
network from these layer names and constructor arguments.

Map models reconstruct on a 2× bilinear baseline in training, native inference,
and exports. The resize uses `align_corners=False` so the fine grid stays
aligned with the parent cells.

Set the complete architecture on `ZnUpscalerConfig.model_layer_specs` in `config.py`:

```python
model_layer_specs = "c128/k5 c128/k3/d2 c64/k5 c32/k3 c16/k1 c4/k1 c1/k1"
```

The six input features are the bilinear elevation, four signed `neighbor − center`
differences (north, east, south, west), and one noise value per fine
pixel. A fixed, unpadded 3×3 convolution produces the four differences and
drops the outermost fine pixel on each edge from the feature centers. The four
packed noise channels unpack into the four child positions of each parent cell.
Cardinal differences at those centers can still read the edge-padded bilinear
samples, so independently cropped inputs can differ at the outermost output
pixel. Before each convolution after the first, the original six features are
center-cropped and concatenated with the activations.

The first four learned convolutions use 5×5, 3×3, 5×5, and 3×3 kernels with dilations
1, 2, 1, and 1. They reduce a 15×15 window to one pixel. Three 1×1 convolutions
then produce one residual value per pixel. Hidden layers use LeakyReLU and the final
convolution is linear. The output size stays `(2H-16) x (2W-16)`. Custom
`--model-layer-specs` must keep the same convolutional shrink of 14 pixels,
in addition to the one-pixel border trim on each side.

The layer spec and loss weights are saved in `training_config.json`. The
cardinal features require newly trained upscaler weights.

## Calibration and sampling

Training loads `<data>/stats/zN/calibration.json`. At z1–z10, a missing file triggers
a fit from the level's ETOPO shards. Existing files must include the residual
geometric mean and both cardinal difference asinh divisors. Rebuild an
incomplete file with the [measured-shard calibration command](../../../../docs/environment.md#patch-calibration-from-measured-shards).
Use matching shard and stats roots if you have overridden them for training.
At z11–z20 with measured references, training fits calibration with the same
balanced sampler it uses for training. This happens at startup and uses the
reference shards and predecessor map pool. The absolute elevation clip uses pixel
extrema from eligible FABDEM candidates recorded before reservoir sampling and
eligible z10 ETOPO shards. The FABDEM source zoom is capped at z14 for both
matching and calibration. The source shards must include the current
`sampling.json` with pre-sampling extrema and the elevation-band width.
Rebuild datasets with missing metadata using the
[FABDEM preprocessing command](../../../../docs/environment.md#fabdem-patches).
A FABDEM mean limit inside a 100 m band uses retained patches for that band.
Residual calibration uses the references produced by the
training sampler. The measured elevation extrema are saved in
`patch_calibration.ranges.elevation` in the run's `training_config.json`.
The upscaler feature transform is `asinh(difference / cardinal_difference_asinh_divisor)`
in shared z0-normalized elevation units. It preserves the sign and compresses
large differences logarithmically. Calibration 2×2-average-pools up to 32,768
unjittered target patches, interpolates 2×, and fits the divisor for unit
population standard deviation over the valid horizontal and vertical edges,
including zeros. Each edge contributes two opposite signed differences.
For mixed FABDEM and ETOPO training, the cardinal fit uses the sampled generated parent
crops directly. The checkpoint embeds the divisor for inference and exports.

The trainer rebuilds the input-map PDF from the predecessor pool, samples metric
crops with their convolution context, and performs the existing capped inverse-PDF
selection. Defaults are 16,384 candidate maps and a target of 512 training pairs per step.
For z1–z10, training independently loads 16,384 ETOPO patch candidates and
selects 512 using the patch-mean PDF and the same capped inverse-density policy. Both populations
always have the same count. `--input-maps-per-batch` caps each candidate pool.
`--patches-per-batch` controls the target number of training pairs.

Use `--analysis-dir` to override the stats root. By default, calibration and
PDFs live under `<data>/stats/zN/`. At z1–z10, real patch selection is independent
of selected input means and upscaler outputs. Real rotations and reflections
are off by default at every zoom.
Enable them with `--augment-real-patches` (config: `augment_real_patches=True`).

## Materialized map pools

Normal training rebuilds the target zoom's pool after export. To regenerate a
pool from its saved model, run the map generator with that zoom. At z0 the
command rebuilds the pool from `z0_generator/latest/generator.pt2`.

```sh
python -m terrain_higan.projects.zn_map_upscaler.generate_input_maps --z-level 0 --device cuda:0
```

The map generator also supports `--device cpu`. For a nonzero zoom it reads
that level's `latest/upscaler.safetensors` and the previous zoom's map pool.
Use `--maps-dir` to select the map root and `--output-dir` to write elsewhere.
The default `--mode rebuild` replaces the selected output pool. Use
`--mode append` to extend a pool to `--total-samples`.

Pass `--input-map-loading-workers` to tune CPU staging during training
(default 2). Training assembles batches across files and retains its cursor
between steps, so it can read existing pools with different file sizes.
`--input-map-generation-batch-size` sets the number of maps per model call
after training (default 512), independently of the training candidate count.
Training writes up to `input_maps_per_batch` maps per output file. The training
configuration requires `input_map_total_samples` (default 1,048,576) to be
divisible by `input_maps_per_batch`. The standalone command controls the maps
per model call and per file with `--batch-size` and `--file-batch-size`. See the
[profiling guide](../../../../docs/zn-map-upscaler-profiling.md)
for input-map prefetch and timing details.

## Training objectives and checkpoints

The critic and hyperplanes receive five channels per patch. These are elevation
in shared z0 units and signed north, east, south, and west neighbor-minus-center
differences. A one-pixel replicate pad preserves patch size and gives zero
differences for missing neighbors. Calibration fits a separate
`critic_difference_asinh_divisor` on up to 32,768 unjittered target patches for
unit pooled population standard deviation after the asinh transform, including
boundary zeros. The critic uses the patch-size layer specifications with plain
convolutions, LeakyReLU hidden activations, and a linear score head. Hyperplane
directions are redrawn each batch.

Real and generated patches share one critic forward pass. The generator and
critic gradients are computed separately before either optimizer steps. The
critic uses its adversarial ELU and score regularizers. The generator decodes
residuals using `sinh(raw / vs) / vh` from the regular residual fit. Its
objective combines adversarial ELU, sorted hyperplane MSE, and the aligned
parent-mean loss.

Critic interpolation defaults to 1.0 with measured references at z11–z20 and
zero otherwise. Set `--critic-interpolation-loss-weight` to override it.
Measured interpolation matches each pooled generated patch against the same
FABDEM and ETOPO candidate pools using the existing elevation filters and
matching order. Both selected 10×10 endpoints are shifted to the generated
patch mean. ETOPO keeps its 5×5 range cap at every measured zoom, and FABDEM
uses it at z15–z20. Candidate assignments are
unique within each lookup. A generated patch without an endpoint contributes
only to the regular objective.

When enabled in the other reference modes, interpolation uses the configured stochastic patch refiner.
At z1–z10 this defaults to the same-zoom ETOPO refiner. Use `--refiner-path`
to select a different checkpoint for those zooms.
The refiner takes the 2×2-pooled generated patch and returns a refinement with the
same block means. Its nine noise channels reuse the upscaler's noise from the
same forward pass. The four patch-aligned values occupy the corners of each
3×3 noise group, and distinct values from the surrounding noise fill the other
five positions. For each endpoint that scores above its generated patch,
the critic scores two points in linear elevation space, mirrored around the
generated patch on the line toward the endpoint. The loss raises scores
below the generated score toward the endpoint and lowers scores above it
in the opposite direction. The endpoint scores select eligible pairs, and
the detached generated score sets the threshold. Only the mirrored samples
supply gradients for this term.
Scores are averaged across each patch's critic outputs. TensorBoard logs the
unweighted loss under `loss/critic_interpolation`.

At each scalar logging step, TensorBoard records signed score changes relative
to the generated patch under `critic_interpolation/`. The `target_delta`
histogram covers matched measured endpoints, and `refiner_delta` covers
refiner endpoints. The `toward_delta` and `away_delta` histograms include
mirrored points for higher-scoring endpoints. The `matched_fraction` reports
measured matches, and `eligible_fraction` reports how many generated patches
have a higher-scoring endpoint. Negative toward changes and positive away changes contribute to the
loss. A large change in the expected direction appears in the histogram even
when it contributes zero to the loss.

Early stopping compares each completed loss window with the best
previous window for each of the generator's hyperplane and parent-mean losses.
After 60,000 steps and at least two windows, a new minimum for either loss
keeps training going. Windows are 10,000 steps with a 250,000-step hard cap.
Override these defaults with `--minimum-steps`, `--loss-lookback-steps`, and
`--num-steps`.

Starting at step 50,000, the first finite batch parent-mean MSE saves
`best_generator.safetensors`. Every strict new best batch replaces that file.
The first checkpoint and each batch at least 5% better than the last archived
score also save a distinct
`checkpoints/generator_step_NNNNNN.safetensors`. The snapshot contains the generator
weights before that batch's optimizer update and records its step and MSE.
The final safetensors, PT2, and ONNX exports use the absolute-best snapshot when
available. Map materialization uses those exports. `training_state.json`
records the export step and the selected batch's parent-mean MSE when available.

## References and diagnostics at z11–z20

The generator's 10×10 patch comes from the same parent location used to choose
a measured reference or to generate a reference with the frozen main refiner.
Real rotations and reflections follow `--augment-real-patches`, which defaults
to off. These levels use the shared critic, hyperplane, and parent-mean losses.

At each scalar logging step, TensorBoard reports all 99 non-DC DCT coefficients
for each population under `dct/real/r#_c#` and `dct/generated/r#_c#`. Each scalar
is the batch mean of the natural log of that coefficient's magnitude in
globally normalized elevation units, with magnitudes floored at `1e-12`.
These measurements are diagnostics. The trainer reads no DCT projection file.

## Reconstruction and parent means

The generator maps the calibrated residual bounds into the decoder's input
space and clips before applying `sinh`. This evaluates the inward gradient at
the clipping boundary. The decoded residual is added to the bilinear parent
baseline and the combined elevation is clipped to the calibrated elevation
range. Training checks raw activations, losses, and parameter gradients for
nonfinite values before applying either optimizer update.

The parent-mean loss compares each aligned 2×2 child block with its input parent
across the full metric window. For a 10×10 critic patch, the loss covers the
entire 12×12 output window and its 6×6 parent window. It divides each elevation
error by the zoom's residual geometric mean before squaring and averaging,
then applies a weight of 0.10 by default. Calibration computes the geometric
mean over nonzero within-block residual magnitudes in the calibration references.
TensorBoard logs the raw MSE, normalized loss, and weighted loss contribution.
The separate parent-drift diagnostics report meters.

TensorBoard logs individual loss terms (including `loss/critic_adversarial` for
the ELU term), critic scores, equal-sized pixel
histograms under `elevations/real` and `elevations/generated`, actual patch means
under `elevations/real_means` and `elevations/generated_means`, and per-probe
histograms under `probes/<index>/real` and `probes/<index>/generated`.
The real and generated cardinal patch previews show elevation in red and pair
the north/south or east/west critic inputs in green and blue. All cardinal
previews map calibrated differences from −1 to +1 onto the same color range.
Mixed measured-reference runs also log `images/real_patches_fabdem` and
`images/real_patches_etopo` with their own `_cardinal_north_south` and
`_cardinal_east_west` grids. The ETOPO previews show the range-adjusted patches
seen by the critic.
The `normalization/real_mean` and `normalization/real_std` scalars summarize
the four calibrated difference channels. The `images/critic_real_highest`,
`images/critic_real_lowest`, `images/critic_fake_highest`, and
`images/critic_fake_lowest` grids show the most extreme critic scores and
their patches from the current batch. Use `--critic-extreme-patch-count` to
change the number displayed per grid (default 16).

Large-map previews stitch 64×64 outputs using overlapping input crops and
shared full-map noise coordinates. TensorBoard logs `images/large_scale_output_slope`
on the same steps as `images/large_scale_output_map`. The slope image shows the
local slope angle in grayscale using the same elevations as the color preview.

Upscaler checkpoints store the fixed residual response, clipping bounds, and
cardinal difference divisor alongside the network. The current checkpoint
format requires retraining upscalers saved with learned response scales.
Python inference uses the z0 checkpoint's elevation normalization. The export writes that
normalization to `dataset_stats.json` for web model bundling.

Normal runs record the reference source, resolved artifact paths, and patch
calibration in `training_config.json`. They save `dataset_stats.json` and record
completed steps in `training_state.json`. Runs at z1–z10 also save `patch_mean_pdf.pt`.
The reference source and calibration are training dependencies. Use the
[profiling guide](../../../../docs/zn-map-upscaler-profiling.md) for capture
options and artifacts.
