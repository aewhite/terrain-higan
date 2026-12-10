# Map upscaler training

Train a target zoom from z1 through z20 using materialized predecessor maps
and the shared z0 elevation normalization. Prepare the predecessor map pool
and shared z0 stats first. The zoom determines the reference source.

| Target zoom | Reference patches and calibration |
|---|---|
| z1–z10 | ETOPO shards at the target zoom. Prepare that zoom's patch-mean PDF. |
| z11–z14 | Measured FABDEM patches matched by mean elevation, with frozen z10 refiner targets for unmatched parent crops. |
| z15–z20 | Frozen z14 main refiner, applied to predecessor-map crops. |

Map and model artifacts for z11–z20 use the names `z11s` through `z20s`.

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

For z11–z14, prepare the FABDEM shards at the target zoom and export the z10
ETOPO patch refiner to its canonical checkpoint path. Use `--fabdem-base-dir`
to override the shard root. At each step, CUDA matches the selected 5×5 parent
crops to distinct 10×10 FABDEM candidates within elevation bands. The bands
are centered on multiples of `--fabdem-elevation-band-m` (50 m by default).
The z10 refiner fills each remaining slot using its actual parent crop.
Use `--no-fabdem-references` at z11–z14 to train against the main refiner for
comparison. The mixed reference path uses critic interpolation weight zero.

`<analysis-dir>/zN/fabdem_coverage/<run>/` contains common-grid patch-mean PDFs,
counts of FABDEM matches and refiner fallbacks, and a coverage plot. The plot
compares the z10 baseline, the immediate predecessor, the selected parent
population, and the FABDEM candidates. It also shows matched parent standard
deviation by elevation band. TensorBoard logs the FABDEM share for each
logged training batch.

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

Training loads `<data>/stats/zN/calibration.json`. At z1–z10, a missing file,
residual geometric mean, or either cardinal difference asinh divisor triggers a fit
from the level's ETOPO shards.
At z11–z14 with FABDEM references, training fits calibration with the same
sampler it uses for training. At z15–z20, training fits calibration from
unblurred main refiner outputs sampled from the current predecessor maps.
The upscaler feature transform is `asinh(difference / cardinal_difference_asinh_divisor)`
in shared z0-normalized elevation units. It preserves the sign and compresses
large differences logarithmically. Calibration 2×2-average-pools up to 32,768
unjittered target patches, interpolates 2×, and fits the divisor for unit
population standard deviation over the valid horizontal and vertical edges,
including zeros. Each edge contributes two opposite signed differences.
For mixed FABDEM training, the cardinal fit uses the sampled generated parent
crops directly. The checkpoint embeds the divisor for inference and exports.

The trainer rebuilds the input-map PDF from the predecessor pool, samples metric
crops with their convolution context, and performs the existing capped inverse-PDF
selection. Defaults remain 16,384 candidate maps and 512 selected maps per step.
For z1–z10, training independently loads 16,384 ETOPO patch candidates and
selects 512 using the patch-mean PDF and the same capped inverse-density policy. Both populations
always have the same count. `--input-maps-per-batch` controls both candidate pools;
`--patches-per-batch` controls selected patches per population.

Use `--analysis-dir` to override the stats root. By default, calibration and
PDFs live under `<data>/stats/zN/`. At z1–z10, use `--base-dir` to override the
ETOPO root or `--patch-mean-pdf-path` to override the ETOPO PDF. At these zooms,
real patch selection is independent of selected input means and
upscaler outputs. Real rotations and reflections are off by default at every zoom.
Enable them with `--augment-real-patches` (config: `augment_real_patches=True`).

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

Critic interpolation defaults to a weight of zero at every zoom. Set
`--critic-interpolation-loss-weight` to a positive value to enable it. At
z1–z10, interpolation uses the matching stochastic patch refiner by default.
The refiner takes the 2×2-pooled generated patch and returns a refinement with the
same block means. Its nine noise channels reuse the upscaler's noise from the
same forward pass. The four patch-aligned values occupy the corners of each
3×3 noise group, and distinct values from the surrounding noise fill the other
five positions. For each refinement that scores above its generated patch,
the critic scores two points in linear elevation space, mirrored around the
generated patch on the line toward the refinement. The loss raises scores
below the generated score toward the refinement and lowers scores above it
in the opposite direction. The endpoint scores select eligible pairs, and
the detached generated score sets the threshold. Only the mirrored samples
supply gradients for this term.
Scores are averaged across each patch's critic outputs. TensorBoard logs the
unweighted loss under `loss/critic_interpolation`.

At each scalar logging step, TensorBoard records signed score changes relative
to the generated patch under `critic_interpolation/`. The `refiner_delta`
histogram includes every generated patch. The `toward_delta` and `away_delta`
histograms include the mirrored points for patches with a higher-scoring
refiner endpoint. The `eligible_fraction` scalar tracks how often that
happens. Negative toward changes and positive away changes contribute to the
loss. A large change in the expected direction appears in the histogram even
when it contributes zero to the loss.

The refiner checkpoint defaults to
`<models>/stochastic_patch_refiner/zN/latest/generator.pt` through z14 and
to `z14/latest/generator.pt` under the same root at z15–z20. Train and export
each required main refiner with `stochastic_patch_refiner.train --source main`
before starting the corresponding upscaler. Training at z11–z20 requires that
main refiner even when interpolation is disabled, and fails before calibration
if the checkpoint is missing. The `--refiner-path` option applies to the
interpolation refiner at z1–z10.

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

The frozen main refiner turns one 5×5 crop from each selected predecessor map
into a 10×10 real reference. The generator's patch comes from the same parent
location. Real rotations and reflections follow `--augment-real-patches`,
which defaults to off. Training and calibration both use unblurred refiner outputs.
These levels use the shared critic, hyperplane, and parent-mean losses.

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
The `normalization/real_mean` and `normalization/real_std` scalars summarize
the four calibrated difference channels. Critic-extreme
previews and output-parent drift diagnostics remain available. The former
reference-generator target/error diagnostics have been removed.

At every zoom, TensorBoard logs `images/large_scale_output_slope` on the same
steps as `images/large_scale_output_map`. The slope image shows the local slope
angle in grayscale using the same elevations as the color preview.

Upscaler checkpoints store the fixed residual response, clipping bounds, and
log pixel step alongside the network. The current checkpoint format requires
retraining upscalers saved with learned response scales. Python inference uses
the z0 checkpoint's elevation normalization. The export writes that
normalization to `dataset_stats.json` for web model bundling.

Normal runs record the reference source, resolved artifact paths, and patch
calibration in `training_config.json`. They save `dataset_stats.json` and record
completed steps in `training_state.json`. Runs at z1–z10 also save `patch_mean_pdf.pt`.
Profiling includes reference generation
or real loading/selection, normalization, and hyperplane
ranges; `--profile-only` skips durable model artifacts and map materialization.
After normal training, export and map-pool materialization follow the existing
workflow. Generator architecture, noise inputs, receptive field, tiled geometry,
and inference/export signatures are independent of the reference source.
The reference source and calibration are training-only dependencies.
