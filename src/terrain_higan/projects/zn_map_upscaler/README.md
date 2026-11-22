# Map upscaler training

Train one target zoom using materialized predecessor maps, real or generated references,
and the shared z0 elevation calibration. ETOPO reference selection also needs the
target zoom's patch-mean PDF.

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

Upscaler checkpoints use safetensors with an ordered list of PyTorch layers in
their JSON metadata. Training previews and standalone inference rebuild the
network from these layer names and constructor arguments.

Map models always reconstruct on a 2× nearest-neighbor baseline in training,
native inference, and exports. There is no configurable baseline mode or
baseline-mode checkpoint metadata.

Set the complete architecture on `ZnUpscalerConfig.model_layer_specs` in `config.py`:

```python
model_layer_specs = "c256/k3 c256/k3/d2 shuffle/2 c64/k3 c16/k3 c4/k1 c1/k1"
```

Each convolution specifies its channel count and kernel together; `d2` is dilation
and `shuffle/2` doubles spatial resolution. The last convolution is linear; hidden
layers use LeakyReLU. Keep the existing 16-pixel shrink and 2x scale required by
map alignment. There is no separate channel-size tuple to synchronize. Override
the string with `--model-layer-specs` if needed. The full spec and loss weights are
saved in `training_config.json`. Checkpoint export describes the instantiated
layers so the training string stays in the training configuration.

The sequential network receives nine coarse channels: parent elevation, its four
sin/cos features, and four noise channels. The middle shuffle is followed directly
by the fine convolutions. Final dimensions are `(2H-16) x (2W-16)`, with a 9x9
maximum parent receptive field.

The high sin/cos frequency is `0.25 * exp(-f)` cycles per normalized elevation
unit, where `f` learns the mean log magnitude of nonzero horizontal and vertical
pixel differences in the generator's parent maps. The squared-error loss on
`f` gives a quarter-cycle per typical pixel step. Flat batches leave `f`
unchanged. The low frequency is one eighth of the high frequency.

`f` shares the generator scalar optimizer group and cache with the sinh input
scale. Only the log-step loss updates `f`. Checkpoints store its learned
value with the generator weights. Inference, exports, and TensorBoard previews
derive both frequencies from it.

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

For z11–z20, both reference-source settings use the frozen stochastic patch
refiner trained at z10. The default checkpoint is
`<models>/stochastic_patch_refiner/latest/generator.pt`. Use `--refiner-path`
to choose a different checkpoint in the chain or the single-level trainer.

After selecting the predecessor maps, the trainer samples one 5×5 crop inside
each selected 6×6 metric region. The refiner produces a 10×10 reference using
the crop and its mean, with fresh independent noise. Flat crops expand to
10×10 by nearest-neighbor duplication. Each reference receives an independent
random rotation or reflection. The trainable generator samples its own 10×10
output at the corresponding parent-aligned location.

These runs use the predecessor map pool and the refiner checkpoint. Training
also rebuilds the input-map patch-mean PDF for selection. To generate optional
analysis stats and a reference patch-mean PDF from the same refiner, run

```sh
python -m terrain_higan.etopo.generate_dataset_stats 11 --device cuda:0
```

The stats command draws seeded, mean-balanced 5×5 crops from the predecessor
maps and generates reference and parent pairs in matching orientations for
residual analysis. Use `--maps-dir` and `--refiner-path` to override its inputs.
z11 reads `maps/z10`, z12 reads `maps/z11s`, and later levels follow the same
pattern.

Use `--base-dir` to override the ETOPO root. Calibration and PDFs live under
`<data>/stats/zN/`; override the PDF with `--patch-mean-pdf-path`. For z1-z10, real patch selection is independent of selected input means and
upscaler outputs. Each z1-z10 reference patch independently receives one of the eight quarter-turn
rotation/reflection orientations before critic and hyperplane evaluation. This
preserves its pixel elevations and mean without interpolation.

Training samples generated elevation patches at the selected output coordinates.
The trainer subtracts each patch's mean and applies `asinh(exp(hs) * centered_patch)`.
The critic and random hyperplanes see these same normalized patches. The critic
uses the original mean as context in its first `ContextAwareConv2d`. The layer
convolves the detail and then fuses the mean with the spatial features using a
1×1 convolution. The critic uses the patch-size layer specifications, LeakyReLU
hidden activations, and an unrestricted score head. Hyperplane directions are
redrawn each batch.

Real and generated patches share one critic forward pass. The generator and
critic gradients are computed separately before either optimizer steps. The
critic uses its adversarial ELU and score regularizers. The real normalized
pixel population supplies the only gradient for the input log scale through the
loss `mean² + (std − 1)²`, using population standard deviation. The generator
uses `sinh(exp(hs) * raw)` to map its prediction to a linear residual. Its objective
includes the adversarial ELU, sorted hyperplane MSE, and aligned parent mean
loss. The raw generator
output before `ScaledSinh` also uses `mean² + (std − 1)²` over the entire
batch and all map pixels. TensorBoard records this term as `loss/raw_moments`
before applying `raw_moments_loss_weight`.

Each training run tracks the lowest and highest reference elevations and
residuals observed so far in shared z0 units. Reference residuals subtract the
nearest-neighbor expansion of each patch’s 2×2 block averages. The generator
clips the residual before adding the nearest-neighbor parent, then clips the
combined elevation. Saturated values pass gradients that move predictions
toward the observed interval.

The parent-mean loss compares each aligned 2×2 child block with its input parent
across the full metric window. For a 10×10 critic patch, the loss covers the
entire 12×12 output window and its 6×6 parent window. It divides the mean
squared elevation error by the batch's mean absolute reference residual and
uses a default weight of 0.2. Numerically flat reference batches use the
unscaled mean squared error. TensorBoard's parent-drift diagnostics report meters.

The generator scalars and critic input log scale use `scalar_learning_rate`.
Runs cache the generator scalars in
`<models>/zn_map_upscaler/<level>/response_scalars.json` at image-logging steps
and after training. The newest compatible checkpoint can fill in missing scalars.
TensorBoard logs the learned values, raw generator moments, and normalized
real-patch moments.

TensorBoard logs individual loss terms (including `loss/critic_adversarial` for
the ELU term), critic scores, equal-sized pixel
histograms under `elevations/real` and `elevations/generated`, actual patch means
under `elevations/real_means` and `elevations/generated_means`, and per-probe
histograms under `probes/<index>/real` and `probes/<index>/generated`.
Normalized previews use the same calibrated tensors as training. Critic-extreme
previews and output-parent drift diagnostics remain available. The former
reference-generator target/error diagnostics have been removed.

Upscaler checkpoints store the response weights, architecture, final clip bounds,
and learned log pixel step. Python inference uses the z0
checkpoint's elevation calibration. The export writes the shared calibration to
`dataset_stats.json` for web model bundling.

Normal runs save `training_config.json` with the selected source and resolved artifact paths,
`dataset_stats.json`, and `training_state.json` with completed
steps. Real mode also saves `patch_mean_pdf.pt`. Profiling includes reference generation
or real loading/selection, normalization, and hyperplane
ranges; `--profile-only` skips durable model artifacts and map materialization.
After normal training, export and map-pool materialization follow the existing
workflow. Generator architecture, noise inputs, receptive field, tiled geometry,
and inference/export signatures are independent of the reference source.
The reference source and calibration are training-only dependencies.
