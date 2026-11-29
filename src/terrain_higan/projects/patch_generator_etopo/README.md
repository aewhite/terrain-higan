# Elevation-conditioned ETOPO patch generator

Train a separate model for each level from z0 through z20. The module entry
point trains z11 through z20 in order by default. Use `--z-level` to train one
level, or call
`train_patch_generator(PatchGeneratorConfig(z_level=N))` from Python.

```sh
python -m terrain_higan.projects.patch_generator_etopo.train --z-level 10 --device cuda:0
python -m terrain_higan.projects.patch_generator_etopo.train --device cuda:0
```

Training requires CUDA. For z0–z10, use physical ETOPO shards and the level's
sampling PDF at `data/stats/zN/patch_mean_pdf.pt`. Generate calibration with
`python -m terrain_higan.etopo.generate_dataset_stats N`.

For z11–z20, train in order starting from a z10 checkpoint. The trainer loads
the previous level's `latest/generator.pt`
from the patch generator's model directory and the frozen z10 refiner from
`<models>/stochastic_patch_refiner/z10/latest/generator.pt`. Use `--predecessor-path`
or `--refiner-path` to select a specific checkpoint. In a multi-level run,
`--predecessor-path` applies to z11, and subsequent levels use the checkpoint
just produced by the previous level. This path uses shared z0
calibration and requires no destination-level shards or sampling PDF.

Each synthetic reference starts with a full patch from the predecessor,
conditioned on a mean drawn uniformly from the destination zoom's sampling
range. Its bounds interpolate independently from −10,773 and 8,465 m at z10
to −10,935 and 8,848 m at the project's maximum zoom. The trainer converts
those bounds to shared z0-normalized units before sampling. It then
chooses one random 5×5 crop and refines it to 10×10 with fresh noise and the
crop's actual mean. Flat crops use nearest-neighbor expansion. Each output
enters the training batch directly. Both reference sources apply random quarter
turns and reflections and condition training on the final patch's actual mean.
Crop means can differ from the sampled full-patch means and can extend beyond
the sampling range.

The generator requires explicit zoom level, patch size, encoder specs, and
generator specs. Defaults live in
training config. It has no dependency on dataset statistics or elevation
normalization objects. Noise is `[B,1,P+4,P+4]`; both convolution branches also
receive x/y coordinates spanning [-2,2], and elevation conditions their context.

Raw predictions pass through `ScaledSinh` using `exp(vs) * sinh(exp(hs) * x)`.
Both learned log scales start at zero. A linear head on the encoded context and target elevation predicts one log
scale per patch. Its exponential starts at one and rescales the response before
mean correction and critic/probe normalization. Subtracting each patch's mean
deviation and adding the requested elevation enforces its target mean.
There is no output or residual clipping.

The loader and generator supply patches in shared z0-normalized elevation
units. For each patch, training computes its mean, population standard
deviation, and `asinh_patch = asinh(2 * (patch - mean) / std)`. It floors
`std` at the input dtype's epsilon to keep flat patches finite.
Random hyperplanes project `asinh_patch` and match sorted projection
distributions. The convolutional critic scores the same `asinh_patch` with
`[mean, log(std)]` as context, so relief amplitude remains available after
local normalization. Training also penalizes
the mean squared removed per-patch drift in shared elevation units. Adversarial losses
use the shared ELU objectives and critic centering/L1 penalties.

`forward` returns only the elevation patches in eval mode. In training mode,
it returns patches, asinh patches, removed drift, raw network predictions,
positive output scales, patch means, and log standard deviations. Elevations remain
in shared z0-normalized units.

TensorBoard patch previews show `(patch - mean) / std` independently for each
patch, with one shared color scale in standard-deviation units. Matplotlib titles
show the original mean elevation and population standard deviation in meters.
Flat patches display uniformly with zero standard deviation. Real, generated,
and fixed-noise previews use the same rendering.

Artifacts live under `data/models/patch_generator_etopo/zN/<timestamp>/` and logs
under `runs/patch_generator_etopo/zN/<timestamp>/`. Checkpoints use format 13
and store the architecture, level, learned state, and observed training range.
PT2 and ONNX exports return patches with dynamic batch size. The accompanying
`generator.json` records the architecture and `target_elevation_range` as
`[minimum, maximum]` in shared z0-normalized units, or `null` before the model
has seen any training targets. Evaluation calls leave the range unchanged.
Use `torch.inference_mode()` with loaded PT2 modules and do not call `.eval()`.

```sh
python -m pytest tests/projects/patch_generator_etopo
python -m pytest -m export tests/projects/patch_generator_etopo
```

The learned response parameters are saved with the generator.

The generator's Adam optimizer uses `learning_rate` for network weights and
`scalar_learning_rate` (default `1e-3`) for `hs` and `vs`. New runs reuse
these values from `data/models/patch_generator_etopo/zN/scalar_parameters.json`
under the configured model directory. The cache updates at checkpoint intervals
and whenever training exits normally or through Ctrl+C; a hard kill retains the
last saved cache. Non-finite values do not overwrite a good cache.
If no cache exists, training seeds it from the newest level checkpoint containing
both parameters. Network weights and optimizer moments start fresh. To reset
the scalars, edit both values in the cache to zero. Deleting it will seed it
again from an existing compatible checkpoint.
