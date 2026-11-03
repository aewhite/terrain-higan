# Map upscaler training

Train one target zoom using materialized predecessor maps, ETOPO reference shards,
and that zoom's analysis PDF and hyperplanes:

```sh
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

The trainer rebuilds the input-map PDF from the predecessor pool, samples metric
crops with their convolution context, and performs the existing capped inverse-PDF
selection. Defaults remain 16,384 candidate maps and 512 selected maps per step.
It independently loads 16,384 real patch candidates and selects 512 using the
analysis patch-mean PDF and the same capped inverse-density policy. Both populations
always have the same count. `--input-maps-per-batch` controls both candidate pools;
`--patches-per-batch` controls selected patches per population.

Physical levels z1-z10 read their own ETOPO shards. Synthetic z11-z20 read z10
10x10 patches and apply the existing mean-preserving deviation scale directly
from z10 to the target zoom before selection. These are the same synthetic targets
used by patch analysis. Each target zoom uses its own PDF and hyperplane export.
Upscaler model/map directories keep their `z11s` through `z20s` names.

Use `--base-dir` to override the ETOPO root. The analysis artifacts default to
`<data>/analysis/zN_patch_mean_pdf.pt` and `zN_patch_hyperplanes.pt`; override them
with `--patch-mean-pdf-path` and `--hyperplanes-path`. No patch-generator checkpoint
is loaded. Real patch selection is independent of selected input means and
upscaler outputs, so model bias cannot shift the reference distribution.
Each selected real patch independently receives one of the eight quarter-turn
rotation/reflection orientations before critic and hyperplane evaluation. This
preserves its pixel elevations and mean without interpolation.

Training samples final generated elevation patches using the existing output
coordinates. Both populations use canonical
`asinh((patch - mean(patch)) / divisor)` inputs for the shared `PatchCritic` and
fixed hyperplane projections. Each population's actual mean is a separate critic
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
```

Residual bounds and whole-map mean losses retain their behavior and weights,
including level multipliers. Configure the distribution terms with
`--generator-hyperplane-loss-weight`, `--critic-center-loss-weight`, and
`--critic-l1-loss-weight`. Existing upscaler early stopping remains unchanged.

TensorBoard logs individual loss terms (including `loss/critic_adversarial` for
the ELU term), critic scores, equal-sized pixel
histograms under `elevations/real` and `elevations/generated`, actual patch means
under `elevations/real_means` and `elevations/generated_means`, and per-probe
histograms under `probes/<index>/real` and `probes/<index>/generated`.
Normalized previews use the same calibrated tensors as training. Critic-extreme
previews and output-parent drift diagnostics remain available. The former
reference-generator target/error diagnostics have been removed.

Upscaler outputs retain the responsive clip at
`TERRAIN_STATS[z_level].dataset_minimum_value` through `dataset_maximum_value`.
The canonical table is in `terrain_higan/constants.py`. Real patch values are
preserved after the synthetic-level transform; residual changes retain their
separate per-level limits. Distribution matching does not enforce a paired
reconstruction of parent terrain. The whole-map mean penalty does not enforce
every local patch mean.

Normal runs save `training_config.json` with resolved dataset/PDF/probe paths,
`patch_mean_pdf.pt`, `patch_hyperplanes.pt`, and `training_state.json` with completed
steps. Profiling includes real loading/selection, normalization, and hyperplane
ranges; `--profile-only` skips durable model artifacts and map materialization.
After normal training, export and map-pool materialization follow the existing
workflow. Generator architecture, noise inputs, receptive field, tiled geometry,
and inference/export signatures are unchanged by the switch to real targets.
The real shards and calibration are training-only dependencies.
