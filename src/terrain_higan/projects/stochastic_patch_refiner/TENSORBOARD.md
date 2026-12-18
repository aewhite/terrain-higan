# Reading the patch refiner's TensorBoard outputs

Events are written to `<runs>/stochastic_patch_refiner/zN/<run>/`. The step axis is
the training iteration. There are two cadences:

- **Log cadence:** `--log-every-steps` controls training loss scalars and the
  ordinary residual, score, and elevation histograms.
- **Image cadence:** `--image-every-steps` controls all previews, fixed-parent
  diversity, and the real/generated probe-value histograms.

Training losses, scores, and hyperplane projections describe the current batch
before its optimizer update. Image previews and diversity use the updated
generator on a fixed set of parents and two fixed noise realizations selected at
the first step. Those previews are training examples, not held-out validation.

## Main refiners

For `--source main`, `routing/` shows mean branch weights, the FABDEM weight
histogram, and the fractions below, between, and above the elevation gates.
`loss/predecessor/critic_interpolation` and `loss/fabdem/critic_interpolation`
show each branch's interpolation contribution after applying routing weights.
Start with `images/local_comparison` and `images/residual_comparison`. These
show the same fixed parents at every image step, with samples from each
elevation band present in the first batch. Each row shows the active teachers
and two student draws with fixed noise. Both comparison views label the parent
mean and FABDEM weight. The two student draws share the same display range as
the active teachers. A gray `Weight 0` panel marks an inactive teacher.

`images/parent`, `images/generated_a`, and `images/generated_b` use the global
terrain palette. The per-branch teacher and student grids use matching subsets
of the fixed parents. The student grids show draw A. Parent-preservation error
and noise sensitivity appear under `preservation/parent_max_error` and
`diversity/fixed_parent_rms`.

## Compare the images

Start with **`images/local_comparison`** and **`images/residual_comparison`**.
Each row refers to one fixed parent, and columns show corresponding versions of
that same terrain. Fixed examples, fixed noise, and fixed reference-derived
scales make changes comparable across steps.

| Image tag | Contents and interpretation |
| --- | --- |
| `images/local_comparison` | Four columns: nearest-expanded parent, real target, generated A, generated B. Grayscale shows elevation relative to the real patch mean. Each row uses one symmetric range, `±max(abs(real - mean(real)))`, shared by all four columns. Local ridges and depressions become visible even when absolute elevations differ very little. |
| `images/residual_comparison` | Three columns: real, generated A, generated B, each with the expanded parent subtracted. Blue is below the parent, white is zero, and red is above it. Each row shares `±max(abs(real - expanded_parent))`. This isolates detail added within the parent's 2×2 blocks. |
| `images/parent` | The fixed parents expanded by 2× with nearest-neighbor interpolation, shown using the global terrain palette. This is the baseline before adding detail. |
| `images/real` | The corresponding real targets, using the same global palette and sample order. |
| `images/generated_a` | Refinements from fixed noise A, using the global palette. |
| `images/generated_b` | Refinements of the same parents from independent fixed noise B, using the global palette. Differences from A reveal stochastic variation. |

The global palette preserves absolute elevation context, but its world-wide
range can make small elevation variations look flat. The two comparison images provide
the detail views. Their row labels show the real mean elevation and the display
half-range in **meters**. In the residual view, the range is centered on zero;
the labeled mean still identifies the terrain's absolute elevation context.

Both comparison images show a critic score beneath each real and generated
patch. The scores come from the updated critic evaluating the same fixed
examples and parent context shown in the images. Higher scores indicate that
the critic finds the patch more real-like.

Generated columns are never independently contrast-stretched. If generated
detail is one quarter of the real amplitude, it uses one quarter of the color
range. If it exceeds the real-derived range, colors saturate. This deliberately
exposes amplitude mismatch. Compare the labeled ranges when comparing different
rows; each row has its own scale.

Training adds 1 mm of Gaussian noise before selecting patches and pooling
parents. The display uses the real residual span and falls back to the parent
standard deviation for zero residual detail.

Real and generated detail are alternative realizations. They need plausible
conditional statistics, not matching individual pixels or identical ridge shapes.

## Scalar outputs

Let `r` and `f` be the critic's real and generated scores. Higher scores mean
more real-like according to the critic. Scores are unrestricted, not
probabilities. Let `H` denote the unweighted hyperplane loss described below.

The following scalars use the **log cadence**, except diversity.

| Scalar tag | Meaning |
| --- | --- |
| `loss/generator` | Generator adversarial loss plus the weighted hyperplane and parent mean losses. |
| `loss/generator_adversarial` | `mean(ELU(-f))`: the generator's effort to obtain higher critic scores. Lower means it is doing better against the current critic, not necessarily that terrain quality improved. |
| `loss/generator_hyperplane` | `H`: mean squared discrepancy between sorted real/generated calibrated SI residual projections. The logged value is unweighted. |
| `loss/generator_parent_mean` | Mean square of the signed 2×2 block means removed from the generated residuals after inverse asinh. The residuals are in linear SI units. The logged value is unweighted. |
| `loss/critic` | Total critic objective, including adversarial loss and weighted center, L1, and interpolation losses. |
| `loss/critic_adversarial` | `mean(ELU(f)) + mean(ELU(-r))`. The critic lowers this by scoring real examples higher and generated examples lower. |
| `loss/critic_center` | Squared combined mean of real and generated scores. Penalizes drift of the score center away from zero. Logged before applying its weight. |
| `loss/critic_l1` | Mean absolute score over both populations. Discourages excessive score magnitudes. Logged before applying its weight. |
| `loss/critic_interpolation` | Unweighted mean of the two hinges `relu(fake_score - toward_score)` and `relu(away_score - fake_score)` for pairs with `fake_score < real_score`. The sampled points are mirrored around the fake residual on the real–fake line. Zero when there are no eligible pairs or the loss is disabled. |
| `preservation/parent_max_error` | Largest absolute difference between `avg_pool2d(generated, 2)` and its parent anywhere in the current batch. It should stay near floating-point error. Units are shared z0-normalized elevation; multiply by the saved z0 standard deviation to obtain meters. |
| `diversity/fixed_parent_rms` | At the **image cadence**, RMS elevation difference between generated A and B over all preview pixels. Measures effective noise sensitivity for fixed parents. Units are shared z0-normalized elevation; multiply by z0 standard deviation for meters. A value near zero can indicate ignored noise, but larger values can also mean excessive roughness. |

ELU adversarial losses can be negative. They are not cross-entropy or error
rates, and zero is not a universal optimum. Interpret generator and critic
losses together with the score distributions and image/detail statistics.

## Histogram outputs

At the **log cadence**:

| Histogram tag | Population and interpretation |
| --- | --- |
| `residuals/real_asinh` | Real detail relative to the parent, divided by the pooled parent's standard deviation and transformed with the zoom's calibrated SI asinh response. |
| `residuals/generated_asinh` | The calibrated, block-projected residual returned by the generator during training. |
| `residuals/block_means_before` | Signed mean subtracted from each generated 2×2 residual block, in linear SI units. This shows the direction and size of the corrections. |
| `scores/real` | Critic scores for real examples. The critic sees calibrated residuals and the parent's SI structure, mean, and log standard deviation. |
| `scores/generated` | Critic scores of current generated examples. Strong separation means the critic can distinguish the populations; overlap alone can also reflect an ineffective critic. |
| `elevations/means` | One actual parent mean per selected training example. Shows which elevation contexts the mean-balanced sampler is presenting. These are shared z0-normalized units, not meters; convert with `mean_m + value * std_m`. |
| `elevations/log_std` | Natural logarithm of each parent's population standard deviation in shared z0-normalized units. This is the second scalar context supplied to generator and critic. Convert to meter-space std with `exp(value) * std_m`. Very negative values identify nearly flat parents. |

Hyperplanes project the same calibrated SI residuals consumed by the critic.

At the **image cadence**:

| Histogram tag | Population and interpretation |
| --- | --- |
| `probes/{index}/real` | One signed projection value per real patch for that probe's random unit direction, applied to the calibrated SI residual. |
| `probes/{index}/generated` | The corresponding values for generated patches, using the exact same direction and normalization. Compare its center, spread, and tails with the real histogram for that index at the same step. |

With the current 16 probes, indices run from 0 through 15. These tags match the
other training projects. They contain actual projection values, not squared
errors, and can be negative. Matching real/generated histogram shapes indicates
agreement along that sampled direction, but does not establish complete spatial
or conditional agreement.

The training loss still sorts each population's projection values independently
and compares them by rank. Its aggregate remains the scalar
`loss/generator_hyperplane`; probe-loss histograms are no longer emitted.

Directions are redrawn independently each training step, so a direction's index
does not track a persistent feature over time. Compare real and generated values
within the same step and index. These histograms use the current training batch
and its actual projections, not the fixed image previews. Values are dimensionless
and have no loss weight applied.

## Practical reading order

1. Check `preservation/parent_max_error` for broken reconstruction or numeric issues.
2. Compare the real and generated columns in the residual view for detail
   amplitude, block artifacts, and spatial character.
3. Compare A and B alongside `diversity/fixed_parent_rms` to see whether noise
   changes detail without changing coarse structure.
4. Compare residual histograms and paired probe-value histograms for distribution mismatch.
5. Use critic scores and adversarial losses to assess the training balance.

These outputs describe training behavior. Use the separate held-out evaluation
command in the [README](README.md#diagnostics-and-held-out-evaluation) to assess
generalization and quantitative residual/slope/spectral statistics.
