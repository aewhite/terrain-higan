# Reading the patch refiner's TensorBoard outputs

Events are written to `<runs>/stochastic_patch_refiner/<run>/`. The step axis is
the training iteration. There are two cadences:

- **Log cadence:** `--log-every-steps` controls training loss scalars and the
  ordinary residual, score, and elevation histograms.
- **Image cadence:** `--image-every-steps` controls all previews, fixed-parent
  diversity, and the real/generated probe-value histograms.

Training losses, scores, and hyperplane projections describe the current batch
before its optimizer update. Image previews and diversity use the updated
generator on a fixed set of parents and two fixed noise realizations selected at
the first step. Those previews are training examples, not held-out validation.

## Compare the images

Start with **`images/local_comparison`** and **`images/residual_comparison`**.
Each row refers to one fixed parent, and columns show corresponding versions of
that same terrain. Fixed examples, fixed noise, and fixed reference-derived
scales make changes comparable across steps.

| Image tag | Contents and interpretation |
| --- | --- |
| `images/local_comparison` | Four columns: nearest-expanded parent, real target, generated A, generated B. Grayscale shows elevation relative to the real patch mean. Each row uses one symmetric range, `±max(abs(real - mean(real)))`, shared by all four columns. Local ridges and depressions become visible even when absolute elevations differ very little. |
| `images/residual_comparison` | Three columns: real, generated A, generated B, each with the expanded parent subtracted. Blue is below the parent, white is zero, and red is above it. Each row shares `±max(abs(real - expanded_parent))`. This isolates detail added within the parent's 2×2 blocks. |
| `images/parent` | The fixed 5×5 parents expanded to 10×10 with nearest-neighbor interpolation, shown using the global terrain palette. This is the baseline before adding detail. |
| `images/real` | The corresponding real z10 targets, using the same global palette and sample order. |
| `images/generated_a` | Refinements from fixed noise A, using the global palette. |
| `images/generated_b` | Refinements of the same parents from independent fixed noise B, using the global palette. Differences from A reveal stochastic variation. |

The global palette preserves absolute elevation context, but its world-wide
range can make small z10 variations look flat. The two comparison images provide
the detail views. Their row labels show the real mean elevation and the display
half-range in **meters**. In the residual view, the range is centered on zero;
the labeled mean still identifies the terrain's absolute elevation context.

Generated columns are never independently contrast-stretched. If generated
detail is one quarter of the real amplitude, it uses one quarter of the color
range. If it exceeds the real-derived range, colors saturate. This deliberately
exposes amplitude mismatch. Compare the labeled ranges when comparing different
rows; each row has its own scale.

Flat targets and flat pooled parents are excluded during loading. A nonflat
target can still have exactly zero residual detail; in that case the residual
display range falls back to the parent's standard deviation. Generated amplitudes
never determine the display scale.

Real and generated detail are alternative realizations. They need plausible
conditional statistics, not matching individual pixels or identical ridge shapes.

## Scalar outputs

Let `r` and `f` be the critic's real and generated scores. Higher scores mean
more real-like according to the critic. Scores are unrestricted, not
probabilities. Let `H` denote the unweighted hyperplane loss described below.

The following scalars use the **log cadence**, except diversity.

| Scalar tag | Meaning |
| --- | --- |
| `loss/generator` | Generator adversarial loss plus the weighted hyperplane loss. |
| `loss/generator_adversarial` | `mean(ELU(-f))`: the generator's effort to obtain higher critic scores. Lower means it is doing better against the current critic, not necessarily that terrain quality improved. |
| `loss/generator_hyperplane` | `H`: mean squared discrepancy between sorted real/generated normalized candidate projections. The logged value is unweighted. |
| `output_response/{hs,vs}` | Two learned `ScaledSinh` log scales after the optimizer update. |
| `loss/critic` | Total critic objective: adversarial loss plus `critic_center_loss_weight * center` and `critic_l1_loss_weight * l1`. This is what updates the critic. |
| `loss/critic_adversarial` | `mean(ELU(f)) + mean(ELU(-r))`. The critic lowers this by scoring real examples higher and generated examples lower. |
| `loss/critic_center` | Squared combined mean of real and generated scores. Penalizes drift of the score center away from zero. Logged before applying its weight. |
| `loss/critic_l1` | Mean absolute score over both populations. Discourages excessive score magnitudes. Logged before applying its weight. |
| `preservation/parent_max_error` | Largest absolute difference between `avg_pool2d(generated, 2)` and its parent anywhere in the current batch. It should stay near floating-point error. Units are shared z0-normalized elevation; multiply by the saved z0 standard deviation to obtain meters. |
| `diversity/fixed_parent_rms` | At the **image cadence**, RMS elevation difference between generated A and B over all preview pixels. Measures effective noise sensitivity for fixed parents. Units are shared z0-normalized elevation; multiply by z0 standard deviation for meters. A value near zero can indicate ignored noise, but larger values can also mean excessive roughness. |

ELU adversarial losses can be negative. They are not cross-entropy or error
rates, and zero is not a universal optimum. Interpret generator and critic
losses together with the score distributions and image/detail statistics.

## Histogram outputs

At the **log cadence**:

| Histogram tag | Population and interpretation |
| --- | --- |
| `candidates/real_asinh` | Real patches transformed by `asinh(2 * (patch - mean) / std)` using each patch's own statistics and the dtype epsilon floor on std. |
| `candidates/generated_asinh` | Generated patches transformed using each generated patch's own statistics. |
| `scores/real` | Critic scores for real examples. The critic sees normalized fine and coarse terrain with their respective means and log standard deviations. |
| `scores/generated` | Critic scores of current generated examples. Strong separation means the critic can distinguish the populations; overlap alone can also reflect an ineffective critic. |
| `elevations/means` | One actual parent mean per selected training example. Shows which elevation contexts the mean-balanced sampler is presenting. These are shared z0-normalized units, not meters; convert with `mean_m + value * std_m`. |
| `elevations/log_std` | Natural logarithm of each parent's population standard deviation in shared z0-normalized units. This is the second scalar context supplied to generator and critic. Convert to meter-space std with `exp(value) * std_m`. Very negative values identify nearly flat parents. |

Format-5 runs project the same normalized full candidates consumed by the
critic. Earlier runs projected parent-relative residuals, so their probe
histograms and hyperplane losses measure different quantities.

At the **image cadence**:

| Histogram tag | Population and interpretation |
| --- | --- |
| `probes/{index}/real` | One signed projection value per real patch for that probe's random unit direction, applied to the normalized candidate. |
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
