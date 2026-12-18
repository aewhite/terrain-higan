# Research tools

Offline analysis commands use the project data and output directories defined by
`terrain_higan.paths`. The [environment guide](environment.md#dataset-training-calibration)
covers the separate commands that produce training artifacts.

## Patch analysis

```sh
python -m terrain_higan.research.analyze_patches --device cpu
```

By default the analyzer scans the available ETOPO z0–z10 and FABDEM z11–z14
shards. It writes `patch_analysis.pdf`, one `zN_analysis.png` per level, and
`zN_patch_mean_pdf.pt` under `<data>/analysis/`. Use `--z-levels` to select a
subset. This example writes the z11 FABDEM report separately.

```sh
python -m terrain_higan.research.analyze_patches --z-levels 11 --output-dir data/analysis/fabdem_z11
```

FABDEM shards default to `<data>/datasets/fabdem/v1.2`. Use `--base-dir` for a
custom shard root and `--fabdem-patch-size` for another even size of at least 4.
`--sample-size` caps the fit sample at the first N patches in shard order.
Aggregate statistics still use the full scan.

Analysis uses shared ETOPO z0 normalization and adds fixed-seed Gaussian noise
with a standard deviation of 1 mm. It counts flat patches before adding noise
and includes them in the fits. The report shows deviations from the patch
mean and residuals against the nearest-upsampled, 2×2-average-pooled patch.
Above z0 it also shows centered pooled structure and scale-invariant structure
and residuals normalized by the pooled patch's population standard deviation.
The asinh fits aim for unit population standard deviation and peak magnitude
5. Log histograms omit empty bins, and signed axes use symmetric log scaling.

At z1–z14, the report compares linear and asinh scaling for cardinal differences
on the 2× bilinear grid of each average-pooled target patch. The analysis drops
the outermost bilinear samples before collecting neighbor pairs. It uses up to
the first 32,768 patches per level within `--sample-size`, before adding noise.
Both fits use all sampled edges, including zeros, and target unit population
standard deviation over both directions of each pair. The charts show raw
nonzero magnitudes, the two signed distributions on a shared scale, and
P50/P95/P99 among nonzero magnitudes for each transform.

## DCT diagnostics

```sh
python -m terrain_higan.research.plot_dct_histograms --source raw
```

Both modes sample patches from z7–z10 ETOPO and balance the sample by patch
mean. Raw mode normalizes with the shared z0 statistics and centers each
patch. `--source residual` analyzes patch-standardized nearest-upscaling
residuals. Each mode computes spectral scale factors and fits independent asinh
multipliers for unit population standard deviation. The multipliers and their
achieved standard deviations are saved in `*_asinh_scales.csv` with a
companion PNG.

The DCT fits extrapolate each non-DC cell's mean log magnitude through z9
and z10 to predict z11–z20. Exponentiating gives geometric-mean magnitudes.
The outputs include fits, predictions, and the exact chart points with their
generation timestamp. Both linear and log plots use a magnitude floor of
`1e-12` when computing those statistics.

The charts and CSVs go under `<runs>/raw_dct_histograms/` or
`<runs>/residual_dct_histograms/`. By default the raw prediction CSV goes to
`<data>/analysis/raw_dct_predictions.csv`. Set `--output-dir` to put all outputs
from the selected mode in one directory. Use `--help` for sampling options.

## Training diagrams

On macOS, install the D2 CLI with `brew install d2`. From the configured
Python environment, generate the diagrams with:

```sh
python -m terrain_higan.research.training_diagrams
```

Open `runs/training_diagrams/viewer.html` in your browser. The file contains all
boards and works offline when opened directly from disk. Drag to pan, scroll to
zoom, or use the zoom buttons and **Fit**. Select a model family, then a zoom to
drill down into its inputs, normalization, losses, and exports. Frozen model
inputs link to their own flows. Dashed arrows in the overview indicate
dependencies that apply when critic interpolation is enabled.

The ETOPO branch traces how raw shards and the shared z0 normalization become
the [patch-mean PDFs used for training](environment.md#dataset-statistics-and-patch-mean-pdfs).

Share `viewer.html` on its own or keep the `interactive/` directory together
when sharing the linked SVGs. The `static/` directory contains a standalone
`overview.svg` and one standalone SVG per model and zoom. `training.d2` is the
source for the linked report.

The command runs locally without CUDA, checkpoints, or datasets. Its default
output is relative to this checkout so a remote runs-directory override does
not affect it. Use `--output-dir` to write elsewhere or `--d2` to specify a
local D2 executable.
