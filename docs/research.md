# Research tools

Offline analysis commands use the project data and output directories defined by `terrain_higan.paths`.

- `python -m terrain_higan.research.analyze_patches --device cpu` analyzes available ETOPO z0–z10 and FABDEM z11–z14 shards. Reports and patch-mean PDFs go under `data/analysis/`.
- `python -m terrain_higan.research.plot_dct_histograms --source raw` reads z7–z10 ETOPO shards and writes charts under `runs/raw_dct_histograms/`. Use `--source residual` for residual histograms.

Each command supports `--help` for input and output overrides.

To analyze just the FABDEM z11 dataset:

```sh
python -m terrain_higan.research.analyze_patches --z-levels 11 --output-dir data/analysis/fabdem_z11
```

FABDEM shards default to `<data>/datasets/fabdem/v1.2`. Use `--base-dir` for a
custom shard root and `--fabdem-patch-size` for another even size of at least 4.
Analysis uses the shared ETOPO z0 normalization.

At z1–z14, the report compares linear and asinh scaling for cardinal differences
on the 2× bilinear grid of each average-pooled target patch. The analysis drops
the outermost bilinear samples before collecting neighbor pairs. It uses up to
the first 32,768 patches per level within `--sample-size`, before adding noise.
Both fits use all sampled edges, including zeros, and target unit population
standard deviation over both directions of each pair. The charts show raw
nonzero magnitudes, the two signed distributions on a shared scale, and
P50/P95/P99 among nonzero magnitudes for each transform.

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

The ETOPO branch shows how `python -m terrain_higan.etopo.generate_dataset_stats N`
reads the raw shards at zoom `N` and writes the training density to
`stats/zN/patch_mean_pdf.pt` under the data root. It fits the density in shared
z0 elevation units, using the z0 stats before fitting z1–z10.

Share `viewer.html` on its own or keep the `interactive/` directory together
when sharing the linked SVGs. The `static/` directory contains a standalone
`overview.svg` and one standalone SVG per model and zoom. `training.d2` is the
source for the linked report.

The command runs locally without CUDA, checkpoints, or datasets. Its default
output is relative to this checkout so a remote runs-directory override does
not affect it. Use `--output-dir` to write elsewhere or `--d2` to specify a
local D2 executable.
