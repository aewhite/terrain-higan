# Research tools

Offline analysis commands use the project data and output directories defined by `terrain_higan.paths`.

- `python -m terrain_higan.research.analyze_patches --device cpu` reads ETOPO shards and writes reports and patch-mean PDFs under `data/analysis/`.
- `python -m terrain_higan.research.plot_dct_histograms --source raw` reads z7–z10 ETOPO shards and writes charts under `runs/raw_dct_histograms/`. Use `--source residual` for residual histograms.

Each command supports `--help` for input and output overrides.
