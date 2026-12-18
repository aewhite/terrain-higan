# Local setup and configuration

Install the development package
into your chosen environment with `python -m pip install -e '.[test]'`.
Training requires a CUDA-capable PyTorch installation and GPU. Inference and
preprocessing also support CPU. The inference API defaults to CPU; the image demo
selects CUDA when available. See `pyproject.toml` and
[test setup](../tests/README.md) for dependencies and supported runtimes.

## Directories

Development defaults derive from the checkout containing the source files and
work from any working directory after an editable install:

| Setting                     | Default relative to project root                                         |
|-----------------------------|--------------------------------------------------------------------------|
| `DATA_DIR`                  | `data/`                                                                  |
| `RUNS_DIR`                  | `runs/`                                                                  |
| `MODELS_DIR`                | `<data>/models/`                                                         |
| `ETOPO_VRT`                 | `<data>/etopo2022_15s/etopo_2022_15s_bedpref.vrt`                        |
| `--weights-dir`             | `.local/weights/` in development; bundled weights in installed inference |
| Weight-sync source argument | `data/models/` under the checkout                                        |

Datasets are under `<data>/datasets/etopo2022/15s/`, generated training maps under
`<data>/maps/`, training calibration under `<data>/stats/zN/`, and research reports under `<data>/analysis/`. Model files
use the `z0_generator/latest/` and `zn_map_upscaler/zN/latest/` layouts.
Raw data, weights, logs, generated browser assets, and local overrides are ignored
by Git. Supply the raw ETOPO VRT and its referenced rasters before preprocessing;
these large artifacts are not included in a checkout. VRT raster references must
also be valid on your machine.

Relative paths in `src/overrides.py` resolve against the project root, and `~`
expands to your home directory. Explicit CLI paths are relative to the calling
working directory.

## Personal overrides

From the project root:

```sh
cp local_config.example.py src/overrides.py
```

Training, preprocessing, analysis, and TensorBoard load `src/overrides.py`
automatically through `terrain_higan.paths`. Edit the settings you need:

```python
from pathlib import Path

DATA_DIR = Path("/path/to/datasets-and-models")
RUNS_DIR = Path("/path/to/persistent/runs")
TENSORBOARD_HOST = "127.0.0.1"
TENSORBOARD_PORT = 6006
```

`MODELS_DIR` and `ETOPO_VRT` can be overridden separately; otherwise they follow
`DATA_DIR`. Omit any setting to retain its default. Explicit function, config,
and CLI arguments take precedence over these defaults.

The file is Git-ignored and excluded from Python distributions. For remote runs,
deploy it alongside the rest of `src/`; `scripts/rsync_src_to_remote.sh` includes
it in source syncs. Restart Python processes after editing settings.

## Data and training

Offline reports and evaluation commands are listed in the [research guide](research.md).

```sh
python -m terrain_higan.etopo.process_etopo --workers 2 --prefetch-factor 2
python -m terrain_higan.etopo.generate_dataset_stats 0
python -m terrain_higan.etopo.generate_dataset_stats 1
python -m terrain_higan.projects.z0_generator.train --device cuda:0
python -m terrain_higan.projects.zn_map_upscaler.train --z-level 1 --device cuda:0
```

Preprocessing accepts `--vrt`, `--base-dir`, `--runs-dir`, `--device`, `--workers`,
`--prefetch-factor`, `--steps`, `--min-z`, and `--max-z`. The zoom range is inclusive
and defaults to z0 through z10. For z0 through z3 only, run
`python -m terrain_higan.etopo.process_etopo --min-z 0 --max-z 3`.
Zero workers runs in the main process. Defaults
are eight workers and prefetch eight, so reduce these for smaller machines.
Each worker defaults to a 64 MiB GDAL cache; exported `GDAL_CACHEMAX`,
`GDAL_BLOCK_CACHE_SIZE`, and `GDAL_DISABLE_READDIR_ON_OPEN` override the defaults.
Dataset maintenance scripts accept `--base-dir` and share the same dataset root.

### FABDEM patches

Generate measured patches for z11 through z14 together:

```sh
python -m terrain_higan.fabdem.process_fabdem --replace
```

`--source-dir` accepts a FABDEM v1.2 directory containing
`FABDEM_v1-2_tiles.geojson` and `tiles/`. It defaults to `<data>/fabdem_v12`
and can also be set with `FABDEM_SOURCE_DIR` in `src/overrides.py`.

The defaults are 250,000 shared window draws, a target of 30 million 10×10
patches per zoom, and 2,048×2,048 source maps. Adjust them with `--windows`,
`--target-patches`, `--patch-size`, and `--map-size`. The command uses a
`--memory-gb 24` working budget to estimate room for workers and prefetched
windows, then uses the fewest equal-sized chunks whose reservoirs fit. CPU
workers default to the physical core count with `--prefetch-factor 2`.
Use `--workers 0` for inline processing.

The extractor randomly rotates local equal-area maps at about 32.5 m per source
pixel, removes all-NoData outer rows and columns, and pools each window for
all four zooms. At z11–z13, a patch with partially observed cells is eligible
for the existing NoData repair only if at least one cell's observed mean
elevation is below 50 m. Each chunk balances its full sample across the
observed 100 m patch-mean elevation bands. A band with too few candidates contributes all it
has. The other bands split the remaining slots evenly, with uniform sampling
within each band. The trainer's input shards
contain raw `float32` meters in `zN/PxP/shard-*`. Patches are shuffled in
memory and written once, and the shard names interleave chunks in read order.
A full dataset is 12 GB per zoom. If a chunk yields too few candidates, the
command reports the shortfall and stores the available patches.

The default output is `<data>/datasets/fabdem/v1.2`. With `--replace`,
the processor builds all four levels in a sibling directory, then publishes
them at the original path and saves the previous dataset as a
`v1.2.previous-*` sibling. It preserves other patch sizes at the original path.
Allow 48 GB of free space for the new shards during the build, and finish any
training using this dataset before the final switch.

Rerun with the same sampling settings, destination, and `--replace` flag to
resume from the last committed chunk. The command reports an already completed
run for the same settings. Use a different seed for a new sample, or set
`--base-dir` to build a separate dataset.
Each zoom's `sampling.json` records totals, retained counts by band, and the
pre-sampling pixel extrema for each patch-mean band. Measured upscaler calibration
requires the sidecar with those extrema and the band width. Rebuild older datasets
with `--replace` and a different `--seed`, or build into a new `--base-dir`.
Calibration also scans the eligible ETOPO shards. If the configured FABDEM minimum
mean falls inside a band, calibration uses retained patches for that partial band.
`sampling-progress.json` checkpoints counts and extrema after each chunk.

TensorBoard records counts and terrain previews under
`<runs>/fabdem_patches/z11-z14_<run-id>`. Use `--runs-dir` to change the log root.

### Training

The training shard reader requires exactly one DataLoader worker and uses CUDA
prefetching.
Z0 uses capped inverse-PDF selection from ETOPO shards. It requires the
generated z0 stats and mean PDF under `<data>/stats/z0/`.
See the [z0 training README](../src/terrain_higan/projects/z0_generator/README.md)
for source-artifact overrides. Z0 exposes `--generated-size`,
`--generated-images-per-batch`, and `--patches-per-batch` to control field memory
and crop density, plus `--num-steps`. Defaults use four fields with 256 crops
each and 1,024 reference patches; each population must have at least 1,024 patches.
Upscaler training exposes `--input-maps-per-batch`, `--patches-per-batch`,
`--input-map-loading-workers`, `--input-map-generation-batch-size`, `--num-steps`,
and profiling options. Map batch counts must satisfy config
divisibility constraints. `--input-maps-per-batch` controls predecessor-map candidate counts (default 16,384). `--patches-per-batch` selects
up to 512 input maps for training by default and produces one generated patch per map.
It must fit within the candidate count. Defaults are two loading workers and separate
post-training map-generation batches of 512; smaller GPUs may require smaller values.
At z1–z10, training selects references from ETOPO shards using the matching
zN patch-mean PDF. Critic interpolation is off by default at z1–z10. If enabled
there, it uses the matching stochastic refiner checkpoint
by default. Real rotations and
reflections default to off in all model groups; use `--augment-real-patches`
to enable them.
At z11–z20, training and calibration draw up to twice the target batch size in
parent crops, match measured FABDEM first and z10 ETOPO second, then retain
equal counts from each source. FABDEM comes from the target zoom through z14,
then uses z14 shards with the same mean and range adjustment as ETOPO. Critic
interpolation defaults to weight 1.0 with measured references.
See the [upscaler README](../src/terrain_higan/projects/zn_map_upscaler/README.md)
for artifact overrides and objectives. Analysis and map generation also expose
batch-size and device options.

## Weights and standalone inference

With trained exports under the checkout's `data/models/`, refresh the local
inference/browser snapshot:

```sh
scripts/sync_latest_weights.sh
```

Weight syncing also refreshes the web demo and requires Node 22+ on `PATH`.
Check `node --version` in the shell running the script. The script checks this
before transferring weights; older Node versions lack the CLI APIs used by the demo.

The shell script accepts `TERRAIN_HIGAN_WEIGHTS_SOURCE` and
`TERRAIN_HIGAN_WEIGHTS_DIR` for the source and destination. Optional positional
arguments take precedence over environment variables, then checkout-relative
defaults apply. Relative arguments and environment paths use the calling working
directory. For example:

```sh
export TERRAIN_HIGAN_WEIGHTS_SOURCE=trainer:/path/to/project/data/models
export TERRAIN_HIGAN_WEIGHTS_DIR="$HOME/terrain-weights"
scripts/sync_latest_weights.sh
```

Personal shell exports can live in an ignored `.local/` shell file or your shell
profile. To sync source code to a remote checkout, use
`scripts/rsync_src_to_remote.sh src <remote-host> <remote-project-dir>`.
This deletes stale files under the specified remote `src/` target.

Python inference accepts an explicit `weights_dir` API argument. Image generation,
browser model syncing/serving, the web test runner, and release building accept
`--weights-dir`. For example:

```sh
python -m terrain_higan.demos.map_to_image --weights-dir ./my-weights
python scripts/build_inference_distribution.py --weights-dir ./my-weights
node src/terrain_higan/demos/web/sync-models.cjs --weights-dir ./my-weights
node src/terrain_higan/demos/web/serve.cjs --weights-dir ./my-weights
```

A standalone inference wheel uses its verified bundled weights by default.
Its default image output is `runs/map_to_image/` under the current working
directory. Development image output follows `<runs>/map_to_image/`.
See [inference releases](inference_releases.md) for building and clean-install checks.

## Services and browsers

TensorBoard uses the active Python interpreter and defaults to `127.0.0.1:6006`.
Set `TENSORBOARD_HOST` and `TENSORBOARD_PORT` in the Python override file, pass
explicit function arguments, or use the training CLI:

```sh
python -m terrain_higan.main --tensorboard-host 127.0.0.1 --tensorboard-port 6010
```

TensorBoard startup removes timestamped run directories containing event files
but missing `.tensorboard_valid`. It also prunes directories beyond the newest
50 timestamped runs when the directory and its immediate contents have not been
modified for at least seven days.

The demo defaults to `http://127.0.0.1:4173/src/terrain_higan/demos/web/`.
Pass a port argument to `serve.cjs`; set `HOST=0.0.0.0` for deliberate LAN use.
WebGPU needs localhost or HTTPS. Supply `TLS_CERT` and `TLS_KEY` paths for HTTPS,
keeping certificate keys outside the served checkout. Personal service-manager
and certificate installation details belong in local notes. Dotfiles/directories
such as `.local` and `.idea` are not served.

Browser checks and diagnostics use Playwright-managed Chromium by default:

```sh
cd src/terrain_higan/demos/web
npm ci
npx playwright install chromium
npm test
npm run test:all
```

Set `CHROME_PATH` to explicitly use an installed browser. `DEMO_URL` selects an
existing server; otherwise the browser test runner starts a loopback server on
`TEST_PORT` (default 4189). Real model/browser checks need all synchronized ONNX
exports; run `npm run sync-models` first. Diagnostics default to the local demo
URL and write screenshots under `runs/diagnostics/` beneath the checkout. Pass
`--runs-dir` to choose another diagnostics output root.

## Dataset training calibration

Build z0 and physical-level calibration for training and for analyses that use
fitted dataset statistics:

```sh
python -m terrain_higan.etopo.generate_dataset_stats 0
```

The Python entry point is
`terrain_higan.etopo.generate_dataset_stats.generate_dataset_stats(z)`.
It replaces `<data>/stats/zN/stats.json` and `patch_mean_pdf.pt` in one call.
Stats generation uses CUDA when available,
population moments and bounds, divisor fitting, and PDF construction. It uses
float64 tensors for calibration. Select a device with `--device cuda:0` or
`--device cpu`, or pass `device="cuda:0"` to the Python entry point.
Shard reads and uniform sample selection remain on the CPU. DCT transforms run
in batches; the two sampled calibration populations stay on the selected device
(about 3.2 GB total for two million 10×10 patches), with divisor temporaries
processed in chunks.
The data root follows `DATA_DIR` in the local override file. Physical levels
read their configured patch shards. To analyze z11–z20, first materialize the
predecessor maps and train the required main stochastic patch refiner. Use the
target zoom through z14 and z14 thereafter. The stats command samples 5×5
parent crops and uses the frozen refiner to generate references.
Use `--maps-dir` to select a different predecessor map pool. The refiner
checkpoint comes from the configured model root at the required zoom.

Stats format version 3 adds full-scan patch-deviation bounds for responsive
clipping. Regenerate all stats and retrain/re-export models when migrating from
learned soft clipping. Bounds are fixed during training.

Counts, pixel-weighted population mean/std, pixel bounds, patch-deviation bounds, and residual bounds
use every patch, including the final partial batch. Divisors and the smoothed
patch-mean PDF use a deterministic uniform sample of up to 2,000,000 patches.
Divisors calibrate the population standard deviation of asinh-transformed values
to one. Z0 residuals are deviations from each patch mean; other levels measure
residuals against the nearest-upsampled pooled target. For z11–z20, the selected
main stochastic patch refiner produces 10×10 targets.
Residual analysis compares each target with its nearest-upsampled 5×5 parent.

All levels use z0's elevation mean/std for normalization. Per-level files retain
their observed meter-space mean/std as dataset summaries; their bounds, divisors,
and PDFs are computed in shared z0-normalized units. Upscalers accept and emit
these same units, so predecessor maps and conditioning means pass through without
inter-level conversion. If z0 stats are missing, `generate_dataset_stats(z)` builds z0 first from its
shards. Existing stats must use the current format; regenerate them explicitly
when changing calibration or model bounds.

After changing z0 calibration, regenerate all level stats, rebuild predecessor map
pools, retrain, and re-export the chain. This rebuild is also required when moving
from per-level normalization to shared z0 normalization. Normalization APIs need only the values:
`normalize_elevation(values)` and `denormalize_elevation(values)`. Exports capture
the shared calibration for inference; weight bundles must use the same z0
normalization throughout. Static hyperplane files are no longer used: training
samples and calibrates projections from each real batch. `analyze_patches` remains
a separate research/reporting workflow.
