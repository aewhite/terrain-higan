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
use the `z0_generator/latest/` and `zn_map_upscaler/<level>/latest/` layouts.
Upscaler level names are `z1`–`z10` and `z11s`–`z20s`.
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

### ETOPO patches

```sh
python -m terrain_higan.etopo.process_etopo --workers 2 --prefetch-factor 2
```

Preprocessing accepts `--vrt`, `--base-dir`, `--runs-dir`, `--device`, `--workers`,
`--prefetch-factor`, `--steps`, `--min-z`, and `--max-z`. The zoom range is inclusive
and defaults to z0 through z10. For z0 through z3 only, run
`python -m terrain_higan.etopo.process_etopo --min-z 0 --max-z 3`.
Zero workers runs in the main process. Defaults
are eight workers and prefetch eight, so reduce these for smaller machines.
Each worker defaults to a 64 MiB GDAL cache; exported `GDAL_CACHEMAX`,
`GDAL_BLOCK_CACHE_SIZE`, and `GDAL_DISABLE_READDIR_ON_OPEN` override the defaults.
This writes shards under `<data>/datasets/etopo2022/15s/` and previews under
`<runs>/etopo_patches/`. Dataset maintenance scripts share the shard root. The
following dry run previews a reshuffle of z0 through z4.

```sh
python -m terrain_higan.etopo.shuffle_shards --z-levels 0 1 2 3 4 --dry-run
```

Omit `--dry-run` to rewrite the selected levels. Without `--z-levels`, the
script shuffles all discovered levels. Each zoom and patch-size directory is
shuffled independently. Use `--base-dir` and `--seed` to override the root and
random seed.

### FABDEM patches

Generate measured patches for z11 through z14 together.

```sh
python -m terrain_higan.fabdem.process_fabdem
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

### Training guides

Use the [z0 generator](../src/terrain_higan/projects/z0_generator/README.md) and
[map upscaler](../src/terrain_higan/projects/zn_map_upscaler/README.md) guides for
model prerequisites, training commands, and artifacts. The
[stochastic patch refiner](../src/terrain_higan/projects/stochastic_patch_refiner/README.md)
and [router](../src/terrain_higan/projects/patch_refiner_router/README.md) have
their own guides. For offline reports, see the [research guide](research.md).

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
The script excludes Python cache files and deletes stale files under the
specified remote `src/` target.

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

### TensorBoard

Training entry points write event files under `RUNS_DIR`. For a foreground
session, use the project interpreter and set `--logdir` to that directory.

```sh
python -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
```

The [chain script](../src/terrain_higan/projects/zn_map_upscaler/README.md#train-the-upscaler-chain)
uses the project's detached launcher. You can also run the launcher on its own.

```sh
python -c 'from terrain_higan.tensorboard_utils.tensorboard_helpers import start_tensorboard_detached; start_tensorboard_detached()'
```

The launcher uses the active interpreter, reads `RUNS_DIR`,
`TENSORBOARD_HOST`, and `TENSORBOARD_PORT` from project settings, and defaults
to `runs/` at `127.0.0.1:6006`. The chain script accepts `--tensorboard-host`
and `--tensorboard-port` to override the bind address. When launching a new
process, the helper appends startup output to `<runs>/tensorboard.log`.

On each invocation, the launcher first removes immediate child run directories
whose names match `<name>_YYYYMMDD_HHMMSS[_microseconds]` and contain event files
but lack `.tensorboard_valid`. It then scans the log root recursively and keeps
the newest **25 timestamped runs with event files** across projects. It orders
runs by the timestamp in their directory names and deletes older matching
directories regardless of modification age. Both cleanup steps run even if
TensorBoard is already running.

### Web demo and browser checks

See the [web demo guide](../src/terrain_higan/demos/web/README.md) for local
serving and runtime setup and the [testing guide](../tests/README.md#web) for
model and browser validation. Keep TLS certificates, keys, and local
service-manager settings outside the served checkout.

## Dataset training calibration

### Dataset statistics and patch-mean PDFs

```sh
python -m terrain_higan.etopo.generate_dataset_stats 0
python -m terrain_higan.etopo.generate_dataset_stats 1
```

Run the command once per target zoom. It replaces `<data>/stats/zN/stats.json`
and `patch_mean_pdf.pt` together. At z0–z10 it reads the configured ETOPO shards.
For a nonzero zoom, it builds missing z0 stats from z0 shards first. To select
a device, pass `--device cuda:0` or `--device cpu`. The default is CUDA when
available and CPU otherwise.

Counts, population elevation moments, and bounds use every patch, including
the final partial batch. Asinh divisors and the sampling PDF use a fixed-seed
uniform sample of up to two million ETOPO patches. Each level records its own
meter-space elevation mean and standard deviation. Bounds, divisors, and PDFs
use shared z0-normalized units. Z0 residuals are deviations from the patch
mean. At z1–z10 they are measured against a nearest-upsampled pooled target.

At z11–z20 this command requires the generated predecessor map pool and a
[trained main stochastic refiner](../src/terrain_higan/projects/stochastic_patch_refiner/README.md#main-refiners-at-z11z14).
It uses the target zoom's refiner through z14 and the z14 refiner at higher
zooms. It generates two million 10×10 reference patches from mean-balanced 5×5
predecessor crops and measures residuals against the nearest-upsampled parents.
Use `--maps-dir` to select another pool. The stats record the refiner checkpoint
and map source. This workflow produces dataset statistics and a PDF.
[Default measured upscaler training](../src/terrain_higan/projects/zn_map_upscaler/README.md#calibration-and-sampling)
fits `calibration.json` from its matched references during startup.

After changing the shared z0 normalization, regenerate the dataset statistics
and affected patch calibration, rebuild predecessor maps, and retrain and
re-export the chain. Weight bundles use the same z0 normalization at every level.

### Patch calibration from measured shards

```sh
python -m terrain_higan.training.patch_calibration 1 --device cuda:0
```

Generate the shared z0 statistics before running this command. It reads ETOPO
shards at z1–z10 and FABDEM shards at z11–z14. It writes `calibration.json`
below `<data>/stats/zN/` for ETOPO and
`<data>/stats/fabdem/zN/` for FABDEM. Use `--base-dir` and `--stats-dir` for
custom roots, and `--save-mean-pdf` to write a PDF from the fit sample as well.

The file contains structure, residual, and scale-invariant residual asinh fits,
pre-transform bounds, the geometric mean of nonzero residual magnitudes, and
separate cardinal difference divisors for the parent and critic grids.
`--sample-size` limits the fit sample. Bounds and the residual geometric mean
use the full scan. Regenerate older calibration files that lack required fields
with the current command.
