# Patch refiner router

The router estimates how FABDEM-like a 5×5 parent patch is. Train one model per
target zoom from z11 through z14. The trainer draws balanced batches from two
populations:

- FABDEM 10×10 patches at the target zoom, average-pooled by 2×2 and converted
  from meters to shared z0 elevation units.
- One random 5×5 crop per sampled generated map from the predecessor zoom. The
  z11 router uses `maps/z10/` and the z12 router uses `maps/z11s/`.

Both populations use the fixed z11 FABDEM `asinh.structure` fit. The model takes
the patch mean in z0 units and 25 mean-centered pixel values transformed by
`vs * asinh(vh * value)`. The MLP has 26 inputs, hidden layers of 12 and 4
units with LeakyReLU, and one output logit. Training uses binary cross-entropy.
Evaluation returns a sigmoid score per patch, with FABDEM as label `1`.

## Train

Use a configured CUDA interpreter and an explicitly selected device. If the
FABDEM z11 refiner has already generated calibration, start training directly:

```sh
python -m terrain_higan.projects.patch_refiner_router.train --z-level 11 --device cuda:0
```

To generate the shared router calibration if needed:

```sh
python -m terrain_higan.training.patch_calibration 11 --device cuda:0
```

The data paths default to `<data>/datasets/fabdem/v1.2`, `<data>/maps`, and
`<data>/stats/fabdem`. Override them with `--base-dir`, `--maps-dir`, and
`--calibration-dir`. Validation holds out entire shard and map files where
possible. For a single file, it holds out separate records within that file.
Each validation pass uses the same held-out examples and crop locations.

Training batches load in background workers and use pinned memory for
asynchronous CUDA transfers. Defaults are `--loading-workers 2` and
`--prefetch-factor 2` batches per worker. Use `--loading-workers 0` for inline
loading. The same seed produces the same sequence of batches across worker counts.

TensorBoard logs training and validation loss, per-source validation accuracy,
FABDEM score histograms, and the most uncertain examples under
`<runs>/patch_refiner_router/zN/<run>/`. In the Images tab,
`fabdem_weight/by_elevation` shows how validation weights distribute across
mean parent elevations in meters. Each elevation bin is scaled to percentages,
with its sample count shown below. The completed run publishes
`<models>/patch_refiner_router/zN/latest/router.pt` with the fixed structure fit
and input elevation normalization. Retrain format 1 checkpoints for this
architecture.

## Load a router

```python
import torch
from terrain_higan.projects.patch_refiner_router.export import load_router

router = load_router("data/models/patch_refiner_router/z11/latest/router.pt", expected_z_level=11)
# parents is a [B, 1, 5, 5] tensor in shared z0 elevation units.
with torch.inference_mode():
    fabdem_weight = router(parents)
    superscaler_weight = 1 - fabdem_weight
```
