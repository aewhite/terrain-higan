import argparse

import torch

from terrain_higan.projects.patch_refiner_router.config import PatchRefinerRouterConfig
from terrain_higan.projects.patch_refiner_router.train import train_router
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.train import train_patch_refiner
from terrain_higan.projects.z0_generator.train import train_z0_generator
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.train import train_zn_map_upscaler
from terrain_higan.tensorboard_utils import tensorboard_helpers


def setup_pytorch():
    torch.autograd.set_detect_anomaly(False)

    torch.set_printoptions(
        linewidth=120,    # characters per line before wrapping
        edgeitems=5,      # number of array elements to show at beginning/end of array
        threshold=1000,   # how many elements before summarizing with "..."
        sci_mode=False
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train the terrain generation chain through z12")
    parser.add_argument("--tensorboard-host")
    parser.add_argument("--tensorboard-port", type=int)
    args = parser.parse_args(argv)
    setup_pytorch()
    tensorboard_helpers.start_tensorboard_detached(host=args.tensorboard_host, port=args.tensorboard_port)

    # train_z0_generator()
    for z in range(1, 11):
        train_zn_map_upscaler(ZnUpscalerConfig(z_level=z))

    train_patch_refiner(PatchRefinerConfig(z_level=10, source="etopo"))
    for z in (11, 12):
        train_router(PatchRefinerRouterConfig(z_level=z))
        train_patch_refiner(PatchRefinerConfig(z_level=z, source="main"))
        train_zn_map_upscaler(ZnUpscalerConfig(z_level=z))


if __name__ == "__main__":
    main()
