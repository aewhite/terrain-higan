import argparse

import torch

from terrain_higan.etopo.generate_dataset_stats import generate_dataset_stats
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.train import train_patch_generator
from terrain_higan.projects.z0_generator.train import train_z0_generator
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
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
    parser = argparse.ArgumentParser(description="Train terrain generators with frozen or real patch references")
    parser.add_argument("--reference-source", choices=("frozen", "real"), default="real")
    parser.add_argument("--tensorboard-host")
    parser.add_argument("--tensorboard-port", type=int)
    args = parser.parse_args(argv)
    setup_pytorch()
    tensorboard_helpers.start_tensorboard_detached(host=args.tensorboard_host, port=args.tensorboard_port)

    # generate_dataset_stats(0)
    # if args.reference_source == "frozen":
    #     train_patch_generator(PatchGeneratorConfig(z_level=0))
    # train_z0_generator(config=Z0GeneratorConfig(reference_source=args.reference_source))

    for z in range(11, 21):
        generate_dataset_stats(z)
        if args.reference_source == "frozen" and z <= 10:
            train_patch_generator(PatchGeneratorConfig(z_level=z))
        train_zn_map_upscaler(ZnUpscalerConfig(z_level=z, reference_source=args.reference_source))

if __name__ == "__main__":
    main()
