"""Patch generator access to the shared learned response scalar helpers."""

from terrain_higan.training.response_scalars import (
    create_generator_optimizer,
    restore_scalar_parameters,
    save_scalar_parameters,
    scalar_parameters,
)

__all__ = ["create_generator_optimizer", "restore_scalar_parameters", "save_scalar_parameters", "scalar_parameters"]
