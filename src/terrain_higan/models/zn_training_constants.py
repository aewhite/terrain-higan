"""
Shared constants for Zn upscaler and patch generator training.
Used by train_zn_generator and train_zn_patch_generator.
"""
from typing import List

PATCH_SIZES: List[int] = [
    3, 4, 4, 6, 6, 8, 8, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
]
