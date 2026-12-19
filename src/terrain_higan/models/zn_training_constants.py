"""Training patch sizes by zoom.

Upscaler target sizes from z1 onward are even so every 2×2 child block
corresponds to one parent cell.
"""
from typing import List

PATCH_SIZES: List[int] = [
    3, 4, 4, 6, 6, 8, 8, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
]
