"""Compatibility entry point for residual DCT diagnostics.

The common raw/residual implementation lives in plot_dct_histograms.
"""
from terrain_higan.etopo.plot_dct_histograms import main


if __name__ == "__main__":
    main(default_source="residual")
