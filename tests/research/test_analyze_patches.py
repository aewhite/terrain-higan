import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import terrain_higan.research.analyze_patches as analysis
from terrain_higan.etopo.dataloader import iter_raw_patch_batches
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.etopo.sampling import evaluate_patch_mean_pdf
from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import analyze_input_maps
from terrain_higan.training import patch_calibration


class AnalyzePatchesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_level(self, z, size, count=5):
        raw = np.arange(count * size**2, dtype=np.float32).reshape(count, 1, size, size) * 13 - 2000
        raw[0] = -5000
        directory = self.root / "dataset" / f"z{z}" / f"{size}x{size}"
        directory.mkdir(parents=True)
        raw[:3].tofile(directory / "shard-0000")
        raw[3:].tofile(directory / "shard-0001")
        return raw

    def scan(self, **kwargs):
        with patch.object(analysis, "write_analysis_report"):
            return analysis.analyze_patches(
                base_dir=self.root / "dataset", output_dir=self.root / "output", device="cpu",
                batch_size=2, sample_size=4, **kwargs,
            )

    def test_cardinal_differences_use_only_valid_bilinear_edges(self):
        parent = torch.tensor([[[[0., 8.], [16., 32.]]]], dtype=torch.float64)
        varied = parent.repeat_interleave(2, -2).repeat_interleave(2, -1)
        patches = torch.cat((varied, torch.full_like(varied, 123.45)))
        std_m = analysis.load_elevation_normalization().std_m
        expected = torch.tensor([5., 0., 7., 0., 9., 0., 11., 0.], dtype=torch.float64).sort().values / std_m
        actual = analysis.cardinal_edge_magnitudes(patches, std_m)
        torch.testing.assert_close(actual.sort().values, expected)

        result = analysis._analyze_cardinal_differences(patches)
        self.assertEqual((result.patch_count, result.edge_count, result.zero_count), (2, 8, 4))
        self.assertEqual(result.raw_histogram.counts.sum(), 4)
        signed = torch.cat((expected, -expected))
        self.assertAlmostEqual(result.linear.divisor, signed.std(correction=0).item())
        self.assertAlmostEqual((signed / result.asinh.divisor).asinh().std(correction=0).item(), 1.0)
        for fit in (result.linear, result.asinh):
            self.assertEqual(fit.histogram.counts.sum(), 16)
            self.assertEqual(fit.histogram.counts[len(fit.histogram.counts) // 2], 8)

    def test_weighted_totals_include_final_batches_and_z11(self):
        raw0 = self.write_level(0, 3, 4)
        raw1 = self.write_level(1, 4)
        raw10 = self.write_level(10, 10)
        raw11 = self.write_level(11, 10)
        result = self.scan()
        raw = torch.from_numpy(np.concatenate([part.ravel() for part in (raw0, raw1, raw10, raw11)]))
        stats = result.physical_total
        self.assertEqual(stats.patch_count, 19)
        self.assertEqual(stats.flat_patch_count, 4)
        self.assertEqual(stats.elevation_m.count, len(raw))
        self.assertAlmostEqual(stats.elevation_m.mean, raw.double().mean().item(), delta=0.0002)
        self.assertEqual(int(stats.elevation.histogram.counts.sum()), len(raw))
        self.assertEqual(int(stats.patch_means.histogram.counts.sum()), 19)
        self.assertEqual(result.z10_source.patch_count, 5)
        self.assertEqual([level.z_level for level in result.levels], [0, 1, 10, 11])
        self.assertTrue((self.root / "output/z11_patch_mean_pdf.pt").exists())
        self.assertIsNotNone(result.levels[-1].sample.components)
        for level in result.levels:
            self.assertEqual(level.sample.sample_count, 4)
        self.assertFalse((self.root / "output/patch_analysis.json").exists())

    def test_flat_shard_gets_meter_scale_noise_and_all_pixels_enter_each_fit(self):
        directory = self.root / "dataset/z1/4x4"
        directory.mkdir(parents=True)
        raw = torch.full((4, 1, 4, 4), 1500, dtype=torch.float32)
        raw.numpy().tofile(directory / "shard-0000")

        result = self.scan(z_levels=[1]).levels[0]
        generator = torch.Generator().manual_seed(patch_calibration.NOISE_SEED + 1)
        noise = torch.cat([
            torch.randn(batch.shape, dtype=torch.float64, generator=generator)
            for batch in raw.split(2)
        ])
        noisy = raw.double() + 0.001 * noise
        self.assertEqual(result.dataset.flat_patch_count, 4)
        cardinal = result.cardinal_differences
        self.assertEqual(cardinal.zero_count, cardinal.edge_count)
        self.assertIsNone(cardinal.raw_histogram)
        self.assertIsNone(cardinal.linear)
        self.assertIsNone(cardinal.asinh)
        self.assertAlmostEqual(result.dataset.elevation_m.minimum, noisy.min().item(), places=12)
        self.assertAlmostEqual(result.dataset.elevation_m.maximum, noisy.max().item(), places=12)
        self.assertAlmostEqual(
            result.sample.patch_means.distribution.moments.mean, normalize_elevation(noisy).mean().item(), places=12,
        )
        pdf = analysis.load_patch_mean_pdf(self.root / "output/z1_patch_mean_pdf.pt")
        torch.testing.assert_close(pdf, result.sample.patch_means.pdf.cpu())
        components = result.sample.components
        self.assertEqual(components.si_structure.histogram.counts.sum(), 16)
        for name, fit in components.named_asinh_analyses():
            self.assertEqual(fit.histogram.counts.sum(), 16 if name.endswith("Structure") else 64)

    def test_partial_shard_is_rejected(self):
        path = self.root / "shard-0000"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "partial patch"):
            list(iter_raw_patch_batches([path], 4, 2))

    def test_patch_components_reconstruct_targets_and_fit_asinh(self):
        coarse = torch.tensor([[-3., -1.], [1., 3.]], dtype=torch.float64).reshape(1, 1, 2, 2)
        detail = torch.tensor([[3., -3.], [-3., 3.]], dtype=torch.float64).repeat(2, 2)
        varied = 20 + F.interpolate(coarse, scale_factor=2, mode="nearest") + detail
        patches = torch.cat((varied, (20 + (varied - 20) / 1000).expand(255, -1, -1, -1)))
        structure, residual = patch_calibration.patch_components(patches)
        torch.testing.assert_close(structure[:1], coarse)
        torch.testing.assert_close(residual[:1], detail.reshape(1, 1, 4, 4))
        torch.testing.assert_close(
            patches.mean(dim=(-2, -1), keepdim=True)
            + F.interpolate(structure, scale_factor=2, mode="nearest") + residual,
            patches,
        )
        with patch.object(patch_calibration, "COMPONENT_CHUNK_VALUES", 1024):
            components = analysis._analyze_patch_components(patches)
        for component, values in ((components.structure, structure), (components.residual, residual)):
            self.assertIsNotNone(component)
            fit = component.fit
            self.assertGreater(fit.vs, 0)
            self.assertGreater(fit.vh, 0)
            transformed = fit.vs * torch.asinh(fit.vh * values)
            self.assertAlmostEqual(transformed.std(correction=0).item(), 1, places=12)
            self.assertAlmostEqual(fit.peak, 5, delta=1e-6)
            self.assertAlmostEqual(transformed.abs().max().item(), fit.peak, places=12)
            expected, _ = np.histogram(transformed.clamp(-fit.peak, fit.peak).numpy().ravel(), bins=component.histogram.edges)
            np.testing.assert_array_equal(component.histogram.counts, expected)

        pooled_std = F.avg_pool2d(patches, 2).std(dim=(-2, -1), correction=0, keepdim=True)
        standardized = structure / pooled_std
        si_structure = components.si_structure
        expected, _ = np.histogram(standardized.numpy().ravel(), bins=si_structure.histogram.edges)
        np.testing.assert_array_equal(si_structure.histogram.counts, expected)
        self.assertAlmostEqual(si_structure.moments.minimum, standardized.min().item())
        self.assertAlmostEqual(si_structure.moments.maximum, standardized.max().item())
        fit = components.si_residual.fit
        transformed = fit.vs * torch.asinh(fit.vh * (residual / pooled_std))
        self.assertAlmostEqual(transformed.std(correction=0).item(), 1, places=9)
        self.assertEqual(components.si_residual.histogram.counts.sum(), residual.numel())

    def test_z0_pools_all_nine_pixels_and_preserves_residual_signs(self):
        raw = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
        shard_dir = self.root / "dataset/z0/3x3"
        shard_dir.mkdir(parents=True)
        raw.numpy().tofile(shard_dir / "shard-0000")
        level = self.scan(z_levels=[0]).levels[0]
        stats = level.dataset
        noise = torch.randn(raw.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(patch_calibration.NOISE_SEED))
        noisy_patches = normalize_elevation(raw.double() + 0.001 * noise)
        residual = noisy_patches - noisy_patches.mean()
        self.assertAlmostEqual(stats.training_residuals.moments.minimum, residual.min().item(), places=12)
        self.assertAlmostEqual(stats.source_deviations.moments.maximum, residual.max().item(), places=12)
        self.assertEqual(stats.source_deviations.moments.count, 9)
        self.assertIsNone(level.sample.components)


    def test_histogram_edge_counts_include_out_of_range_observations(self):
        histogram = analysis.Histogram.empty(np.array([-1., 0., 1.]))
        with patch("terrain_higan.etopo.distributions.HISTOGRAM_CHUNK_VALUES", 2):
            histogram.update(torch.tensor([-2., -1., 0., 1., 2.]))
        np.testing.assert_array_equal(histogram.counts, [2, 3])
        self.assertEqual(histogram.below_range, 1)
        self.assertEqual(histogram.above_range, 1)

    def test_residual_chart_uses_bin_percentages_and_trims_empty_tails(self):
        distribution = analysis.Distribution.empty(np.array([-100., -1., -1e-8, 0., 1e-8, 1., 100.]))
        distribution.update(torch.tensor([-0.5, 0., 0., 0.5]))
        plt = analysis._pyplot()
        figure, axis = plt.subplots()
        try:
            analysis._draw_distribution(axis, distribution, label="Residuals", percent=True)
            values, edges, _ = axis.patches[0].get_data()
            np.testing.assert_allclose(values, [25., 0., 50., 25.])
            np.testing.assert_allclose(edges, [-1., -1e-8, 0., 1e-8, 1.])
            self.assertEqual(axis.get_ylabel(), "Observations per bin (%)")
            self.assertEqual(axis.get_legend_handles_labels()[1], ["Residuals (min=-0.5, max=0.5)"])
            analysis._set_distribution_scale(axis, distribution, "symlog")
            self.assertEqual(axis.get_xlim(), (-1., 1.))
            self.assertEqual(axis.get_yscale(), "log")
        finally:
            plt.close(figure)

    def test_chart_limits_follow_each_levels_observed_bins(self):
        plt = analysis._pyplot()
        for edges, scale, values in (
            (analysis.RESIDUAL_BINS, "symlog", [-0.001, 0., 0.001]),
            (analysis.RESIDUAL_BINS, "symlog", [-0.000001, 0., 0.000001]),
        ):
            with self.subTest(scale=scale, values=values):
                distribution = analysis.Distribution.empty(edges)
                distribution.update(torch.tensor(values))
                figure, axis = plt.subplots()
                try:
                    analysis._draw_distribution(axis, distribution, label="Full scan", percent=True)
                    analysis._set_distribution_scale(axis, distribution, scale)
                    low, high = axis.get_xlim()
                    self.assertLessEqual(low, min(values))
                    self.assertGreaterEqual(high, max(values))
                    self.assertLessEqual(max(abs(low), abs(high)), max(map(abs, values)) * 1.3)
                    if scale == "log":
                        self.assertGreater(low, min(values) / 1.3)
                    else:
                        linthresh = axis.xaxis.get_transform().linthresh
                        self.assertLess(linthresh, max(map(abs, values)))
                        self.assertTrue(all(value == 0 or abs(value) >= linthresh for value in axis.get_xticks()))
                finally:
                    plt.close(figure)

    def test_level_charts_pair_scales_and_omit_inapplicable_z0_charts(self):
        self.write_level(0, 3)
        self.write_level(1, 4)
        results = self.scan(z_levels=[0, 1])
        plt = analysis._pyplot()
        for level in results.levels:
            figure = analysis.write_level_charts(level)
            try:
                # The first row shows the same elevation distribution in both units.
                for normalized, meters in zip(figure.axes[:2], figure.axes[2:4]):
                    assert normalized.get_xlabel() == "Normalized elevation"
                    assert meters.get_xlabel() == "Elevation (m)"
                    assert normalized.get_yscale() == meters.get_yscale()
                    values, edges, _ = normalized.patches[0].get_data()
                    meter_values, meter_edges, _ = meters.patches[0].get_data()
                    np.testing.assert_array_equal(values, meter_values)
                    np.testing.assert_allclose(meter_edges, analysis.denormalize_elevation(edges))

                asinh = [axis for axis in figure.axes if "asinh fit" in axis.get_title()]
                self.assertEqual(len(asinh), 3 if level.z_level else 0)
                components = level.sample.components
                fits = components.named_asinh_analyses() if components else ()
                for axis, (component, component_analysis) in zip(asinh, fits):
                    fit = component_analysis.fit
                    self.assertTrue(axis.get_title().startswith(f"{component} asinh fit"))
                    self.assertEqual(axis.get_xlim(), (-fit.peak, fit.peak))
                    self.assertEqual(axis.get_xscale(), "linear")
                    self.assertEqual(axis.get_yscale(), "linear")
                    self.assertIn("peak = ", axis.get_title())

                si_structure = [axis for axis in figure.axes if axis.get_title().startswith("SI Structure\n")]
                self.assertEqual(len(si_structure), 1 if level.z_level else 0)
                if components:
                    si_axis, = si_structure
                    self.assertEqual(si_axis.get_xscale(), "linear")
                    self.assertEqual(si_axis.get_yscale(), "linear")
                    values, edges, _ = si_axis.patches[0].get_data()
                    histogram = components.si_structure.histogram
                    bounds = components.si_structure.moments
                    self.assertIn(f"min = {bounds.minimum:.6g}, max = {bounds.maximum:.6g}", si_axis.get_title())
                    np.testing.assert_array_equal(edges, histogram.edges)
                    np.testing.assert_allclose(values, 100 * histogram.counts / histogram.counts.sum())

                curves = [axis for axis in figure.axes if axis.get_title().startswith("High-frequency sin/cos")]
                self.assertEqual(len(curves), 1 if level.z_level else 0)
                cardinal_axes = [axis for axis in figure.axes if axis.get_title().startswith("Cardinal differences")]
                self.assertEqual(len(cardinal_axes), 2 if level.z_level else 0)
                if cardinal_axes:
                    linear, asinh = cardinal_axes
                    self.assertEqual(linear.get_xlim(), asinh.get_xlim())
                    self.assertEqual(linear.get_ylim(), asinh.get_ylim())
                    for axis, fit in zip(cardinal_axes, (level.cardinal_differences.linear, level.cardinal_differences.asinh)):
                        values, edges, _ = axis.patches[0].get_data()
                        histogram = fit.histogram
                        np.testing.assert_array_equal(edges, histogram.edges)
                        expected = np.where(histogram.counts > 0, 100 * histogram.counts / histogram.counts.sum(), np.nan)
                        np.testing.assert_allclose(values, expected)
                image_axes = [axis for axis in figure.axes if axis.images]
                self.assertEqual(len(image_axes), 4 * len(level.sample.example_patches))
                if level.z_level:
                    self.assertGreater(len(level.sample.example_patches), 0)
                    frequency = level.sin_cos.high_frequency
                    self.assertIsNotNone(frequency)
                    curve, = curves
                    self.assertIn(f"{frequency:.6g}", curve.get_title())
                    sine_line, cosine_line = curve.lines
                    phase = 2 * np.pi * frequency * sine_line.get_xdata()
                    np.testing.assert_allclose(sine_line.get_ydata(), np.sin(phase), atol=1e-14)
                    np.testing.assert_allclose(cosine_line.get_ydata(), np.cos(phase), atol=1e-14)
                    for index, (label, patch) in enumerate(level.sample.example_patches):
                        patch_axis, pooled_axis, sine_axis, cosine_axis = image_axes[index * 4:index * 4 + 4]
                        pooled = F.avg_pool2d(patch, 2)[0, 0].numpy()
                        phase = 2 * np.pi * frequency * pooled
                        self.assertEqual(patch_axis.get_title(), label)
                        np.testing.assert_array_equal(patch_axis.images[0].get_array(), patch[0, 0].numpy())
                        np.testing.assert_array_equal(pooled_axis.images[0].get_array(), pooled)
                        np.testing.assert_allclose(sine_axis.images[0].get_array(), np.sin(phase), atol=1e-14)
                        np.testing.assert_allclose(cosine_axis.images[0].get_array(), np.cos(phase), atol=1e-14)

                axes = [axis for axis in figure.axes if axis.get_title().endswith((" — linear", " — log"))]
                for linear, log in zip(axes[::2], axes[1::2]):
                    self.assertEqual(linear.get_yscale(), "linear")
                    self.assertEqual(log.get_yscale(), "log")
                    self.assertEqual(linear.get_title().removesuffix(" — linear"), log.get_title().removesuffix(" — log"))
                titles = " ".join(axis.get_title() for axis in axes)
                self.assertIn("Source minus source patch mean", titles)
                self.assertEqual("Training residuals" in titles, bool(level.z_level))
                self.assertNotIn("std", titles.lower())
            finally:
                plt.close(figure)

    def test_log_histograms_mask_empty_frequencies_and_bins_touching_zero(self):
        distribution = analysis.Distribution.empty(np.array([0., 1., 2., 3., 4.]))
        distribution.update(torch.tensor([0., 0., 1.5, 3.5]))
        plt = analysis._pyplot()
        figure, axes = plt.subplots(1, 2)
        try:
            for axis, log_scale in zip(axes, (False, True)):
                analysis._draw_distribution(axis, distribution, label="Values", percent=True,
                                            log_scale=log_scale, positive=True)
            np.testing.assert_allclose(axes[0].patches[0].get_data()[0], [50., 25., 0., 25.])
            np.testing.assert_allclose(axes[1].patches[0].get_data()[0], [np.nan, 25., np.nan, 25.])
            self.assertIn("2 observations", axes[1].texts[0].get_text())
            for axis in axes:
                self.assertEqual(axis.get_legend_handles_labels()[1], ["Values (min=0, max=3.5)"])
            analysis._set_distribution_scale(axes[1], distribution, "log")
            self.assertGreater(axes[1].get_xlim()[0], 0)
        finally:
            plt.close(figure)

    def test_pdf_artifacts_interpolation_tails_and_constant_samples(self):
        means = torch.tensor([-2., -1., 0., 2., 3.])
        result = analysis.analyze_patch_means(means, grid_size=128)
        pdf = result.pdf
        self.assertEqual(tuple(pdf.shape), (2, 128))
        self.assertAlmostEqual((pdf[1].sum() * (pdf[0, 1] - pdf[0, 0])).item(), 1, places=5)
        path = self.root / "pdf.pt"
        analysis.save_patch_mean_pdf(pdf, path)
        torch.testing.assert_close(analysis.load_patch_mean_pdf(path), pdf)
        evaluated = evaluate_patch_mean_pdf(pdf, torch.tensor([-100., 100.]))
        torch.testing.assert_close(evaluated, pdf[1, [0, -1]])
        midpoint = (pdf[0, 20] + pdf[0, 21]) / 2
        torch.testing.assert_close(evaluate_patch_mean_pdf(pdf, midpoint), pdf[1, 20:22].mean())
        constant = analysis.analyze_patch_means(torch.ones(3), grid_size=128)
        self.assertTrue(torch.isfinite(constant.pdf).all().item())
        with self.assertRaises(ValueError):
            analysis.analyze_patch_means(torch.empty(0))

    def test_map_analysis_reuses_normalized_means_and_combines_charts(self):
        directory = self.root / "maps/z11s"
        directory.mkdir(parents=True)
        np.save(directory / "maps_0000.npy", np.full((2, 1, 16, 16), 1.25, dtype=np.float32))
        with patch("terrain_higan.projects.zn_map_upscaler.analyze_input_maps.save_patch_mean_chart") as render:
            result = analyze_input_maps(
                z_level=12, maps_dir=self.root / "maps", output_dir=self.root / "output",
                source_level_name="z11s", output_level_name="z12s", patch_size=6,
                patches_per_map=4, seed=9, device="cpu",
            )
        self.assertEqual(result.sample_count, 8)
        self.assertEqual(result.pdf_path.name, "z12s_input_map_patch_mean_pdf.pt")
        self.assertEqual(result.histogram_path.name, "z12s_input_map_patch_mean_histogram.png")
        self.assertEqual(render.call_count, 1)
        self.assertEqual(render.call_args.args[0].distribution.moments.mean, 1.25)
        self.assertFalse((self.root / "output/z12s_input_map_patch_mean_pdf.png").exists())

    def test_training_import_does_not_load_matplotlib(self):
        probe = subprocess.run([
            sys.executable, "-c", "import sys; from terrain_higan.etopo.patch_mean_pdf import load_patch_mean_pdf; "
            "assert 'matplotlib' not in sys.modules",
        ], capture_output=True, text=True, env={
            **os.environ, "PYTHONPATH": str(Path(analysis.__file__).parents[2]),
        })
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_selected_levels_and_missing_inputs(self):
        self.write_level(1, 4)
        result = self.scan(z_levels=[1])
        self.assertIsNone(result.z10_source)
        with self.assertRaises(FileNotFoundError):
            self.scan(z_levels=[10])
        for invalid_level in (-1, 15):
            with self.assertRaisesRegex(ValueError, "between 0 and 14"):
                self.scan(z_levels=[invalid_level])

    def test_default_roots_discover_etopo_and_fabdem(self):
        self.write_level(1, 4)
        self.write_level(11, 8)
        etopo = self.root / "dataset"
        fabdem = self.root / "fabdem"
        fabdem.mkdir()
        (etopo / "z11").rename(fabdem / "z11")
        with (patch.object(analysis, "DEFAULT_ETOPO_BASE_DIR", etopo),
              patch.object(analysis, "DEFAULT_FABDEM_BASE_DIR", fabdem),
              patch.object(analysis, "write_analysis_report")):
            result = analysis.analyze_patches(output_dir=self.root / "output", device="cpu",
                                              batch_size=2, sample_size=4, fabdem_patch_size=8)
        self.assertEqual([(level.z_level, level.patch_size) for level in result.levels], [(1, 4), (11, 8)])
        self.assertEqual(result.metadata["source_dirs"], [str(etopo), str(fabdem)])


def test_report_includes_flat_patches_and_replaces_obsolete_artifacts(tmp_path) -> None:
    base_dir = tmp_path / "dataset"
    for z_level, patch_size in ((0, 3), (1, 4), (11, 10)):
        shard_dir = base_dir / f"z{z_level}" / f"{patch_size}x{patch_size}"
        shard_dir.mkdir(parents=True)
        flat = np.full((patch_size, patch_size), 100.0, dtype=np.float32)
        varied = np.arange(patch_size**2, dtype=np.float32).reshape(patch_size, patch_size)
        np.stack((flat, flat, varied)).tofile(shard_dir / "shard-0000")

    output = tmp_path / "patch_analysis.pdf"
    output.write_bytes(b"old report")
    for name in ("dataset_histograms_0.png", "physical_dataset_histograms.png", "z0_downsampling.png",
                 "z1_training_residuals_histogram.png", "level_downsampling_0.png", "trends_log.png"):
        (tmp_path / name).write_bytes(b"old chart")
    stats = analysis.analyze_patches(base_dir=base_dir, output_dir=tmp_path, batch_size=2, device="cpu").levels

    assert len(stats) == 3
    for level in stats:
        assert level.dataset.patch_count == 3
        assert level.dataset.flat_patch_count == 2
        assert level.dataset.source_deviations.histogram.counts.sum() == 3 * level.patch_size**2
    assert output.read_bytes().startswith(b"%PDF-")
    assert stats[0].sample.components is None
    assert stats[1].sample.components is not None

    pngs = list(tmp_path.glob("*.png"))
    assert {path.name for path in pngs} == {"z0_analysis.png", "z1_analysis.png", "z11_analysis.png"}
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in pngs)
