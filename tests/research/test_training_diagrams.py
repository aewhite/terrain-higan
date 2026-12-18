import re
import shutil
from xml.etree import ElementTree

import pytest

from terrain_higan.research.training_diagrams import build_model_flow, main
from terrain_higan.research.training_workflows import build_workflow


SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"


def test_upscaler_dependencies_follow_the_reference_sources():
    workflow = build_workflow()

    def prerequisites(target):
        return {edge.source: edge for edge in workflow.dependencies if edge.target == target}

    assert set(prerequisites("upscaler_z3")) == {
        "normalization", "maps_z2", "etopo_data_z3", "etopo_pdf_z3",
    }
    for target in range(11, 21):
        key = f"upscaler_z{target}s"
        fabdem = f"fabdem_data_z{min(target, 14)}"
        parent_maps = "maps_z10" if target == 11 else f"maps_z{target - 1}s"
        assert set(prerequisites(key)) == {"normalization", parent_maps, "etopo_data_z10", fabdem}
        diagram = build_model_flow(key, workflow)
        assert any(edge.source == "etopo_data_z10" and edge.target == "reference" for edge in diagram.edges)
        assert any(edge.source == fabdem and edge.target == "reference" for edge in diagram.edges)


def test_etopo_sampling_pdfs_are_generated_before_training():
    workflow = build_workflow()
    edges = {(edge.source, edge.target) for edge in workflow.dependencies}

    assert {
        ("etopo_data_z0", "etopo_stats_z0"),
        ("etopo_stats_z0", "normalization"),
        ("etopo_stats_z0", "etopo_pdf_z0"),
        ("etopo_pdf_z0", "generator_z0"),
        ("etopo_data_z10", "etopo_stats_z10"),
        ("normalization", "etopo_stats_z10"),
        ("etopo_stats_z10", "etopo_pdf_z10"),
        ("etopo_data_z10", "upscaler_z10"),
        ("etopo_pdf_z10", "upscaler_z10"),
    } <= edges
    assert ("etopo_pdf_z10", "upscaler_z11s") not in edges


def _links(path):
    root = ElementTree.parse(path).getroot()
    assert root.tag == f"{SVG}svg"
    return {element.get("href") or element.attrib[f"{XLINK}href"] for element in root.iter(f"{SVG}a")}


def test_d2_exports_resolvable_navigation_and_standalone_figures(tmp_path):
    if shutil.which("d2") is None:
        pytest.skip("D2 CLI is needed for rendering")
    main(["--output-dir", str(tmp_path)])

    interactive = tmp_path / "interactive"
    static = tmp_path / "static"
    assert {"generator_z0.svg", "upscalers.svg", "fabdem_upscalers.svg"} <= _links(interactive / "index.svg")
    assert {"index.svg", "upscaler_z12s.svg"} <= _links(interactive / "fabdem_upscalers.svg")
    assert "fabdem_upscalers.svg" in _links(interactive / "upscaler_z12s.svg")
    for svg in interactive.glob("*.svg"):
        for link in _links(svg):
            assert (svg.parent / link).is_file(), (svg, link)

    viewer = (tmp_path / "viewer.html").read_text(encoding="utf-8")
    assert set(re.findall(r'<template data-board="([^"]+)">', viewer)) == {
        svg.name for svg in interactive.glob("*.svg")
    }

    assert {svg.stem for svg in static.glob("*.svg")} == {"overview", *build_workflow().models}
    for svg in static.glob("*.svg"):
        assert not _links(svg)
