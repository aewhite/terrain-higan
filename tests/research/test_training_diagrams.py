import re
import shutil
from xml.etree import ElementTree

import pytest

from terrain_higan.research.training_diagrams import build_model_flow, main
from terrain_higan.research.training_workflows import build_workflow


SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"


def test_refiner_dependencies_follow_training_modes():
    workflow = build_workflow()

    def prerequisites(target):
        return {edge.source: edge for edge in workflow.dependencies if edge.target == target}

    assert prerequisites("upscaler_z3")["etopo_refiner_z3"].conditional
    assert prerequisites("upscaler_z4")["etopo_refiner_z4"].conditional
    for target in range(11, 15):
        key = f"upscaler_z{target}s"
        dependencies = prerequisites(key)
        assert not dependencies["etopo_refiner_z10"].conditional
        assert not dependencies[f"fabdem_data_z{target}"].conditional
        diagram = build_model_flow(key, workflow)
        assert any(edge.source == "etopo_refiner_z10" and edge.target == "reference" for edge in diagram.edges)
    for target, source in ((15, 14), (20, 14)):
        key = f"upscaler_z{target}s"
        refiner = f"main_refiner_z{source}"
        dependencies = prerequisites(key)
        assert not dependencies[refiner].conditional
        assert all(not source.startswith("etopo_") for source in dependencies)
        diagram = build_model_flow(key, workflow)
        assert any(edge.source == refiner and edge.target == "reference" for edge in diagram.edges)

    assert set(prerequisites("main_refiner_z11")) == {
        "normalization", "etopo_refiner_z10", "fabdem_refiner_z11", "router_z11", "maps_z10",
    }
    assert set(prerequisites("main_refiner_z12")) == {
        "normalization", "main_refiner_z11", "fabdem_refiner_z12", "router_z12", "maps_z11s",
    }
    assert set(prerequisites("router_z12")) == {
        "normalization", "fabdem_data_z12", "fabdem_calibration", "maps_z11s",
    }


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
        ("etopo_pdf_z10", "etopo_refiner_z10"),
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
    assert "main_refiners.svg" in _links(interactive / "index.svg")
    assert {"index.svg", "main_refiner_z12.svg"} <= _links(interactive / "main_refiners.svg")
    assert {"main_refiners.svg", "main_refiner_z11.svg", "fabdem_refiner_z12.svg", "router_z12.svg"} <= _links(
        interactive / "main_refiner_z12.svg"
    )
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
