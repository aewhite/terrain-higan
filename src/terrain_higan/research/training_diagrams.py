"""Render local, linked D2 training diagrams and standalone SVG figures."""

import argparse
from dataclasses import dataclass, field
from html import escape
from importlib.resources import files
import json
from pathlib import Path
import shutil
import subprocess
import textwrap

from terrain_higan.paths import PROJECT_ROOT
from terrain_higan.projects.patch_refiner_router.config import PARENT_SIZE, PatchRefinerRouterConfig
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.main_data import HIGH_ELEVATION_M, LOW_ELEVATION_M
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig

from .training_workflows import Dependency, build_workflow


D2_CLASSES = """classes: {
  heading: {shape: text; style.font-size: 26; style.bold: true}
  note: {shape: text; style.font-size: 16}
  model: {style.fill: "#e7efff"; style.stroke: "#40649e"; style.bold: true}
  artifact: {shape: cylinder; style.fill: "#e5f5ef"; style.stroke: "#347864"}
  stage: {style.fill: "#f7f8fa"; style.stroke: "#687686"}
  loss: {style.fill: "#fff0dc"; style.stroke: "#9d642e"}
}
"""

GROUP_LABELS = {
    "generator_z0": "z0 generator",
    "upscalers": "Map upscalers",
    "upscalers_interpolation": "Map upscalers",
    "fabdem_upscalers": "Map upscalers with FABDEM and ETOPO references",
    "main_refiner_upscalers": "Map upscalers with main refiner references",
    "etopo_refiners": "ETOPO patch refiners",
    "fabdem_refiners": "FABDEM patch refiners",
    "routers": "Patch refiner routers",
    "main_refiners": "Main patch refiners",
    "etopo_data": "ETOPO elevation shards",
    "etopo_stats": "Generate dataset stats\nz0 first, then z1–z10",
    "etopo_pdf": "ETOPO patch-mean PDFs\nOne per zoom",
    "fabdem_data": "FABDEM shards",
}


@dataclass
class Diagram:
    nodes: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    edges: list[Dependency] = field(default_factory=list)
    columns: int | None = None
    back_link: str = ""

    def box(self, key, label, kind="stage", *, link=""):
        self.nodes[key] = (label, kind, link)

    def connect(self, source, target, label="", *, conditional=False):
        self.edges.append(Dependency(source, target, label, conditional))

    def d2(self, *, linked):
        lines = ["direction: down"]
        if self.columns:
            lines.append(f"grid-columns: {self.columns}")
        for key, (label, kind, link) in self.nodes.items():
            href = f"; link: {link}" if linked and link else ""
            lines.append(f"{key}: {json.dumps(label, ensure_ascii=False)} {{class: {kind}{href}}}")
        if linked and self.back_link:
            lines.append(f"back: Back {{link: {self.back_link}}}")
        for edge in self.edges:
            label = json.dumps(edge.label, ensure_ascii=False)
            style = " {style.stroke-dash: 4}" if edge.conditional else ""
            lines.append(f"{edge.source} -> {edge.target}: {label}{style}")
        return "\n".join(lines) + "\n"


def model_group_label(group, keys, workflow):
    if len(keys) == 1:
        return workflow.nodes[keys[0]].label
    names = [key.rsplit("_", 1)[1] for key in keys]
    return f"{GROUP_LABELS[group]}\n{names[0]}–{names[-1]}"


def build_overview(workflow, groups):
    diagram = Diagram()
    for group, keys in groups.items():
        link = f"layers.{group}" if len(keys) > 1 else f"layers.{keys[0]}"
        diagram.box(group, model_group_label(group, keys, workflow), "model", link=link)
    for node in workflow.nodes.values():
        if node.group not in diagram.nodes:
            kind = "stage" if node.group == "etopo_stats" else "artifact"
            diagram.box(node.group, GROUP_LABELS.get(node.group, node.label), kind)

    visible_edges = set()
    routing_map_edges = {}
    for edge in workflow.dependencies:
        source = workflow.nodes[edge.source].group
        target = workflow.nodes[edge.target].group
        if source == target or source == "normalization":
            continue
        if edge.source.startswith("maps_") and target in ("routers", "main_refiners"):
            routing_map_edges.setdefault((source, target), []).append(
                (workflow.models[edge.target].z_level, workflow.nodes[edge.source].label)
            )
            continue
        label = edge.label
        if source == "etopo_refiners" and target == "main_refiners":
            teacher = edge.source.rsplit("_", 1)[1]
            student = edge.target.rsplit("_", 1)[1]
            label = f"{teacher} teacher for {student}"
        visible_edges.add(Dependency(source, target, label, edge.conditional))
    for (source, target), inputs in routing_map_edges.items():
        inputs.sort()
        first_zoom, first_map = inputs[0]
        last_zoom, last_map = inputs[-1]
        map_range = first_map if first_map == last_map else f"{first_map}–{last_map.removeprefix('maps/')}"
        zoom_range = f"z{first_zoom}" if first_zoom == last_zoom else f"z{first_zoom}–z{last_zoom}"
        visible_edges.add(Dependency(source, target, f"{map_range}\nfor {zoom_range}"))
    diagram.edges.extend(sorted(visible_edges, key=lambda edge: (edge.source, edge.target, edge.label)))
    diagram.box("heading", "Terrain HiGAN training dependencies", "heading")
    diagram.box(
        "legend",
        "Train each map chain and the main refiner chain in zoom order.\n"
        "Shared z0 elevation stats are used throughout.\n"
        "Dashed arrows apply when critic interpolation is enabled.",
        "note",
    )
    return diagram


def build_model_index(group, keys, workflow):
    diagram = Diagram(columns=3)
    diagram.box("heading", model_group_label(group, keys, workflow).replace("\n", " "), "heading")
    diagram.box("back", "Dependency overview", link="_")
    for key in keys:
        diagram.box(key, workflow.nodes[key].label, "model", link=f"_.layers.{key}")
    return diagram


def _input_with_prefix(diagram, prefix):
    return next(key for key in diagram.nodes if key.startswith(prefix))


def _z0_flow(diagram, cfg):
    shards = _input_with_prefix(diagram, "etopo_data_")
    pdf = _input_with_prefix(diagram, "etopo_pdf_")
    diagram.box("real", f"Normalize meters to z0 units\nSelect {cfg.patch_size}×{cfg.patch_size} patches by inverse mean PDF")
    diagram.box("noise", "Spatial Gaussian noise", "artifact")
    diagram.box("generator", "Valid convolutions and stats-derived clipping\nCrop generated fields for patch scoring", "model")
    diagram.box("comparison", "Elevation and four calibrated cardinal differences\nShared critic and hyperplane inputs")
    diagram.box("elevation", "Sort uniform pixel samples\nETOPO candidates and generated fields")
    diagram.box("generator_loss", "Generator update\nELU adversarial, sorted hyperplanes,\nand sorted pixel-elevation loss", "loss")
    diagram.box("critic_loss", _critic_label(cfg), "loss")
    diagram.box("output", "Export generator weights and graphs\nMaterialize maps/z0", "artifact")
    for source, target in (
        (shards, "real"), (pdf, "real"), ("normalization", "real"), ("noise", "generator"),
        ("real", "comparison"), ("generator", "comparison"),
        (shards, "elevation"), ("normalization", "elevation"), ("generator", "elevation"),
        ("comparison", "generator_loss"), ("comparison", "critic_loss"),
        ("elevation", "generator_loss"), ("generator_loss", "output"),
    ):
        diagram.connect(source, target)


def _critic_label(cfg):
    default = "on" if cfg.critic_interpolation_loss_weight else "off"
    return f"Critic update\nSymmetric ELU, score centering and L1\nInterpolation defaults to {default}"


def _upscaler_flow(diagram, cfg):
    source_maps = _input_with_prefix(diagram, "maps_")
    diagram.box("parents", "Crop predecessor maps in z0 units\nSelect by fitted parent-mean PDF")
    diagram.box("generator", "2× bilinear baseline, calibrated cardinal differences and noise\n"
                             "Convolutions predict a calibrated sinh residual", "model")
    diagram.box("reference", f"{cfg.patch_size}×{cfg.patch_size} reference patches")
    diagram.box("comparison", "Elevation and four calibrated cardinal differences\nShared critic and hyperplane inputs")
    diagram.box("generator_loss", "Generator update\nELU adversarial, sorted hyperplanes,\n"
                                  "aligned 2×2 parent-mean MSE", "loss")
    diagram.box("critic_loss", _critic_label(cfg), "loss")
    diagram.box("output", f"Export upscaler weights and graphs\nMaterialize maps/{cfg.level_name}", "artifact")
    diagram.connect(source_maps, "parents")
    diagram.connect("generator", "comparison", "Generated")
    if cfg.use_fabdem_references:
        fabdem = _input_with_prefix(diagram, "fabdem_data_")
        etopo = _input_with_prefix(diagram, "etopo_data_")
        diagram.connect("parents", "reference", "Parent crop means")
        fabdem_match = ("Cap range and match first" if cfg.uses_coarser_fabdem_references
                        else "Match first by pooled elevation distance")
        diagram.connect(fabdem, "reference", fabdem_match)
        diagram.connect(etopo, "reference", "Cap range and match remaining parents")
        diagram.connect("reference", "generator", "Retain matched parent crops")
        capped_sources = "both source ranges" if cfg.uses_coarser_fabdem_references else "ETOPO range"
        diagram.box("interpolation", f"Match pooled generated patches\nAlign means and cap {capped_sources}")
        diagram.connect("generator", "interpolation", "Generated patches")
        diagram.connect(fabdem, "interpolation")
        diagram.connect(etopo, "interpolation")
        diagram.connect("interpolation", "critic_loss", "Mirrored interpolation samples")
    else:
        refiner = _input_with_prefix(diagram, "main_refiner_" if cfg.uses_main_refiner else "etopo_refiner_")
        diagram.connect("parents", "generator")
        diagram.connect(refiner, "critic_loss", "Interpolation targets", conditional=True)
        if cfg.uses_main_refiner:
            diagram.connect("parents", "reference", "Parent crops")
            diagram.connect(refiner, "reference", "Frozen refinement")
        else:
            diagram.connect(_input_with_prefix(diagram, "etopo_data_"), "reference")
            diagram.connect(_input_with_prefix(diagram, "etopo_pdf_"), "reference", "Mean-PDF selection")
            diagram.connect("normalization", "reference", "Normalize meters")
    diagram.connect("reference", "comparison", "Reference and calibration")
    diagram.connect("comparison", "generator_loss")
    diagram.connect("comparison", "critic_loss")
    diagram.connect("generator_loss", "output")


def _refiner_flow(diagram, cfg):
    source = _input_with_prefix(diagram, f"{cfg.source}_data_")
    size = cfg.patch_size
    diagram.box("targets", f"Normalize to z0 units, add small pixel noise\n"
                           f"Select {size}×{size} targets by inverse mean PDF")
    diagram.box("parents", f"2×2 average-pool targets → {size // 2}×{size // 2} parents\n"
                           "Condition on standardized structure, mean and log std")
    diagram.box("residual", "Subtract nearest-upsampled parent and divide by parent std\n"
                            "Apply per-zoom asinh fit from the source shards")
    diagram.box("generator", "Condition on parents and Gaussian noise\n"
                             "Invert asinh and project out each 2×2 block mean", "model")
    diagram.box("comparison", "Score calibrated real and projected residuals\nwith a parent-conditioned critic")
    default = "on" if cfg.hyperplane_loss_weight else "off"
    diagram.box("generator_loss", "Generator update\nELU adversarial and squared block-mean correction\n"
                                  f"Sorted hyperplanes default to {default}", "loss")
    diagram.box("critic_loss", _critic_label(cfg), "loss")
    diagram.box("output", "Export generator.pt and generator.pt2\nRefined 2× patch is in z0 units", "artifact")
    for upstream, downstream in (
        (source, "targets"), ("normalization", "targets"),
        ("targets", "parents"), ("targets", "residual"), ("parents", "residual"),
        ("parents", "generator"), ("residual", "comparison"), ("generator", "comparison"),
        ("comparison", "generator_loss"), ("comparison", "critic_loss"), ("generator_loss", "output"),
    ):
        diagram.connect(upstream, downstream)
    if "fabdem_calibration" in diagram.nodes:
        diagram.connect("fabdem_calibration", "residual", "Load or fit from shards")
    if cfg.source == "etopo":
        diagram.connect(_input_with_prefix(diagram, "etopo_pdf_"), "targets", "Mean-PDF selection")


def _router_flow(diagram):
    fabdem = _input_with_prefix(diagram, "fabdem_data_")
    source_maps = _input_with_prefix(diagram, "maps_")
    diagram.box("fabdem_parents", "2×2 average pool and normalize meters to z0 units\nFABDEM label = 1")
    diagram.box("generated_parents", f"Random {PARENT_SIZE}×{PARENT_SIZE} crops in z0 units\nGenerated label = 0")
    diagram.box("features", f"Balance classes\n{PARENT_SIZE**2} mean-centered values through fixed asinh\n"
                            "Append patch mean in z0 units")
    diagram.box("router", "MLP with LeakyReLU\nOne logit per patch", "model")
    diagram.box("loss", "Router update\nBinary cross-entropy with logits\nMonitor held-out loss and accuracy", "loss")
    diagram.box("output", "Export router.pt\nSigmoid gives the FABDEM score", "artifact")
    for upstream, downstream in (
        (fabdem, "fabdem_parents"), ("normalization", "fabdem_parents"),
        (source_maps, "generated_parents"), ("fabdem_parents", "features"), ("generated_parents", "features"),
        ("fabdem_calibration", "features"), ("features", "router"), ("router", "loss"), ("loss", "output"),
    ):
        diagram.connect(upstream, downstream)


def _main_flow(diagram, cfg):
    source_maps = _input_with_prefix(diagram, "maps_")
    fabdem = _input_with_prefix(diagram, "fabdem_refiner_")
    predecessor = next(key for key in diagram.nodes if key.startswith(("etopo_refiner_", "main_refiner_")))
    router = _input_with_prefix(diagram, "router_")
    diagram.box("parents", f"Crop {cfg.patch_size // 2}×{cfg.patch_size // 2} parents in z0 units\n"
                          "Select by fitted parent-mean PDF")
    diagram.box("routing", f"FABDEM weight is 0 at ≤ {LOW_ELEVATION_M:g} m and 1 at ≥ {HIGH_ELEVATION_M:g} m\n"
                           "Between thresholds, clamp twice the router score to [0, 1]")
    diagram.box("references", "Both frozen teachers refine the same parents\n"
                              "Fit the student's asinh scale to routed SI residuals")
    diagram.box("student", "Condition on standardized parents, mean, log std and noise\n"
                           "Project out each 2×2 block mean", "model")
    diagram.box("comparison", "Compare calibrated residuals per teacher branch\nWeight each branch by routing")
    diagram.box("generator_loss", "Student update\nWeighted branch ELU losses and squared block-mean correction\n"
                                  "Weighted hyperplanes when enabled", "loss")
    diagram.box("critic_loss", "Separate critic update for each teacher\nELU, score centering, L1 and weighted interpolation",
                "loss")
    diagram.box("output", "Export generator.pt and generator.pt2\nRefined 2× patch is in z0 units", "artifact")
    for upstream, downstream in (
        (source_maps, "parents"), ("parents", "routing"), ("normalization", "routing"), (router, "routing"),
        ("parents", "references"), (predecessor, "references"), (fabdem, "references"),
        ("routing", "references"), ("references", "student"), ("parents", "student"),
        ("references", "comparison"), ("routing", "comparison"), ("student", "comparison"),
        ("comparison", "generator_loss"), ("comparison", "critic_loss"), ("generator_loss", "output"),
    ):
        diagram.connect(upstream, downstream)


def build_model_flow(key, workflow):
    group = workflow.nodes[key].group
    diagram = Diagram(back_link="_" if group == key else f"_.layers.{group}")
    diagram.box("heading", workflow.nodes[key].label, "heading")
    for edge in workflow.dependencies:
        if edge.target == key:
            trainable = edge.source in workflow.models
            label = workflow.nodes[edge.source].label
            link = f"_.layers.{edge.source}" if trainable else ""
            diagram.box(edge.source, f"{label}\nFrozen" if trainable else label,
                        "model" if trainable else "artifact", link=link)

    config = workflow.models[key]
    if isinstance(config, Z0GeneratorConfig):
        _z0_flow(diagram, config)
    elif isinstance(config, ZnUpscalerConfig):
        _upscaler_flow(diagram, config)
    elif isinstance(config, PatchRefinerRouterConfig):
        _router_flow(diagram)
    elif config.source == "main":
        _main_flow(diagram, config)
    else:
        _refiner_flow(diagram, config)
    return diagram


def _source(overview, boards, *, linked):
    layers = "".join(
        f"  {key}: {{\n{textwrap.indent(board.d2(linked=linked), '    ')}  }}\n"
        for key, board in boards.items()
    )
    return f"{D2_CLASSES}\n{overview.d2(linked=linked)}\nlayers: {{\n{layers}}}\n"


def _render(executable, source, target, *, input_text=None):
    result = subprocess.run(
        [executable, "--layout", "elk", "--pad", "28", str(source), str(target)],
        input=input_text, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())


def _write_viewer(output_dir):
    template = files(__package__).joinpath("training_viewer.html").read_text(encoding="utf-8")
    boards = []
    for path in sorted((output_dir / "interactive").glob("*.svg")):
        svg = path.read_text(encoding="utf-8")
        if svg.startswith("<?xml"):
            svg = svg.partition("?>")[2]
        boards.append(f'<template data-board="{escape(path.name)}">{svg}</template>')

    viewer = output_dir / "viewer.html"
    viewer.write_text(template.replace("<!-- D2 BOARDS -->", "\n".join(boards)), encoding="utf-8")
    return viewer


def generate_diagrams(output_dir: Path, executable: str):
    workflow = build_workflow()
    groups = {}
    for key in workflow.models:
        groups.setdefault(workflow.nodes[key].group, []).append(key)

    overview = build_overview(workflow, groups)
    flows = {key: build_model_flow(key, workflow) for key in workflow.models}
    indexes = {
        group: build_model_index(group, keys, workflow)
        for group, keys in groups.items() if len(keys) > 1
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    source = output_dir / "training.d2"
    source.write_text(_source(overview, {**indexes, **flows}, linked=True), encoding="utf-8")
    _render(executable, source, output_dir / "interactive.svg")

    static_dir = output_dir / "static"
    _render(executable, "-", output_dir / "static.svg", input_text=_source(overview, flows, linked=False))
    (static_dir / "index.svg").replace(static_dir / "overview.svg")
    return _write_viewer(output_dir), static_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "training_diagrams")
    parser.add_argument("--d2", default="d2", help="D2 executable name or path")
    args = parser.parse_args(argv)
    executable = shutil.which(args.d2)
    if executable is None:
        parser.exit(1, f"D2 executable not found: {args.d2}. Install with `brew install d2` or pass --d2.\n")
    try:
        viewer, static_dir = generate_diagrams(args.output_dir.expanduser(), executable)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"Could not render training diagrams: {error}\n")
    print(f"Open the offline viewer at {viewer}")
    print(f"Standalone figures are in {static_dir}")


if __name__ == "__main__":
    main()
