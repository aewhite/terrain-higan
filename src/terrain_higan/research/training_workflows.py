"""Model and artifact dependencies for the maintained training entry points."""

from dataclasses import dataclass, field
from graphlib import TopologicalSorter

from terrain_higan.constants import MAX_ETOPO_PATCH_Z_LEVEL
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.zn_map_upscaler.config import (
    MAX_FABDEM_PATCH_Z_LEVEL, Z_LEVEL_CONFIGS, ZnUpscalerConfig,
)


@dataclass(frozen=True)
class Node:
    label: str
    group: str


@dataclass(frozen=True)
class Dependency:
    source: str
    target: str
    label: str


@dataclass
class Workflow:
    nodes: dict[str, Node] = field(default_factory=dict)
    models: dict[str, Z0GeneratorConfig | ZnUpscalerConfig] = field(default_factory=dict)
    dependencies: list[Dependency] = field(default_factory=list)

    def add_model(self, key, label, group, config):
        self.nodes[key] = Node(label, group)
        self.models[key] = config

    def connect(self, source, target, label=""):
        self.dependencies.append(Dependency(source, target, label))

    def validate(self):
        order = TopologicalSorter()
        for key in self.nodes:
            order.add(key)
        for edge in self.dependencies:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError(f"Unknown node in {edge.source} -> {edge.target}")
            order.add(edge.target, edge.source)
        tuple(order.static_order())


def build_workflow():
    workflow = Workflow()
    workflow.nodes["normalization"] = Node("Shared z0 elevation stats\nstats/z0/stats.json", "normalization")
    etopo_levels = range(MAX_ETOPO_PATCH_Z_LEVEL + 1)
    fabdem_levels = range(MAX_ETOPO_PATCH_Z_LEVEL + 1, MAX_FABDEM_PATCH_Z_LEVEL + 1)
    for source, levels in (("etopo", etopo_levels), ("fabdem", fabdem_levels)):
        for zoom in levels:
            workflow.nodes[f"{source}_data_z{zoom}"] = Node(f"{source.upper()} z{zoom} shards", f"{source}_data")
    for zoom in etopo_levels:
        stats = f"etopo_stats_z{zoom}"
        pdf = f"etopo_pdf_z{zoom}"
        workflow.nodes[stats] = Node(f"Generate ETOPO z{zoom} dataset stats", "etopo_stats")
        workflow.nodes[pdf] = Node(f"ETOPO z{zoom} patch-mean PDF\nstats/z{zoom}/patch_mean_pdf.pt", "etopo_pdf")
        workflow.connect(f"etopo_data_z{zoom}", stats, "Raw elevation patches")
        workflow.connect(stats, pdf, "Fit density in z0 units")
        if zoom == 0:
            workflow.connect(stats, "normalization")
        else:
            workflow.connect("normalization", stats, "Normalize elevations")

    workflow.add_model("generator_z0", "z0 generator", "generator_z0", Z0GeneratorConfig())
    workflow.connect("etopo_data_z0", "generator_z0", "Reference patches")
    workflow.connect("etopo_pdf_z0", "generator_z0", "Reference sampling")
    workflow.nodes["maps_z0"] = Node("maps/z0", "generator_z0")
    workflow.connect("generator_z0", "maps_z0", "Materialize map pool")

    for level in Z_LEVEL_CONFIGS:
        config = ZnUpscalerConfig(z_level=level.z_level)
        name = level.level_name
        key = f"upscaler_{name}"
        group = "fabdem_upscalers" if config.use_fabdem_references else "upscalers"
        workflow.add_model(key, f"{name} map upscaler", group, config)
        workflow.nodes[f"maps_{name}"] = Node(f"maps/{name}", group)
        workflow.connect(f"maps_{config.predecessor_level_name}", key, "Predecessor maps")
        workflow.connect(key, f"maps_{name}", "Materialize map pool")
        if config.use_fabdem_references:
            workflow.connect(f"fabdem_data_z{config.fabdem_reference_z_level}", key, "Measured patch candidates")
            workflow.connect(f"etopo_data_z{MAX_ETOPO_PATCH_Z_LEVEL}", key, "Measured fallback candidates")
        else:
            workflow.connect(f"etopo_data_z{config.z_level}", key, "Same-zoom reference patches")
            workflow.connect(f"etopo_pdf_z{config.z_level}", key, "Reference sampling")

    for key in workflow.models:
        workflow.connect("normalization", key)
    workflow.validate()
    return workflow
