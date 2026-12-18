"""Model and artifact dependencies for the maintained training entry points."""

from dataclasses import dataclass, field
from graphlib import TopologicalSorter

from terrain_higan.constants import MAX_ETOPO_PATCH_Z_LEVEL
from terrain_higan.projects.patch_refiner_router.config import (
    CALIBRATION_Z_LEVEL,
    ZOOM_LEVELS,
    PatchRefinerRouterConfig,
)
from terrain_higan.projects.stochastic_patch_refiner.config import SOURCE_Z_LEVELS, PatchRefinerConfig
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.zn_map_upscaler.config import Z_LEVEL_CONFIGS, ZnUpscalerConfig


@dataclass(frozen=True)
class Node:
    label: str
    group: str


@dataclass(frozen=True)
class Dependency:
    source: str
    target: str
    label: str
    conditional: bool = False


@dataclass
class Workflow:
    nodes: dict[str, Node] = field(default_factory=dict)
    models: dict[str, Z0GeneratorConfig | ZnUpscalerConfig | PatchRefinerConfig | PatchRefinerRouterConfig] = field(
        default_factory=dict
    )
    dependencies: list[Dependency] = field(default_factory=list)

    def add_model(self, key, label, group, config):
        self.nodes[key] = Node(label, group)
        self.models[key] = config

    def connect(self, source, target, label="", *, conditional=False):
        self.dependencies.append(Dependency(source, target, label, conditional))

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
    workflow.nodes.update({
        "normalization": Node("Shared z0 elevation stats\nstats/z0/stats.json", "normalization"),
        "fabdem_calibration": Node(f"FABDEM z{CALIBRATION_Z_LEVEL} calibration", "fabdem_calibration"),
    })
    for source, levels in (("etopo", (0, *SOURCE_Z_LEVELS["etopo"])), ("fabdem", SOURCE_Z_LEVELS["fabdem"])):
        for zoom in levels:
            workflow.nodes[f"{source}_data_z{zoom}"] = Node(f"{source.upper()} z{zoom} shards", f"{source}_data")
    for zoom in (0, *SOURCE_Z_LEVELS["etopo"]):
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
    workflow.connect(f"fabdem_data_z{CALIBRATION_Z_LEVEL}", "fabdem_calibration", "Fit from shards")
    workflow.connect("normalization", "fabdem_calibration")

    workflow.add_model("generator_z0", "z0 generator", "generator_z0", Z0GeneratorConfig())
    workflow.connect("etopo_data_z0", "generator_z0", "Reference patches")
    workflow.connect("etopo_pdf_z0", "generator_z0", "Reference sampling")
    workflow.nodes["maps_z0"] = Node("maps/z0", "generator_z0")
    workflow.connect("generator_z0", "maps_z0", "Materialize map pool")

    for level in Z_LEVEL_CONFIGS:
        config = ZnUpscalerConfig(z_level=level.z_level)
        name = level.level_name
        key = f"upscaler_{name}"
        if config.use_fabdem_references:
            group = "fabdem_upscalers"
        elif config.uses_main_refiner:
            group = "main_refiner_upscalers"
        elif config.critic_interpolation_loss_weight:
            group = "upscalers_interpolation"
        else:
            group = "upscalers"
        workflow.add_model(key, f"{name} map upscaler", group, config)
        workflow.nodes[f"maps_{name}"] = Node(f"maps/{name}", group)
        workflow.connect(f"maps_{config.predecessor_level_name}", key, "Predecessor maps")
        workflow.connect(key, f"maps_{name}", "Materialize map pool")
        if config.use_fabdem_references:
            workflow.connect(f"fabdem_data_z{config.fabdem_reference_z_level}", key, "Measured patch candidates")
            workflow.connect(f"etopo_data_z{MAX_ETOPO_PATCH_Z_LEVEL}", key, "Measured fallback candidates")
        elif config.uses_main_refiner:
            workflow.connect(
                f"main_refiner_z{config.refiner_z_level}", key, f"Frozen z{config.refiner_z_level} main refiner references",
            )
        else:
            workflow.connect(f"etopo_data_z{config.z_level}", key, "Same-zoom reference patches")
            workflow.connect(f"etopo_pdf_z{config.z_level}", key, "Reference sampling")
            default = "on" if config.critic_interpolation_loss_weight else "off"
            workflow.connect(
                f"etopo_refiner_z{config.refiner_z_level}", key,
                f"Same-zoom interpolation\nDefault {default}", conditional=True,
            )

    for source, levels in SOURCE_Z_LEVELS.items():
        for zoom in levels:
            config = PatchRefinerConfig(z_level=zoom, source=source)
            key = f"{source}_refiner_z{zoom}"
            label = source if source == "main" else source.upper()
            workflow.add_model(key, f"z{zoom} {label} refiner", f"{source}_refiners", config)
            if source == "main":
                previous = "main" if zoom - 1 in levels else "etopo"
                workflow.connect(f"{previous}_refiner_z{zoom - 1}", key, "Frozen predecessor teacher")
                workflow.connect(f"fabdem_refiner_z{zoom}", key, "Frozen same-zoom FABDEM teacher")
                workflow.connect(f"router_z{zoom}", key, "Frozen same-zoom router")
                workflow.connect(f"maps_{config.predecessor_name}", key, "Predecessor maps")
            else:
                workflow.connect(f"{source}_data_z{zoom}", key, "Same-zoom patches")
                if source == "etopo":
                    workflow.connect(f"etopo_pdf_z{zoom}", key, "Reference sampling")
                if source == "fabdem" and zoom == CALIBRATION_Z_LEVEL:
                    workflow.connect("fabdem_calibration", key, "Load or fit during training")

    for zoom in ZOOM_LEVELS:
        config = PatchRefinerRouterConfig(z_level=zoom)
        key = f"router_z{zoom}"
        workflow.add_model(key, f"z{zoom} patch refiner router", "routers", config)
        workflow.connect(f"fabdem_data_z{zoom}", key, "Same-zoom FABDEM patches")
        workflow.connect(f"maps_{config.predecessor_dir.name}", key, "Predecessor maps")
        workflow.connect("fabdem_calibration", key, "Fixed structure transform")

    for key in workflow.models:
        workflow.connect("normalization", key)
    workflow.validate()
    return workflow
