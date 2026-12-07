"""Train stochastic patch refiners on terrain shards or routed teacher outputs."""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.patch_mean_pdf import load_patch_mean_pdf
from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.stochastic_patch_refiner.config import PATH_OPTIONS, SOURCE_Z_LEVELS, PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.data import SAMPLING_POLICY, SelectPatchesStage
from terrain_higan.projects.stochastic_patch_refiner.export import export_generator
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, PatchCritic
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.stochastic_patch_refiner.stages import StepData, TrainStage, LogStage, CheckpointStage
from terrain_higan.training.latest import update_latest_symlink
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.patch_calibration import generate_patch_calibration, load_patch_calibration
from terrain_higan.training.training_loop import TrainingLoop


def _load_training_calibration(config, device):
    pdf_path = config.analysis_dir / f"z{config.z_level}" / "patch_mean_pdf.pt"
    missing_fabdem_pdf = config.source == "fabdem" and not pdf_path.is_file()
    try:
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    except FileNotFoundError:
        calibration = None
    if calibration is None or missing_fabdem_pdf:
        print(f"Generating {config.source.upper()} patch calibration for z{config.z_level}", flush=True)
        generate_patch_calibration(
            config.z_level, base_dir=config.base_dir, stats_dir=config.analysis_dir, device=device,
            save_mean_pdf=missing_fabdem_pdf,
        )
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    return calibration, load_patch_mean_pdf(pdf_path, device=device)


def train_patch_refiner(config):
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    normalization = asdict(load_elevation_normalization())
    if config.source == "main":
        return _train_main_refiner(config, device, normalization)
    calibration, pdf = _load_training_calibration(config, device)
    residual_fit = calibration.asinh.si_residual
    if calibration.patch_size != config.patch_size or residual_fit is None:
        raise ValueError(f"Expected a calibrated {config.patch_size}x{config.patch_size} SI residual fit for z{config.z_level}")
    PatchMeanSampler(pdf)
    generator = PatchRefiner(config.z_level, residual_vs=residual_fit.vs, residual_vh=residual_fit.vh).to(device)
    critic = PatchCritic(config.patch_size).to(device)
    probes = RandomHyperplanes(patch_size=config.patch_size).to(device) if config.hyperplane_loss_weight else None
    # Find export/interface problems before spending a training budget.
    with TemporaryDirectory() as directory:
        export_generator(generator, directory, normalization=normalization)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    document = dict(config=asdict(config), sampling_policy=SAMPLING_POLICY,
                    patch_calibration=asdict(calibration),
                    elevation_normalization=normalization)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(document, default=str, indent=2) + "\n")
    torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    gopt = torch.optim.Adam(generator.parameters(), lr=config.learning_rate)
    copt = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0., 0.9))
    writer = SummaryWriter(str(config.run_dir))
    try:
        loader = PatchLoaderStage(z_level=config.z_level, patch_size=config.patch_size, patches_per_batch=config.candidates_per_batch,
                                  target_attr="candidate_patches", base_dir=config.base_dir, device=device)
        selector = SelectPatchesStage(config, pdf, noise_std=calibration.noise_std_m / normalization["std_m"])
        stages = [loader, selector, TrainStage(generator, critic, probes, gopt, copt, config),
                  LogStage(config, generator, critic, writer, normalization),
                  CheckpointStage(config, generator, critic, gopt, copt, normalization)]
        TrainingLoop(stages, StepData, config.num_steps).run()
        # Periodic/final eager weights are durable even if PT2 validation fails.
        paths = export_generator(generator, config.model_run_dir, normalization=normalization)
        update_latest_symlink(config.model_level_dir, config.model_run_dir)
        print(f"Exported stochastic patch refiner to {config.model_run_dir}")
        return paths
    finally:
        writer.close()


def _train_main_refiner(config, device, normalization):
    from torch.utils.tensorboard import SummaryWriter

    from terrain_higan.projects.patch_refiner_router.export import load_router
    from terrain_higan.projects.stochastic_patch_refiner.export import load_generator
    from terrain_higan.projects.stochastic_patch_refiner.main_data import MainParentsStage, MapParents, fit_main_residual
    from terrain_higan.projects.stochastic_patch_refiner.main_stages import MainLogStage, MainStepData, MainTrainStage
    from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import analyze_input_maps

    teacher_paths = {
        "predecessor": config.predecessor_refiner_path.resolve(strict=True),
        "fabdem": config.fabdem_refiner_path.resolve(strict=True),
    }
    teachers = {name: load_generator(path, device=device, expected_normalization=normalization)
                for name, path in teacher_paths.items()}
    for name, zoom in (("predecessor", config.z_level - 1), ("fabdem", config.z_level)):
        teacher = teachers[name]
        if teacher.z_level != zoom or teacher.patch_size != config.patch_size:
            raise ValueError(f"Expected a z{zoom} {config.patch_size}x{config.patch_size} {name} refiner")
    router_path = config.router_path.resolve(strict=True)
    router = load_router(router_path, device=device, expected_z_level=config.z_level, expected_normalization=normalization)
    calibration_source = MapParents(config, device, seed=config.seed + 1)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Fitting a parent patch PDF from {config.predecessor_name} maps", flush=True)
    analysis = analyze_input_maps(
        z_level=config.z_level, maps_dir=config.maps_dir, output_dir=config.model_run_dir,
        source_level_name=config.predecessor_name, patch_size=config.patch_size // 2,
        patches_per_map=1, seed=config.seed, device=device,
    )
    pdf = load_patch_mean_pdf(analysis.pdf_path, device=device)
    PatchMeanSampler(pdf)
    print(f"Fitting the main refiner residual scale from {config.calibration_sample_size:,} routed targets", flush=True)
    fit = fit_main_residual(config, calibration_source, pdf, teachers, router, normalization)
    del calibration_source
    generator = PatchRefiner(config.z_level, residual_vs=fit.vs, residual_vh=fit.vh).to(device)
    critics = {name: PatchCritic(config.patch_size).to(device) for name in teachers}
    probes = RandomHyperplanes(patch_size=config.patch_size).to(device) if config.hyperplane_loss_weight else None
    with TemporaryDirectory() as directory:
        export_generator(generator, directory, normalization=normalization)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    document = dict(config=asdict(config), parent_pdf=analysis.pdf_path.name, teachers=teacher_paths,
                    router=router_path, residual_fit=asdict(fit), elevation_normalization=normalization)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(document, default=str, indent=2) + "\n")
    gopt = torch.optim.Adam(generator.parameters(), lr=config.learning_rate)
    copts = {name: torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0., 0.9))
             for name, critic in critics.items()}
    print(f"TensorBoard logs: {config.run_dir}", flush=True)
    with SummaryWriter(str(config.run_dir)) as writer:
        source = MapParents(config, device, seed=config.seed + 2)
        loader = MainParentsStage(source, pdf, router, normalization)
        try:
            stages = [loader, MainTrainStage(config, generator, critics, teachers, probes, gopt, copts),
                      MainLogStage(config, generator, teachers, writer, normalization),
                      CheckpointStage(config, generator, critics, gopt, copts, normalization)]
            TrainingLoop(stages, MainStepData, config.num_steps).run()
        finally:
            loader.close()
    paths = export_generator(generator, config.model_run_dir, normalization=normalization)
    update_latest_symlink(config.model_level_dir, config.model_run_dir)
    print(f"Exported main stochastic patch refiner to {config.model_run_dir}")
    return paths


def main(argv=None):
    defaults = PatchRefinerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z-level", type=int, choices=range(1, 15), metavar="N",
                        help="Train one zoom. Defaults to all levels for the selected source.")
    parser.add_argument("--source", choices=SOURCE_Z_LEVELS,
                        help="Use main for routed z11–z14 refiners. Defaults to FABDEM at z11–z14 and ETOPO otherwise.")
    parser.add_argument("--hyperplane-loss-weight", type=float,
                        help="Defaults to zero with critic interpolation, or one without it.")
    for name in PATH_OPTIONS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    for item in fields(defaults):
        if item.name in ("z_level", "source", "hyperplane_loss_weight", *PATH_OPTIONS):
            continue
        value = getattr(defaults, item.name)
        if isinstance(value, bool):
            parser.add_argument("--" + item.name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=value)
            continue
        parser.add_argument("--" + item.name.replace("_", "-"),
                            type=type(value), default=value)
    options = vars(parser.parse_args(argv))
    z_level = options.pop("z_level")
    if z_level is not None:
        source = options["source"]
        if source is not None and z_level not in SOURCE_Z_LEVELS[source]:
            parser.error(f"Source {source} does not support z{z_level}")
        return train_patch_refiner(PatchRefinerConfig(z_level=z_level, **options))
    return [train_patch_refiner(PatchRefinerConfig(z_level=z, **options))
            for z in SOURCE_Z_LEVELS[options["source"] or "etopo"]]


if __name__ == "__main__":
    main()
