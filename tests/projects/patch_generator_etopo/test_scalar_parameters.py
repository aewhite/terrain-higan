"""Check scalar learning rates, per-level reuse, and cache durability."""

import json
import os

import pytest
import torch

from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import save_generator_checkpoint
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.patch_generator_etopo.scalar_parameters import (
    create_generator_optimizer, restore_scalar_parameters, save_scalar_parameters, scalar_parameters,
)


def make_generator():
    return PatchGenerator(z_level=0, patch_size=3, encoder_layer_specs='c8/k3 c4/k3 c2/k3',
                          generator_layer_specs='c8/k3 c4/k3 c1/k1')


def set_scalars(model, offset):
    with torch.no_grad():
        for index, parameter in enumerate(scalar_parameters(model).values()):
            parameter.fill_(offset + index * .25)


def test_optimizer_updates_scalars_faster_and_covers_each_parameter_once():
    model = make_generator()
    optimizer = create_generator_optimizer(model, learning_rate=.001, scalar_learning_rate=.01)
    grouped = [p for group in optimizer.param_groups for p in group['params']]
    assert len(grouped) == len({id(p) for p in grouped}) == len(list(model.parameters()))
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters()}
    before = {id(p): p.detach().clone() for p in model.parameters()}
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scalar_ids = {id(p) for p in scalar_parameters(model).values()}
    for parameter in model.parameters():
        expected = .01 if id(parameter) in scalar_ids else .001
        torch.testing.assert_close(before[id(parameter)] - parameter, torch.full_like(parameter, expected))


def test_cache_restores_only_scalars_and_keeps_levels_separate(tmp_path):
    config = PatchGeneratorConfig(model_dir=tmp_path)
    source = make_generator()
    set_scalars(source, -.5)
    save_scalar_parameters(source, config.scalar_cache_path)
    values = json.loads(config.scalar_cache_path.read_text())
    assert set(values) == {'hs', 'vs'}
    config.scalar_cache_path.write_text(json.dumps(dict(values, s=1.5)))
    target = make_generator()
    before = {name: p.detach().clone() for name, p in target.named_parameters()}
    scalar_ids = {id(p) for p in scalar_parameters(target).values()}
    assert restore_scalar_parameters(target, config.scalar_cache_path) == config.scalar_cache_path
    for name, parameter in target.named_parameters():
        if id(parameter) not in scalar_ids:
            torch.testing.assert_close(parameter, before[name])
    for name, parameter in scalar_parameters(target).items():
        torch.testing.assert_close(parameter, scalar_parameters(source)[name])
    assert restore_scalar_parameters(target, PatchGeneratorConfig(z_level=1, model_dir=tmp_path).scalar_cache_path) is None


def test_missing_cache_bootstraps_from_newest_compatible_checkpoint(tmp_path):
    config = PatchGeneratorConfig(model_dir=tmp_path)
    model = make_generator()
    for run, offset, timestamp in [('older', -.5, 10), ('newer', .5, 20)]:
        set_scalars(model, offset)
        path = config.scalar_cache_path.parent / run / 'generator.pt'
        save_generator_checkpoint(model, path, z_level=0)
        os.utime(path, (timestamp, timestamp))
    incompatible = config.scalar_cache_path.parent / 'legacy' / 'generator.pt'
    incompatible.parent.mkdir()
    torch.save({'state_dict': {}}, incompatible)
    os.utime(incompatible, (30, 30))
    restored = make_generator()
    source = restore_scalar_parameters(restored, config.scalar_cache_path)
    assert source.parent.name == 'newer'
    for name, parameter in scalar_parameters(restored).items():
        torch.testing.assert_close(parameter, scalar_parameters(model)[name])
    assert config.scalar_cache_path.is_file()
    # Once cached, a new run uses the explicit cache rather than replacing it
    # with checkpoint values from another run.
    set_scalars(model, 1.5)
    save_generator_checkpoint(model, source, z_level=0)
    assert restore_scalar_parameters(restored, config.scalar_cache_path) == config.scalar_cache_path
    assert restored.output_response.hs.item() == .5


def test_nonfinite_training_values_do_not_overwrite_good_cache(tmp_path):
    model = make_generator()
    path = tmp_path / 'scalars.json'
    save_scalar_parameters(model, path)
    before = path.read_bytes()
    with torch.no_grad():
        model.output_response.hs.fill_(float('nan'))
    save_scalar_parameters(model, path)
    assert path.read_bytes() == before
    assert not path.with_suffix('.json.tmp').exists()


def test_scalar_learning_rate_must_be_positive():
    with pytest.raises(ValueError, match='scalar_learning_rate'):
        PatchGeneratorConfig(scalar_learning_rate=0)


def test_periodic_checkpoint_updates_scalar_cache(tmp_path):
    from unittest.mock import Mock
    from terrain_higan.projects.patch_generator_etopo.stages import LogStage, PatchGeneratorStepData
    from terrain_higan.training.training_loop import TrainingContext

    config = PatchGeneratorConfig(model_dir=tmp_path, checkpoint_every_steps=1,
                                  log_every_steps=100, image_every_steps=100)
    model = make_generator()
    set_scalars(model, -.5)
    stage = LogStage(config, model, Mock(), (-1., 1.))
    stage.run(TrainingContext(1, PatchGeneratorStepData()))
    cached = json.loads(config.scalar_cache_path.read_text())
    assert cached == {name: parameter.item() for name, parameter in scalar_parameters(model).items()}
    assert (config.model_run_dir / 'generator.pt').is_file()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA host required')
@pytest.mark.parametrize('interrupted', [False, True])
def test_training_exit_saves_latest_scalars(tmp_path, monkeypatch, interrupted):
    from types import SimpleNamespace
    from terrain_higan.projects.patch_generator_etopo import train

    config = PatchGeneratorConfig(device='cuda:0', model_dir=tmp_path / 'models',
                                  analysis_dir=tmp_path / 'pdfs', run_root=tmp_path / 'runs',
                                  encoder_layer_specs='c8/k3 c4/k3 c2/k3',
                                  generator_layer_specs='c8/k3 c4/k3 c1/k1', critic_layer_specs='c8/k3 c4/k1')
    config.patch_mean_pdf_path.parent.mkdir(parents=True)
    torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
    monkeypatch.setattr(train, 'export_patch_generator', lambda *args, **kwargs: {})
    monkeypatch.setattr(train, 'PatchLoaderStage', lambda **kwargs: object())

    class Loop:
        def __init__(self, stages, *args):
            self.generator = next(stage.generator for stage in stages if isinstance(stage, train.TrainStage))
            self.context = SimpleNamespace(step_number=1)

        def run(self, **kwargs):
            set_scalars(self.generator, .5)
            if interrupted:
                raise KeyboardInterrupt

    monkeypatch.setattr(train, 'TrainingLoop', Loop)
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            train.train_patch_generator(config)
    else:
        train.train_patch_generator(config)
    cached = json.loads(config.scalar_cache_path.read_text())
    assert cached == dict(hs=.5, vs=.75)
