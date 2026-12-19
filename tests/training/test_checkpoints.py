from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from terrain_higan.training.checkpoints import BestWeightsCheckpoint
from terrain_higan.training.export import probe_model_export


@pytest.mark.parametrize("start", [30_000, 50_000])
def test_best_weights_and_cumulative_archive_improvement(tmp_path, start):
    model = torch.nn.Linear(1, 1)
    path = tmp_path / "best.safetensors"

    def save(step, score):
        save_file(model.state_dict(), path, metadata={"step": str(step), "score": str(score)})

    checkpoint = BestWeightsCheckpoint(save, path=path, start_step=start, metric="loss")
    for step, score in enumerate([1., 100., 98., 96., 95., float("nan"), float("inf"), 94.], start - 1):
        with torch.no_grad():
            model.weight.fill_(step)
        checkpoint.consider(step, torch.tensor(score, dtype=torch.float64, requires_grad=True))
        # Simulate optimizer update after considering the batch score.
        with torch.no_grad():
            model.weight.add_(100)
    assert checkpoint.selected_checkpoint == (start + 6, 94.)
    assert checkpoint.archived_checkpoint == (start + 3, 95.)
    assert load_file(path)["weight"].item() == start + 6
    archives = sorted((tmp_path / "checkpoints").glob("*.safetensors"))
    assert len(archives) == 2
    assert [load_file(p)["weight"].item() for p in archives] == [start, start + 3]
    with safe_open(path, framework="pt") as saved:
        assert saved.metadata() == {"step": str(start + 6), "score": "94.0"}
    checkpoint.consider(start + 7, torch.tensor(0.))
    checkpoint.consider(start + 8, torch.tensor(0.))
    assert checkpoint.selected_checkpoint == (start + 7, 0.)
    assert checkpoint.archived_checkpoint == (start + 7, 0.)


@pytest.mark.parametrize("contents", [b"onnx", b"", None], ids=["complete", "empty", "missing"])
def test_export_probe_validates_artifacts_and_cleans_up_without_publishing(contents):
    def write_export(*, output_dir, update_latest):
        assert not update_latest
        checkpoint = output_dir / "model.safetensors"
        onnx = output_dir / "model.onnx"
        checkpoint.write_bytes(b"checkpoint")
        if contents is not None:
            onnx.write_bytes(contents)
        return checkpoint, onnx

    def read_checkpoint(path):
        assert path.read_bytes() == b"checkpoint"

    export = Mock(side_effect=write_export)
    load_checkpoint = Mock(side_effect=read_checkpoint)
    if contents:
        probe_model_export(export, load_checkpoint=load_checkpoint)
        load_checkpoint.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match=r"Export probe did not write .*model\.onnx"):
            probe_model_export(export, load_checkpoint=load_checkpoint)
        load_checkpoint.assert_not_called()
    assert not export.call_args.kwargs["output_dir"].exists()
