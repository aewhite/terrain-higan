import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from terrain_higan.training.checkpoints import BestWeightsCheckpoint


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
