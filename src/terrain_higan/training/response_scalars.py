"""Adam parameter groups and cross-run reuse of learned response scalars."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def scalar_parameters(generator):
    return dict(generator.output_response.named_parameters())


def create_generator_optimizer(generator, *, learning_rate: float, scalar_learning_rate: float):
    scalars = tuple(scalar_parameters(generator).values())
    scalar_ids = {id(parameter) for parameter in scalars}
    network = [parameter for parameter in generator.parameters() if id(parameter) not in scalar_ids]
    return torch.optim.Adam([
        {"params": network},
        {"params": scalars, "lr": scalar_learning_rate},
    ], lr=learning_rate, betas=(0.0, 0.9))


def save_scalar_parameters(generator, path: Path) -> None:
    write_scalar_cache(scalar_parameters(generator), path)


def write_scalar_cache(parameters, path: Path) -> None:
    values = {name: parameter.item() for name, parameter in parameters.items()}
    if not all(math.isfinite(value) for value in values.values()):
        print(f"Keeping previous scalar cache: non-finite parameters at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
                            delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(values, handle, indent=2)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@torch.no_grad()
def restore_scalar_parameters(generator, path: Path) -> Path | None:
    """Use the cache, or seed it from the newest compatible level checkpoint."""
    parameters = scalar_parameters(generator)
    values = json.loads(path.read_text()) if path.exists() else {}
    if parameters.keys() <= values.keys():
        source = path
    else:
        keys = {name: f'output_response.{name}' for name in parameters}
        checkpoints = sorted(path.parent.glob('*/generator.pt'), key=lambda p: p.stat().st_mtime, reverse=True)
        for source in checkpoints:
            state = torch.load(source, weights_only=True, map_location='cpu').get('state_dict', {})
            if all(key in state for key in keys.values()):
                values = {name: state[key].item() for name, key in keys.items()}
                if all(math.isfinite(value) for value in values.values()):
                    break
        else:
            return None
    if not all(math.isfinite(values[name]) for name in parameters):
        raise ValueError(f'Non-finite learned scalars in {source}')
    for name, parameter in parameters.items():
        parameter.fill_(values[name])
    if source != path:
        save_scalar_parameters(generator, path)
    return source
