from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory


def probe_model_export(
    export: Callable[..., tuple[Path, ...]],
    *,
    load_checkpoint: Callable[[Path], object] | None = None,
) -> None:
    """Export without publishing and optionally reload the first artifact, the checkpoint."""
    with TemporaryDirectory() as directory:
        paths = export(output_dir=Path(directory), update_latest=False)
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Export probe did not write {path}")
        if load_checkpoint is not None:
            load_checkpoint(paths[0])
