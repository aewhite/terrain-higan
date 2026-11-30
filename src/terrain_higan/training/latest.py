"""Atomic publication of the current model run."""

from pathlib import Path
from uuid import uuid4


def update_latest_symlink(model_dir: Path, model_run_dir: Path) -> None:
    """Atomically point ``latest`` at a completed run beneath ``model_dir``."""
    latest = model_dir / "latest"
    temporary = latest.with_name(f".latest.{uuid4().hex}.tmp")
    target = model_run_dir.relative_to(model_dir)
    temporary.symlink_to(target, target_is_directory=True)
    try:
        temporary.replace(latest)
    finally:
        temporary.unlink(missing_ok=True)
