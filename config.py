"""Project-relative configuration and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: Path = REPO_ROOT / "config" / "project.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load project configuration from YAML using repo-relative path."""
    path = config_path or CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a project-relative path against REPO_ROOT."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()
