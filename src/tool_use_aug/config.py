"""Load Hydra settings."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "configs").is_dir() else Path.cwd()


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Compose and resolve a Hydra YAML file.

    Args:
        path: Configuration path relative to the caller's working directory or absolute.
        overrides: Hydra overrides.

    Returns:
        The resolved configuration as a plain dictionary.

    Raises:
        FileNotFoundError: The configuration file is missing.
        ValueError: The file extension or configuration root is unsupported.
    """
    path = Path(path).resolve(strict=True)
    if path.suffix != ".yaml":
        raise ValueError(f"Expected a .yaml configuration, got {path.name}")
    with initialize_config_dir(config_dir=str(path.parent), version_base="1.3"):
        config = compose(config_name=path.stem, overrides=list(overrides))
    resolved = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict) or any(not isinstance(key, str) for key in resolved):
        raise ValueError(f"Expected a configuration mapping with string keys in {path}")
    return cast(dict[str, Any], resolved)
