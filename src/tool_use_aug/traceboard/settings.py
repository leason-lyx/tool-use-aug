"""Load the local dashboard's server and index paths."""

from typing import Any

from tool_use_aug.config import PROJECT_ROOT, load_config


def settings() -> dict[str, Any]:
    """Read the dashboard's defaults.

    Returns:
        Paths relative to the repository and local bind settings.
    """
    return load_config(PROJECT_ROOT / "configs/traceboard.yaml")
