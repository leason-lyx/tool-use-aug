"""Configure logging for command-line entry points."""

import logging

from rich.logging import RichHandler


def configure_logging() -> None:
    """Send application logs to the terminal through Rich."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(show_path=False, markup=False)],
    )
