"""Configuration and shared non-thinking examples for SFT experiments."""

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TypeAlias, cast

from tool_use_aug.config import PROJECT_ROOT
from tool_use_aug.config import load_config as load_project_config

MODEL_NAME = "Qwen/Qwen3-1.7B-FC"
IGNORE_LABEL = -100
DEFAULT_SFT_CONFIG = PROJECT_ROOT / "configs/sft.yaml"
Row: TypeAlias = dict[str, Any]


def load_config(path: str | Path = DEFAULT_SFT_CONFIG, overrides: Sequence[str] = ()) -> Row:
    """Load SFT settings and require an explicit boolean thinking mode.

    Args:
        path: Hydra YAML configuration.
        overrides: Hydra-style key/value overrides.

    Returns:
        Resolved experiment configuration.

    Raises:
        ValueError: The configuration omits or mis-types ``thinking``.
    """
    config = load_project_config(path, overrides)
    if not isinstance(config.get("thinking"), bool):
        raise ValueError("The SFT protocol requires an explicit boolean thinking setting")
    return config


def config_arguments(parser: argparse.ArgumentParser, default: Path) -> None:
    """Add shared configuration flags to an experiment parser.

    Args:
        parser: CLI parser to update.
        default: Default settings file.
    """
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="Override a Hydra setting")


def make_prompt(messages: list[Row], functions: list[Row]) -> str:
    """Format an example with the pinned BFCL Qwen template in non-thinking mode.

    Args:
        messages: Full visible conversation prefix.
        functions: Available tool definitions.

    Returns:
        Text to feed the model before its next assistant action.
    """
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

    # The pinned formatter reads no handler state, so inference initialization is unnecessary.
    return QwenFCHandler._format_prompt(cast(QwenFCHandler, None), messages, functions) + "<think>\n\n</think>\n\n"


def read_jsonl(path: str | Path) -> list[Row]:
    """Read JSON Lines records.

    Args:
        path: Input file. Blank lines are allowed.

    Returns:
        Decoded records in file order.
    """
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Row]) -> None:
    """Write JSON Lines records, creating parent directories as needed.

    Args:
        path: Output file.
        rows: Records to serialize.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
