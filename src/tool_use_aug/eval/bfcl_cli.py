"""Run the pinned BFCL CLI with an optional external BFCL v4 data directory."""

import logging
import os
import re
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tool_use_aug.logging import configure_logging

LOGGER = logging.getLogger(__name__)


BFCL_JSON_PATTERN = r"\[\s*{.*?}\s*(?:,\s*{.*?}\s*)*\]"
BOUNDED_JSON_PATTERN = r"\[\s*{.*?}\s*\]"


def configure_json_parser() -> None:
    """Install the bounded regex for BFCL's JSON function call parser."""
    from bfcl_eval.model_handler.parser import json_parser

    def search(pattern: str, string: str, flags: int = 0) -> re.Match[str] | None:
        # The lazy wildcard already spans comma-separated objects. The repeated
        # group is redundant, but introduces exponential backtracking when the
        # array is truncated. Removing it preserves the leftmost match/span.
        if pattern == BFCL_JSON_PATTERN:
            pattern = BOUNDED_JSON_PATTERN
        return re.search(pattern, string, flags)

    # Local proxy: do not mutate Python's shared re module or other BFCL parsers.
    vars(json_parser)["re"] = SimpleNamespace(**{**vars(re), "search": search})


def configure_data(directory: Path | None) -> Path:
    """Set BFCL's dataset paths before importing its evaluator.

    Args:
        directory: Optional directory of BFCL v4 data files.

    Returns:
        Effective data directory.
    """
    from bfcl_eval.constants import eval_config

    if directory is not None:
        # BFCL 2026.3.23 has no data-directory flag. Update eval_config and any
        # already-imported bfcl_eval modules that copied these constants via star-import.
        overrides = {
            "PROMPT_PATH": directory,
            "POSSIBLE_ANSWER_PATH": directory / "possible_answer",
            "MULTI_TURN_FUNC_DOC_PATH": directory / "multi_turn_func_doc",
            "MEMORY_PREREQ_CONVERSATION_PATH": directory / "memory_prereq_conversation",
            "FORMAT_SENSITIVITY_IDS_PATH": directory / f"{eval_config.VERSION_PREFIX}_format_sensitivity.json",
        }
        for attr, value in overrides.items():
            setattr(eval_config, attr, value)
        for name, module in list(sys.modules.items()):
            if not name.startswith("bfcl_eval") or module is None:
                continue
            for attr, value in overrides.items():
                if hasattr(module, attr):
                    setattr(module, attr, value)
    return eval_config.PROMPT_PATH


def configure_score_summary() -> None:
    """Handle missing categories and one-case samples in official CSV output."""
    from bfcl_eval.eval_checker import eval_runner_helper

    def sample_stdev(values: Sequence[float]) -> float:
        # BFCL 2026.3.23 calls stdev even for a one-case run. Keep the
        # standard deviation undefined and let its official CSV writer finish.
        return float("nan") if len(values) == 1 else statistics.stdev(values)

    vars(eval_runner_helper)["statistics"] = SimpleNamespace(**{**vars(statistics), "stdev": sample_stdev})

    category_score = eval_runner_helper.get_category_score
    weighted_accuracy = eval_runner_helper.calculate_weighted_accuracy
    unavailable = {"accuracy": 0, "total_count": 0, "display_accuracy": "N/A"}

    def category_score_or_na(scores: Any, category: str) -> dict[str, Any]:
        try:
            return category_score(scores, category)
        except FileNotFoundError as error:
            # The CSV also counts unscored categories. An external dataset
            # can contain only the categories the user requested.
            LOGGER.warning("No BFCL data for category %s: %s", category, error)
            return unavailable.copy()

    def weighted_accuracy_or_na(
        scores: Sequence[dict[str, Any]], display_na_if_category_missing: bool = True
    ) -> dict[str, Any]:
        if not any(score["total_count"] for score in scores):
            return unavailable.copy()
        return weighted_accuracy(scores, display_na_if_category_missing)

    vars(eval_runner_helper)["get_category_score"] = category_score_or_na
    vars(eval_runner_helper)["calculate_weighted_accuracy"] = weighted_accuracy_or_na


def main() -> None:
    """Run the official BFCL CLI with local compatibility patches."""
    configure_logging()
    if debug_seconds := os.environ.get("BFCL_DEBUG_STACK_SECONDS"):
        import faulthandler

        faulthandler.dump_traceback_later(int(debug_seconds), repeat=True)
    # Configure external data paths before importing any module that star-imports eval_config.
    directory = os.environ.get("LOCAL_BFCL_DATA_DIR")
    configure_data(Path(directory) if directory else None)

    from tool_use_aug.eval.local_chat import register_local_models
    from tool_use_aug.synth.registry import register_custom_envs

    register_local_models()
    register_custom_envs()
    if sys.argv[1:2] == ["evaluate"]:
        configure_score_summary()
        configure_json_parser()

    from bfcl_eval.__main__ import cli

    cli()


if __name__ == "__main__":
    main()
