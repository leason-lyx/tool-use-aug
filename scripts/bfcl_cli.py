"""Run the pinned BFCL CLI with an optional external BFCL v4 data directory."""

import os
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace


BFCL_JSON_PATTERN = r"\[\s*{.*?}\s*(?:,\s*{.*?}\s*)*\]"
BOUNDED_JSON_PATTERN = r"\[\s*{.*?}\s*\]"


def configure_json_parser():
    from bfcl_eval.model_handler.parser import json_parser

    def search(pattern, string, flags=0):
        # The lazy wildcard already spans comma-separated objects. The repeated
        # group is redundant, but introduces exponential backtracking when the
        # array is truncated. Removing it preserves the leftmost match/span.
        if pattern == BFCL_JSON_PATTERN:
            pattern = BOUNDED_JSON_PATTERN
        return re.search(pattern, string, flags)

    # Local proxy: do not mutate Python's shared re module or other BFCL parsers.
    json_parser.re = SimpleNamespace(**{**vars(re), 'search': search})


def configure_data(directory: Path | None) -> Path:
    from bfcl_eval.constants import eval_config

    if directory is not None:
        # BFCL 2026.3.23 has no data-directory flag. Set these before the CLI
        # imports them so generation and scoring read the same dataset.
        eval_config.PROMPT_PATH = directory
        eval_config.POSSIBLE_ANSWER_PATH = directory / "possible_answer"
        eval_config.MULTI_TURN_FUNC_DOC_PATH = directory / "multi_turn_func_doc"
        eval_config.MEMORY_PREREQ_CONVERSATION_PATH = directory / "memory_prereq_conversation"
        eval_config.FORMAT_SENSITIVITY_IDS_PATH = directory / f"{eval_config.VERSION_PREFIX}_format_sensitivity.json"
    return eval_config.PROMPT_PATH


def configure_score_summary() -> None:
    from bfcl_eval.eval_checker import eval_runner_helper

    def sample_stdev(values):
        # BFCL 2026.3.23 calls stdev even for a one-case run. Keep the
        # standard deviation undefined and let its official CSV writer finish.
        return float("nan") if len(values) == 1 else statistics.stdev(values)

    eval_runner_helper.statistics = SimpleNamespace(**{**vars(statistics), 'stdev': sample_stdev})

    category_score = eval_runner_helper.get_category_score
    weighted_accuracy = eval_runner_helper.calculate_weighted_accuracy
    unavailable = {"accuracy": 0, "total_count": 0, "display_accuracy": "N/A"}

    def category_score_or_na(scores, category):
        try:
            return category_score(scores, category)
        except FileNotFoundError:
            # The CSV also counts unscored categories. An external dataset
            # can contain only the categories the user requested.
            return unavailable.copy()

    def weighted_accuracy_or_na(scores, display_na_if_category_missing=True):
        if not any(score["total_count"] for score in scores):
            return unavailable.copy()
        return weighted_accuracy(scores, display_na_if_category_missing)

    eval_runner_helper.get_category_score = category_score_or_na
    eval_runner_helper.calculate_weighted_accuracy = weighted_accuracy_or_na


if __name__ == "__main__":
    if debug_seconds := os.environ.get('BFCL_DEBUG_STACK_SECONDS'):
        import faulthandler
        faulthandler.dump_traceback_later(int(debug_seconds), repeat=True)
    directory = os.environ.get("LOCAL_BFCL_DATA_DIR")
    configure_data(Path(directory) if directory else None)
    if sys.argv[1:2] == ["evaluate"]:
        configure_score_summary()
        configure_json_parser()

    from bfcl_eval.__main__ import cli

    cli()
