"""Validate synthetic BFCL multi-turn datasets for executability, split purity, and zero leakage."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from tool_use_aug.eval.bfcl_cli import configure_data
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.registry import (
    DEV_ENV_NAMES,
    ENV_SPEC_BY_NAME,
    OFFICIAL_BFCL_ENV_NAMES,
    TRAIN_ENV_NAMES,
    V1_ENV_NAMES,
    register_custom_envs,
    verify_env_contracts,
)
from tool_use_aug.train.sft_common import read_jsonl

LOGGER = logging.getLogger(__name__)
MULTI_TURN_CATEGORIES = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)


def normalize_text(text: str) -> str:
    """Normalize text for exact and n-gram overlap checks."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def word_ngrams(text: str, n: int) -> set[str]:
    """Return contiguous word n-grams for decontamination checks."""
    words = normalize_text(text).split()
    return {" ".join(words[idx : idx + n]) for idx in range(len(words) - n + 1)}


def load_official_bfcl_queries(overlap_words: int = 13) -> tuple[set[str], set[str]]:
    """Collect normalized user queries and n-grams from the pinned official BFCL v4 dataset.

    Args:
        overlap_words: Contiguous word span length for n-gram decontamination.

    Returns:
        Tuple of normalized exact queries and contiguous n-grams.
    """
    from bfcl_eval.constants import eval_config

    exact: set[str] = set()
    grams: set[str] = set()
    for path in eval_config.PROMPT_PATH.glob("BFCL_v4_*.json"):
        if path.name == "BFCL_v4_format_sensitivity.json":
            continue
        for row in read_jsonl(path):
            for turn in row.get("question", []):
                if not isinstance(turn, list):
                    continue
                for message in turn:
                    if (
                        isinstance(message, dict)
                        and message.get("role") == "user"
                        and isinstance(message.get("content"), str)
                    ):
                        norm = normalize_text(message["content"])
                        if norm:
                            exact.add(norm)
                            grams.update(word_ngrams(message["content"], overlap_words))
    return exact, grams


def _has_execution_error(result: str) -> bool:
    if result.startswith("Error during execution:"):
        return True
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and "error" in parsed


def validate_dataset(dataset_dir: Path, split: str, overlap_words: int = 13) -> dict[str, Any]:
    """Validate a synthetic BFCL multi-turn dataset directory end-to-end.

    Args:
        dataset_dir: Directory containing ``BFCL_v4_multi_turn_*.json``, ``possible_answer/``,
            and ``multi_turn_func_doc/``.
        split: Expected environment split (``"train"`` or ``"dev"``).
        overlap_words: Contiguous word span length for official BFCL anti-leakage checks.

    Returns:
        Summary dictionary of validated category counts and environment coverage.

    Raises:
        ValueError: Any contract, execution, schema, split-isolation, or leakage check fails.
    """
    from bfcl_eval.constants import eval_config
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils

    verify_env_contracts()
    register_custom_envs()
    allowed_envs = TRAIN_ENV_NAMES if split == "train" else DEV_ENV_NAMES
    official_exact, official_grams = load_official_bfcl_queries(overlap_words)

    for env_name in sorted(allowed_envs & V1_ENV_NAMES):
        doc_path = dataset_dir / "multi_turn_func_doc" / ENV_SPEC_BY_NAME[env_name].doc_filename
        if not doc_path.is_file():
            raise ValueError(f"Missing multi_turn_func_doc file: {doc_path}")

    errors: list[str] = []
    category_counts: dict[str, int] = {}
    env_usage: dict[str, int] = {}
    seen_ids: set[str] = set()
    all_doc_names: dict[str, set[str]] = {}
    for env_name in allowed_envs:
        doc_path = dataset_dir / "multi_turn_func_doc" / ENV_SPEC_BY_NAME[env_name].doc_filename
        if doc_path.is_file():
            all_doc_names[env_name] = {row["name"] for row in read_jsonl(doc_path)}

    for category in MULTI_TURN_CATEGORIES:
        prompt_path = dataset_dir / f"BFCL_v4_{category}.json"
        answer_path = dataset_dir / "possible_answer" / f"BFCL_v4_{category}.json"
        if not prompt_path.is_file():
            continue
        if not answer_path.is_file():
            errors.append(f"Missing possible_answer file for {category}: {answer_path}")
            continue
        prompts = read_jsonl(prompt_path)
        answers = read_jsonl(answer_path)
        if len(prompts) != len(answers):
            errors.append(f"{category}: prompt count ({len(prompts)}) != answer count ({len(answers)})")
            continue
        category_counts[category] = len(prompts)
        long_context = "long_context" in category

        for idx, (entry, answer) in enumerate(zip(prompts, answers, strict=True)):
            case_id = entry.get("id", "")
            expected_prefix = f"{category}_"
            if not case_id.startswith(expected_prefix) or case_id != answer.get("id"):
                errors.append(f"{category}[{idx}]: invalid or mismatched id ({case_id!r} vs {answer.get('id')!r})")
                continue
            if case_id in seen_ids:
                errors.append(f"{case_id}: duplicate case id")
                continue
            seen_ids.add(case_id)

            involved = entry.get("involved_classes", [])
            if not involved:
                errors.append(f"{case_id}: involved_classes is empty")
                continue
            if set(involved) & OFFICIAL_BFCL_ENV_NAMES:
                errors.append(
                    f"{case_id}: leaks official BFCL environment(s): {set(involved) & OFFICIAL_BFCL_ENV_NAMES}"
                )
                continue
            if not set(involved).issubset(allowed_envs):
                errors.append(f"{case_id}: environments {involved} not allowed for split={split!r}")
                continue
            if missing_docs := set(involved) - all_doc_names.keys():
                errors.append(f"{case_id}: missing tool documents for {sorted(missing_docs)}")
                continue
            for env_name in involved:
                env_usage[env_name] = env_usage.get(env_name, 0) + 1

            questions = entry.get("question", [])
            ground_truth = answer.get("ground_truth", [])
            if not questions or len(questions) != len(ground_truth):
                errors.append(
                    f"{case_id}: question turns ({len(questions)}) != ground_truth turns ({len(ground_truth)})"
                )
                continue

            if category == "multi_turn_miss_func":
                missed = entry.get("missed_function", {})
                available_names = set().union(*(all_doc_names[env_name] for env_name in involved))
                if not missed:
                    errors.append(f"{case_id}: multi_turn_miss_func requires non-empty missed_function")
                for turn_key, missed_names in missed.items():
                    turn_idx = int(turn_key)
                    if not missed_names or not set(missed_names).issubset(available_names):
                        errors.append(
                            f"{case_id}: missed_function[{turn_key!r}]={missed_names!r} not in {sorted(involved)}"
                        )
                    if turn_idx <= 0 or turn_idx >= len(questions) or questions[turn_idx] != []:
                        errors.append(f"{case_id}: holdout turn {turn_key} must be an empty user turn []")
                    if ground_truth[turn_idx - 1] != []:
                        errors.append(
                            f"{case_id}: turn before holdout ({turn_idx - 1}) must have empty ground_truth []"
                        )
                    if not ground_truth[turn_idx]:
                        errors.append(f"{case_id}: holdout turn {turn_idx} must have non-empty ground_truth")
                    if not any(
                        any(re.search(rf"\b{re.escape(fn)}\s*\(", call) for fn in missed_names)
                        for call in ground_truth[turn_idx]
                    ):
                        errors.append(
                            f"{case_id}: holdout turn {turn_idx} ground_truth does not invoke missed function(s) {missed_names}"
                        )

            if category == "multi_turn_miss_param" and not any(turn_gt == [] for turn_gt in ground_truth):
                errors.append(f"{case_id}: multi_turn_miss_param requires at least one empty-GT clarification turn")

            # Decontamination check against official BFCL v4 queries.
            for turn_idx, turn in enumerate(questions):
                for message in turn:
                    content = message.get("content", "")
                    norm = normalize_text(content)
                    if norm in official_exact:
                        errors.append(f"{case_id} turn {turn_idx}: exact overlap with official BFCL query")
                    elif word_ngrams(content, overlap_words) & official_grams:
                        errors.append(
                            f"{case_id} turn {turn_idx}: {overlap_words}-gram overlap with official BFCL query"
                        )

            # Clean globals cache before replaying this case.
            validation_model = f"synth_validate_{split}"
            for env_name in involved:
                key = re.sub(r"[-./:]", "_", f"{validation_model}_eval_{case_id}_{env_name}_instance")
                multi_turn_utils.__dict__.pop(key, None)

            initial_config = entry.get("initial_config", {})
            non_empty_turns = 0
            for turn_idx, turn_calls in enumerate(ground_truth):
                if not turn_calls:
                    continue
                non_empty_turns += 1
                exec_results, _ = multi_turn_utils.execute_multi_turn_func_call(
                    func_call_list=turn_calls,
                    initial_config=initial_config,
                    involved_classes=involved,
                    model_name=validation_model,
                    test_entry_id=case_id,
                    long_context=long_context,
                    is_evaL_run=True,
                )
                for call_str, res in zip(turn_calls, exec_results, strict=True):
                    if _has_execution_error(res):
                        errors.append(f"{case_id} turn {turn_idx} call {call_str!r} failed: {res}")
            if non_empty_turns == 0:
                errors.append(f"{case_id}: ground_truth has no executable calls")

            # Clean up cached instances to keep memory bounded.
            for env_name in involved:
                key = re.sub(r"[-./:]", "_", f"{validation_model}_eval_{case_id}_{env_name}_instance")
                multi_turn_utils.__dict__.pop(key, None)

    if not category_counts:
        errors.append(f"No BFCL_v4_multi_turn_*.json files found in {dataset_dir}")

    # Verify BFCL's official loader reads every present category cleanly with external data override.
    if not errors:
        previous_prompt_path = eval_config.PROMPT_PATH
        try:
            configure_data(dataset_dir)
            from bfcl_eval import utils as bfcl_utils

            for category, expected_count in category_counts.items():
                loaded = bfcl_utils.load_dataset_entry(category)
                if len(loaded) != expected_count:
                    errors.append(f"{category}: BFCL loader returned {len(loaded)} entries, expected {expected_count}")
                for entry in loaded:
                    if not entry.get("function"):
                        errors.append(f"{entry['id']}: BFCL loader attached no tool definitions")
        finally:
            configure_data(previous_prompt_path)

    if errors:
        preview = "\n".join(f"  - {item}" for item in errors[:30])
        raise ValueError(f"Dataset validation failed with {len(errors)} error(s):\n{preview}")

    summary = {
        "dataset_dir": str(dataset_dir),
        "split": split,
        "total_cases": sum(category_counts.values()),
        "categories": category_counts,
        "environments": dict(sorted(env_usage.items())),
        "official_bfcl_overlap": 0,
    }
    LOGGER.info("Validation passed: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    """CLI entry point for validating a synthetic BFCL dataset directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, help="Synthetic BFCL dataset directory")
    parser.add_argument("--split", choices=("train", "dev"), required=True, help="Expected held-out split")
    parser.add_argument("--overlap-words", type=int, default=13, help="N-gram window for official BFCL overlap check")
    args = parser.parse_args()
    configure_logging()
    validate_dataset(args.dataset_dir.resolve(), split=args.split, overlap_words=args.overlap_words)


if __name__ == "__main__":
    main()
