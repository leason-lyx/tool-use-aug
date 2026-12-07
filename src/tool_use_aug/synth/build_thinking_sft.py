"""Verify multi-turn runs and package thinking SFT examples aligned with QwenFCHandler."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from tool_use_aug.config import PROJECT_ROOT as ROOT
from tool_use_aug.eval.bfcl_cli import configure_data
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.registry import register_custom_envs
from tool_use_aug.synth.validate_dataset import (
    MULTI_TURN_CATEGORIES,
    load_official_bfcl_queries,
    normalize_text,
    word_ngrams,
)
from tool_use_aug.train.sft_common import (
    IGNORE_LABEL,
    Row,
    config_arguments,
    load_config,
    read_jsonl,
    write_jsonl,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_SYNTH_SFT_CONFIG = ROOT / "configs/sft_multiturn_thinking.yaml"
DEFAULT_MAX_STEP_OUTPUT_TOKENS = 4090
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


@dataclass(frozen=True)
class StepTrace:
    """Normalized single assistant step plus any resulting tool outputs.

    Args:
        reasoning: Assistant's interior thinking text.
        content: Assistant reply text when the step contains no tool calls.
        tool_calls: Ordered tool names and argument objects.
        tool_results: Responses in the same order as the calls.
        finish_reason: Provider finish reason or its inferred student equivalent.
        source_kind: Trace format used for this step.
    """

    reasoning: str
    content: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[str]
    finish_reason: str
    source_kind: str = "teacher"


@dataclass(frozen=True)
class TurnTrace:
    """Normalized single user turn containing one or more model steps.

    Args:
        turn_index: Zero-based turn index in the original trace.
        user_content: Qwen user message for this turn.
        steps: Assistant and tool steps in execution order.
    """

    turn_index: int
    user_content: str
    steps: list[StepTrace]


@dataclass(frozen=True)
class CaseCandidate:
    """Verified rollout candidate for one synthetic BFCL case.

    Args:
        run_name: Run that recorded the trajectory.
        category: BFCL category.
        case_id: Case identifier within the source dataset.
        turns: Normalized turns in execution order.
        functions: Initial tool definitions.
        tool_error_count: Total execution errors.
        total_steps: Total assistant steps.
        total_output_tokens: Total generation tokens reported by BFCL.
        source_kind: Optional source override for the emitted rows.
    """

    run_name: str
    category: str
    case_id: str
    turns: list[TurnTrace]
    functions: list[dict[str, Any]]
    tool_error_count: int
    total_steps: int
    total_output_tokens: int
    source_kind: str | None = None

    @property
    def has_self_correction(self) -> bool:
        """Return whether the trajectory recovers from every error it encountered."""
        if not self.tool_error_count:
            return False
        for turn in self.turns:
            error_counts = [_count_tool_errors(step.tool_results) for step in turn.steps]
            if _count_recovered_error_steps(turn.steps, error_counts) < sum(count > 0 for count in error_counts):
                return False
        return True


def format_qwen_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    """Serialize structured tool calls to QwenFCHandler's exact JSON XML format.

    Args:
        tool_calls: List of dicts with ``name`` and ``arguments`` keys.

    Returns:
        Serialized ``<tool_call>`` blocks matching ``QwenFCHandler._format_prompt``.
    """
    parts: list[str] = []
    for idx, call in enumerate(tool_calls):
        # Match QwenFCHandler._format_prompt's separator condition exactly.
        if idx > 0 and call != tool_calls[0]:
            parts.append("\n")
        args = call["arguments"]
        args_json = args if isinstance(args, str) else json.dumps(args)
        parts.append(f'<tool_call>\n{{"name": "{call["name"]}", "arguments": {args_json}}}\n</tool_call>')
    return "".join(parts)


def _count_tool_errors(results: list[str]) -> int:
    count = 0
    for item in results:
        if item.startswith("Error during execution:"):
            count += 1
            continue
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "error" in parsed:
            count += 1
    return count


def _count_recovered_error_steps(steps: list[StepTrace], error_counts: list[int]) -> int:
    recovered = 0
    has_later_success = False
    for step, errors in zip(reversed(steps), reversed(error_counts), strict=True):
        if errors:
            recovered += has_later_success
        elif step.tool_calls:
            has_later_success = True
    return recovered


def _tool_call_key(call: Row) -> tuple[str, str]:
    return call["name"], json.dumps(call["arguments"], sort_keys=True)


def _parse_teacher_tool_calls(raw_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for item in raw_calls:
        func = item.get("function", item)
        name = str(func["name"])
        raw_args = func.get("arguments", {})
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(args, dict):
            raise ValueError(f"Tool arguments for {name!r} must decode to a JSON object")
        parsed.append({"name": name, "arguments": args})
    return parsed


def _parse_student_tool_calls(content: str) -> list[Row]:
    _, marker, tail = content.rpartition("<")
    trailing_tag = marker + tail.rstrip()
    has_partial_tag = tail.startswith(("tool_", "/tool_")) and (
        TOOL_CALL_OPEN.startswith(trailing_tag) or TOOL_CALL_CLOSE.startswith(trailing_tag)
    )
    if "<tool_call" not in content and "</tool_call" not in content and not has_partial_tag:
        return []
    decoder = json.JSONDecoder()
    remaining = content.strip()
    calls: list[Row] = []
    while remaining:
        if not remaining.startswith(TOOL_CALL_OPEN):
            raise ValueError("malformed_tool_call")
        payload = remaining.removeprefix(TOOL_CALL_OPEN).lstrip()
        try:
            call, end = decoder.raw_decode(payload)
        except json.JSONDecodeError as error:
            raise ValueError("malformed_tool_call") from error
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not isinstance(call.get("arguments"), dict)
        ):
            raise ValueError("malformed_tool_call")
        remaining = payload[end:].lstrip()
        if not remaining.startswith(TOOL_CALL_CLOSE):
            raise ValueError("malformed_tool_call")
        remaining = remaining.removeprefix(TOOL_CALL_CLOSE).lstrip()
        calls.append({"name": call["name"], "arguments": call["arguments"]})
    return calls


def _extract_step(
    events: list[Row], *, require_thinking: bool, allow_unclosed_tool_call_history: bool = False
) -> StepTrace:
    inference_input = next((ev.get("content") for ev in events if ev.get("role") == "inference_input"), None)
    tool_results = [str(ev["content"]) for ev in events if ev.get("role") == "tool"]
    if isinstance(inference_input, dict) and "response" in inference_input:
        choice = inference_input["response"]
        finish_reason = str(choice.get("finish_reason", ""))
        if finish_reason == "length":
            raise ValueError("truncated_length")
        message = choice.get("message") or {}
        tool_calls = _parse_teacher_tool_calls(message.get("tool_calls") or [])
        source_kind = "teacher"
    else:
        message = next((ev for ev in events if ev.get("role") == "assistant"), None)
        if message is None:
            raise ValueError("missing_assistant_event")
        finish_reason = ""
        source_kind = "student"

    reasoning = str(message.get("reasoning_content") or "").strip()
    content = str(message.get("content") or "").strip()
    leaked_think = source_kind == "student" and any(
        tag in content or tag in reasoning for tag in ("<think>", "</think>")
    )
    if require_thinking and not reasoning and not (allow_unclosed_tool_call_history and leaked_think):
        raise ValueError("missing_thinking")
    if source_kind == "student":
        if leaked_think:
            if (
                not allow_unclosed_tool_call_history
                or not content.startswith("<think>")
                or "</think>" in content
                or (call_start := content.find(TOOL_CALL_OPEN)) < 0
            ):
                raise ValueError("unclosed_think")
            # Prior-turn history needs the executed calls, but the unfinished reasoning has no target.
            content = content[call_start:]
            reasoning = ""
        tool_calls = _parse_student_tool_calls(content)
        if leaked_think and not tool_calls:
            raise ValueError("malformed_tool_call")
        finish_reason = "tool_calls" if tool_calls else "stop"

    if len(tool_results) != len(tool_calls):
        raise ValueError("tool_result_count_mismatch")
    if not tool_calls and not content:
        raise ValueError("empty_assistant_content")
    # QwenFCHandler renders parsed tool calls in history without intervening prose.
    return StepTrace(reasoning, "" if tool_calls else content, tool_calls, tool_results, finish_reason, source_kind)


def _state_snapshot(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, list) or not entry:
        return None
    if not all(isinstance(item, dict) and item.get("role") == "state_info" for item in entry):
        return None
    return {str(item["class_name"]): item.get("content") for item in entry}


def extract_turn_traces(
    record: dict[str, Any],
    prompt_entry: dict[str, Any],
    *,
    ground_truth: list[list[str]] | None = None,
    require_thinking: bool,
    max_steps_per_turn: int,
    reject_empty_gt_mutations: bool = True,
    max_step_output_tokens: int = DEFAULT_MAX_STEP_OUTPUT_TOKENS,
    max_tool_errors_per_case: int | None = None,
    max_tool_errors_per_turn: int | None = None,
    require_error_recovery: bool = True,
    per_turn_thinking_filter: bool = False,
) -> tuple[list[TurnTrace], int]:
    """Extract normalized per-turn traces from a teacher or student BFCL result record.

    Args:
        record: Raw JSONL record from ``result/<model>/multi_turn/BFCL_v4_<cat>_result.json``.
        prompt_entry: Dataset entry loaded via ``bfcl_eval.utils.load_dataset_entry``.
        ground_truth: Optional per-turn gold calls used to guard empty-GT turns against mutations.
        require_thinking: Reject steps with missing or empty ``reasoning_content`` unless retained for history.
        max_steps_per_turn: Reject turns exceeding this many assistant steps.
        reject_empty_gt_mutations: Reject trajectories that mutate environment state on empty-GT turns.
        max_step_output_tokens: Reject student steps at or above this output token count.
        max_tool_errors_per_case: Maximum execution errors allowed in a case, if specified.
        max_tool_errors_per_turn: Turn-level cap, defaulting to the case cap.
        require_error_recovery: Require a later successful call in the same turn after each errored step.
        per_turn_thinking_filter: With required thinking, retain valid calls from unclosed student
            thinking for later context with empty reasoning.

    Returns:
        Tuple of ordered ``TurnTrace`` objects and total tool execution error count.

    Raises:
        ValueError: The trace is incomplete, truncated, missing thinking, or malformed.
    """
    from bfcl_eval.constants.default_prompts import DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING

    if "traceback" in record:
        raise ValueError("inference_traceback")
    inference_log = record.get("inference_log") or []
    turn_entries = [item for item in inference_log if isinstance(item, dict) and "begin_of_turn_query" in item]
    state_snapshots = [snap for item in inference_log if (snap := _state_snapshot(item)) is not None]
    questions = prompt_entry.get("question", [])
    holdout_funcs = prompt_entry.get("missed_function", {})
    output_token_counts = record.get("output_token_count") or []
    turn_error_cap = max_tool_errors_per_case if max_tool_errors_per_turn is None else max_tool_errors_per_turn
    if len(turn_entries) != len(questions):
        raise ValueError("turn_count_mismatch")

    available_tool_names: set[str] = {str(func["name"]) for func in prompt_entry.get("function", [])}
    turns: list[TurnTrace] = []
    tool_error_count = 0
    for turn_idx, entry in enumerate(turn_entries):
        if str(turn_idx) in holdout_funcs:
            for func in holdout_funcs[str(turn_idx)]:
                if isinstance(func, dict) and "name" in func:
                    available_tool_names.add(str(func["name"]))
            user_content = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING.format(
                functions=holdout_funcs[str(turn_idx)]
            )
        else:
            begin_msgs = entry.get("begin_of_turn_query") or []
            if not begin_msgs or not isinstance(begin_msgs[0].get("content"), str):
                raise ValueError("missing_user_query")
            user_content = begin_msgs[0]["content"]

        # Reject premature state mutations on clarification/missing-tool turns where GT is empty.
        if (
            reject_empty_gt_mutations
            and ground_truth is not None
            and turn_idx < len(ground_truth)
            and ground_truth[turn_idx] == []
            and len(state_snapshots) > turn_idx + 1
            and state_snapshots[turn_idx + 1] != state_snapshots[turn_idx]
        ):
            raise ValueError("premature_state_mutation")

        step_keys = sorted(
            (key for key in entry if key.startswith("step_") and key[5:].isdigit()),
            key=lambda key: int(key[5:]),
        )
        if not step_keys:
            raise ValueError("empty_turn_steps")
        if len(step_keys) > max_steps_per_turn:
            raise ValueError("too_many_steps")

        steps: list[StepTrace] = []
        error_counts: list[int] = []
        turn_tokens = output_token_counts[turn_idx] if turn_idx < len(output_token_counts) else []
        if not isinstance(turn_tokens, list):
            turn_tokens = [turn_tokens]
        for step_key in step_keys:
            step = _extract_step(
                entry[step_key],
                require_thinking=require_thinking,
                allow_unclosed_tool_call_history=require_thinking and per_turn_thinking_filter,
            )
            step_idx = int(step_key[5:])
            if (
                step.source_kind == "student"
                and step_idx < len(turn_tokens)
                and int(turn_tokens[step_idx]) >= max_step_output_tokens
            ):
                raise ValueError("truncated_length")
            if (available_tool_names or step.source_kind == "student") and any(
                call["name"] not in available_tool_names for call in step.tool_calls
            ):
                raise ValueError("unavailable_tool_call")
            if step.tool_calls and steps:
                previous = steps[-1]
                if error_counts[-1] and {_tool_call_key(call) for call in previous.tool_calls}.intersection(
                    _tool_call_key(call) for call in step.tool_calls
                ):
                    raise ValueError("repeated_failed_call")
                if previous.tool_calls == step.tool_calls and previous.tool_results == step.tool_results:
                    raise ValueError("repeated_no_progress_batch")
            error_counts.append(_count_tool_errors(step.tool_results))
            steps.append(step)
        if steps[-1].tool_calls:
            raise ValueError("turn_ended_without_final_reply")
        turn_errors = sum(error_counts)
        if turn_error_cap is not None and turn_errors > turn_error_cap:
            raise ValueError("excessive_turn_tool_errors")
        if require_error_recovery and _count_recovered_error_steps(steps, error_counts) < sum(
            count > 0 for count in error_counts
        ):
            raise ValueError("unrecovered_tool_error")
        tool_error_count += turn_errors
        turns.append(TurnTrace(turn_index=turn_idx, user_content=user_content, steps=steps))

    if max_tool_errors_per_case is not None and tool_error_count > max_tool_errors_per_case:
        raise ValueError("excessive_tool_errors")
    return turns, tool_error_count


def build_turn_sft_rows(
    candidate: CaseCandidate,
    tokenizer: Any,
    *,
    max_length: int,
    mask_error_steps: bool = False,
    think_weight: float | None = None,
    require_clean_thinking_per_turn: bool = False,
    filter_stats: Counter[str] | None = None,
) -> tuple[list[Row], int]:
    """Convert one verified multi-turn trajectory into per-turn QwenFCHandler thinking SFT rows.

    Each row covers one user turn ``T`` with:
    - Exact ``QwenFCHandler._format_prompt`` prefix (prior turns without ``<think>``, plus turn ``T`` user query);
    - Assistant-only loss across every step of turn ``T`` with ``<think>`` preserved across steps in turn ``T``.

    Args:
        candidate: Verified trajectory candidate.
        tokenizer: Student tokenizer (e.g., Qwen3-1.7B).
        max_length: Maximum allowed token length per SFT example.
        mask_error_steps: Keep failed calls in context while excluding their targets from loss.
        think_weight: Optional per-row weight for interior thinking tokens.
        require_clean_thinking_per_turn: Emit a turn only if every step has reasoning.
        filter_stats: Optional counter that receives the number of turns dropped for incomplete thinking.

    Returns:
        Tuple of tokenized SFT rows and count of dropped overlength turns.
    """
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

    rows: list[Row] = []
    overlength = 0
    history_messages: list[dict[str, Any]] = []

    for turn in candidate.turns:
        user_msg = {"role": "user", "content": turn.user_content}
        turn_messages: list[dict[str, Any]] = []
        error_counts = [_count_tool_errors(step.tool_results) for step in turn.steps]
        error_steps_masked = 0

        prefix_0 = QwenFCHandler._format_prompt(
            cast(QwenFCHandler, None), [*history_messages, user_msg], candidate.functions
        )
        prefix_0_ids = tokenizer.encode(prefix_0, add_special_tokens=False)
        input_ids: list[int] = list(prefix_0_ids)
        labels: list[int] = [IGNORE_LABEL] * len(prefix_0_ids)
        think_mask: list[int] = [0] * len(prefix_0_ids)
        rendered_so_far = prefix_0

        for step_idx, step in enumerate(turn.steps):
            # Invariant: every assistant step sees the exact QwenFCHandler evaluation prefix.
            expected_prefix = QwenFCHandler._format_prompt(
                cast(QwenFCHandler, None), [*history_messages, user_msg, *turn_messages], candidate.functions
            )
            if rendered_so_far != expected_prefix:
                raise AssertionError(
                    f"Template mismatch for {candidate.case_id} turn {turn.turn_index} step {step_idx}"
                )

            body = format_qwen_tool_calls(step.tool_calls) if step.tool_calls else step.content
            target_text = f"{body}<|im_end|>"
            open_text = "<think>\n"
            think_prefix = ""
            # A non-final assistant without reasoning has no think block in QwenFCHandler's history.
            if step.reasoning or step_idx == len(turn.steps) - 1:
                think_prefix = f"{open_text}{step.reasoning}\n"
                target_text = f"{think_prefix}</think>\n\n{target_text}"
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)
            step_think_mask = [0] * len(target_ids)
            input_ids.extend(target_ids)
            if mask_error_steps and error_counts[step_idx]:
                error_steps_masked += 1
                labels.extend([IGNORE_LABEL] * len(target_ids))
            else:
                labels.extend(target_ids)
                if think_prefix:
                    open_ids = tokenizer.encode(open_text, add_special_tokens=False)
                    think_prefix_ids = tokenizer.encode(think_prefix, add_special_tokens=False)
                    # Match token prefixes so the reasoning weight leaves the tags at full weight.
                    start_pos = _common_prefix_length(open_ids, target_ids)
                    end_pos = _common_prefix_length(think_prefix_ids, target_ids, start_pos)
                    step_think_mask[start_pos:end_pos] = [1] * (end_pos - start_pos)
            think_mask.extend(step_think_mask)
            rendered_so_far += target_text

            if step.tool_calls:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": step.tool_calls,
                    "reasoning_content": step.reasoning,
                }
            else:
                assistant_msg = {
                    "role": "assistant",
                    "content": step.content,
                    "reasoning_content": step.reasoning,
                }
            turn_messages.append(assistant_msg)

            for res in step.tool_results:
                turn_messages.append({"role": "tool", "content": res})
            if step_idx + 1 < len(turn.steps):
                sep = "\n"
                if step.tool_results:
                    sep += (
                        "<|im_start|>user"
                        + "".join(f"\n<tool_response>\n{res}\n</tool_response>" for res in step.tool_results)
                        + "<|im_end|>\n"
                    )
                sep += "<|im_start|>assistant\n"
                sep_ids = tokenizer.encode(sep, add_special_tokens=False)
                input_ids.extend(sep_ids)
                labels.extend([IGNORE_LABEL] * len(sep_ids))
                think_mask.extend([0] * len(sep_ids))
                rendered_so_far += sep

        history_messages.extend([user_msg, *turn_messages])

        if require_clean_thinking_per_turn and not all(step.reasoning for step in turn.steps):
            if filter_stats is not None:
                filter_stats["dropped_unclosed_thinking_turns"] += 1
            continue
        if len(input_ids) > max_length:
            overlength += 1
            continue

        row: Row = {
            "source_run": candidate.run_name,
            "category": candidate.category,
            "case_id": candidate.case_id,
            "turn_index": turn.turn_index,
            "num_steps": len(turn.steps),
            "has_tool_call": any(bool(step.tool_calls) for step in turn.steps),
            "tool_error_count": candidate.tool_error_count,
            "input_ids": input_ids,
            "labels": labels,
            "think_mask": think_mask,
            "has_self_correction": bool(_count_recovered_error_steps(turn.steps, error_counts)),
            "turn_tool_errors": sum(error_counts),
            "error_steps_masked": error_steps_masked,
            "source_kind": candidate.source_kind
            or ("student" if all(step.source_kind == "student" for step in turn.steps) else "teacher"),
        }
        if think_weight is not None:
            row["think_weight"] = think_weight
        rows.append(row)

    return rows, overlength


def _common_prefix_length(left: list[int], right: list[int], start: int = 0) -> int:
    end = start
    while end < min(len(left), len(right)) and left[end] == right[end]:
        end += 1
    return end


def _load_split_dataset(dataset_dir: Path) -> dict[str, dict[str, tuple[dict[str, Any], list[list[str]]]]]:
    from bfcl_eval import utils as bfcl_utils
    from bfcl_eval.constants import eval_config

    register_custom_envs()
    previous_prompt_path = eval_config.PROMPT_PATH
    loaded: dict[str, dict[str, tuple[dict[str, Any], list[list[str]]]]] = {}
    try:
        configure_data(dataset_dir)
        for category in MULTI_TURN_CATEGORIES:
            prompt_path = dataset_dir / f"BFCL_v4_{category}.json"
            if not prompt_path.is_file():
                continue
            prompts = bfcl_utils.load_dataset_entry(category, include_language_specific_hint=True)
            answers = bfcl_utils.load_ground_truth_entry(category)
            loaded[category] = {
                entry["id"]: (entry, answer["ground_truth"]) for entry, answer in zip(prompts, answers, strict=True)
            }
    finally:
        configure_data(previous_prompt_path)
    return loaded


def _collect_run_candidates(
    run_dirs: list[Path],
    dataset_dir: Path,
    *,
    official_exact: set[str],
    official_grams: set[str],
    overlap_words: int,
    require_thinking: bool,
    enforce_irrelevance: bool,
    max_steps_per_turn: int,
    max_tool_errors_per_case: int,
    max_trajectories_per_case: int,
    source_kind: str | None = None,
    max_tool_errors_per_turn: int | None = None,
    require_error_recovery: bool = True,
    include_self_correction_variant: bool = False,
    only_self_correction: bool = False,
    max_step_output_tokens: int = DEFAULT_MAX_STEP_OUTPUT_TOKENS,
    per_turn_thinking_filter: bool = False,
) -> tuple[list[CaseCandidate], Counter[str]]:
    dataset_by_cat = _load_split_dataset(dataset_dir)
    stats: Counter[str] = Counter()
    by_case: dict[tuple[str, str], list[CaseCandidate]] = {}

    for run_dir in run_dirs:
        resolved_cfg = json.loads((run_dir / "config.resolved.json").read_text())
        model_name = str(resolved_cfg["model"]["bfcl_name"])
        model_dir = model_name.replace("/", "_")

        error_report_path = run_dir / "score" / "inference_errors.json"
        error_keys: set[tuple[str, str]] = set()
        if error_report_path.is_file():
            error_report = json.loads(error_report_path.read_text())
            for err_item in error_report.get("cases", []):
                if isinstance(err_item, dict) and err_item.get("id") and err_item.get("category"):
                    error_keys.add((str(err_item["category"]), str(err_item["id"])))

        for category, cases_map in dataset_by_cat.items():
            result_path = run_dir / "result" / model_dir / "multi_turn" / f"BFCL_v4_{category}_result.json"
            score_path = run_dir / "score" / model_dir / "multi_turn" / f"BFCL_v4_{category}_score.json"
            if not result_path.is_file() or not score_path.is_file():
                LOGGER.warning("Skipping missing %s artifacts in %s", category, run_dir)
                continue

            score_rows = read_jsonl(score_path)
            failed_ids = {str(row["id"]) for row in score_rows[1:] if "id" in row}

            for record in read_jsonl(result_path):
                case_id = str(record.get("id", ""))
                if case_id not in cases_map:
                    stats["unknown_case_id"] += 1
                    continue
                stats["seen_rollouts"] += 1
                if (category, case_id) in error_keys:
                    stats["rejected:inference_error"] += 1
                    continue
                if case_id in failed_ids:
                    stats["rejected:bfcl_failed"] += 1
                    continue

                prompt_entry, ground_truth = cases_map[case_id]

                # Decontamination guard at packaging time.
                contaminated = False
                for turn in prompt_entry.get("question", []):
                    for msg in turn:
                        content = msg.get("content", "")
                        if normalize_text(content) in official_exact or (
                            word_ngrams(content, overlap_words) & official_grams
                        ):
                            contaminated = True
                            break
                if contaminated:
                    stats["rejected:bfcl_overlap"] += 1
                    continue

                try:
                    turns, tool_error_count = extract_turn_traces(
                        record,
                        prompt_entry,
                        ground_truth=ground_truth,
                        require_thinking=require_thinking,
                        max_steps_per_turn=max_steps_per_turn,
                        max_step_output_tokens=max_step_output_tokens,
                        max_tool_errors_per_case=max_tool_errors_per_case,
                        max_tool_errors_per_turn=max_tool_errors_per_turn,
                        require_error_recovery=require_error_recovery,
                        per_turn_thinking_filter=per_turn_thinking_filter,
                    )
                except (KeyError, ValueError) as error:
                    stats[f"rejected:{error}"] += 1
                    continue

                if enforce_irrelevance and any(
                    not gt_turn and any(step.tool_calls for step in turn.steps)
                    for gt_turn, turn in zip(ground_truth, turns, strict=False)
                ):
                    stats["rejected:irrelevance_tool_call"] += 1
                    continue

                out_tokens = sum(
                    int(val)
                    for turn_counts in record.get("output_token_count") or []
                    for val in (turn_counts if isinstance(turn_counts, list) else [turn_counts])
                )
                candidate = CaseCandidate(
                    run_name=run_dir.name,
                    category=category,
                    case_id=case_id,
                    turns=turns,
                    functions=list(prompt_entry["function"]),
                    tool_error_count=tool_error_count,
                    total_steps=sum(len(turn.steps) for turn in turns),
                    total_output_tokens=out_tokens,
                    source_kind=source_kind,
                )
                if only_self_correction and not candidate.has_self_correction:
                    stats["rejected:not_self_correction"] += 1
                    continue
                by_case.setdefault((category, case_id), []).append(candidate)
                stats["accepted_rollouts"] += 1

    selected: list[CaseCandidate] = []
    for key in sorted(by_case):
        selected.extend(
            _select_case_candidates(by_case[key], max_trajectories_per_case, include_self_correction_variant)
        )
    return selected, stats


def _select_case_candidates(
    candidates: list[CaseCandidate],
    limit: int,
    include_self_correction_variant: bool,
) -> list[CaseCandidate]:
    ranked = sorted(candidates, key=lambda item: (item.tool_error_count, item.total_steps, item.total_output_tokens))
    seen: set[tuple[tuple[tuple[str, str], ...], ...]] = set()
    unique: list[CaseCandidate] = []
    for candidate in ranked:
        signature = tuple(
            tuple(_tool_call_key(call) for step in turn.steps for call in step.tool_calls) for turn in candidate.turns
        )
        if signature not in seen:
            seen.add(signature)
            unique.append(candidate)

    if include_self_correction_variant and limit >= 2 and unique and unique[0].tool_error_count == 0:
        for index, candidate in enumerate(unique[1:], start=1):
            if candidate.has_self_correction:
                unique.insert(1, unique.pop(index))
                break
    return unique[:limit]


def _split_sources(cfg: Row, prefix: str) -> list[Row]:
    sources = cfg.get(f"{prefix}_sources")
    if sources is None:
        sources = [{"runs": cfg[f"{prefix}_runs"], "dataset_dir": cfg[f"{prefix}_dataset_dir"]}]
    return [cfg | source for source in sources]


def _prepare_source(
    source: Row,
    tokenizer: Any,
    *,
    official_exact: set[str],
    official_grams: set[str],
    overlap_words: int,
) -> tuple[list[Row], Row, Counter[str]]:
    run_dirs = [ROOT / path for path in source["runs"]]
    dataset_dir = (ROOT / source["dataset_dir"]).resolve()
    source_kind = source.get("source_kind")
    if source_kind is not None and source_kind not in ("teacher", "student"):
        raise ValueError(f"Unknown source_kind {source_kind!r} for {dataset_dir}")
    turn_cap = source.get("max_tool_errors_per_turn")
    think_weight = source.get("think_weight")
    require_thinking = bool(source.get("require_thinking", True))
    per_turn_thinking_filter = require_thinking and bool(source.get("per_turn_thinking_filter", False))
    candidates, stats = _collect_run_candidates(
        run_dirs,
        dataset_dir,
        official_exact=official_exact,
        official_grams=official_grams,
        overlap_words=overlap_words,
        require_thinking=require_thinking,
        enforce_irrelevance=bool(source.get("enforce_irrelevance", True)),
        max_steps_per_turn=int(source.get("max_steps_per_turn", 12)),
        max_tool_errors_per_case=int(source.get("max_tool_errors_per_case", 2)),
        max_trajectories_per_case=int(source.get("max_trajectories_per_case", 1)),
        source_kind=source_kind,
        max_tool_errors_per_turn=int(turn_cap) if turn_cap is not None else None,
        require_error_recovery=bool(source.get("require_error_recovery", True)),
        include_self_correction_variant=bool(source.get("include_self_correction_variant", False)),
        only_self_correction=bool(source.get("only_self_correction", False)),
        max_step_output_tokens=int(source.get("max_step_output_tokens", DEFAULT_MAX_STEP_OUTPUT_TOKENS)),
        per_turn_thinking_filter=per_turn_thinking_filter,
    )
    rows: list[Row] = []
    stats["dropped_overlength_turns"] = 0
    if per_turn_thinking_filter:
        stats["dropped_unclosed_thinking_turns"] = 0
    for candidate in candidates:
        turn_rows, dropped = build_turn_sft_rows(
            candidate,
            tokenizer,
            max_length=int(source["max_length"]),
            mask_error_steps=bool(source.get("mask_error_steps", False)),
            think_weight=float(think_weight) if think_weight is not None else None,
            require_clean_thinking_per_turn=per_turn_thinking_filter,
            filter_stats=stats,
        )
        rows.extend(turn_rows)
        stats["dropped_overlength_turns"] += dropped
    discarded = {
        reason: count
        for reason, count in stats.items()
        if count and reason not in ("seen_rollouts", "accepted_rollouts")
    }
    if discarded:
        LOGGER.warning("Skipped rollouts or turns for %s in %s: %s", dataset_dir, run_dirs, discarded)
    report = {
        "runs": [str(path) for path in run_dirs],
        "dataset_dir": str(dataset_dir),
        "selected_trajectories": len(candidates),
        "self_correction_trajectories": sum(candidate.has_self_correction for candidate in candidates),
        "self_correction_turns": sum(row["has_self_correction"] for row in rows),
        "masked_error_steps": sum(row["error_steps_masked"] for row in rows),
        "turn_examples": len(rows),
        "filter_stats": dict(stats),
    }
    if source_kind is not None:
        report["source_kind"] = source_kind
    if think_weight is not None:
        report["think_weight"] = float(think_weight)
    return rows, report, stats


def main() -> None:
    """Filter trajectories and emit Qwen3 thinking multi-turn SFT datasets.

    Raises:
        ValueError: The configuration disables thinking or specifies an unknown source kind.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    config_arguments(parser, DEFAULT_SYNTH_SFT_CONFIG)
    args = parser.parse_intermixed_args()
    configure_logging()
    cfg = load_config(args.config, args.overrides)
    if cfg["thinking"] is not True:
        raise ValueError("build_thinking_sft requires thinking=true")

    from transformers import AutoTokenizer

    overlap_words = int(cfg.get("overlap_ngram_words", 13))
    official_exact, official_grams = load_official_bfcl_queries(overlap_words)
    tokenizer = AutoTokenizer.from_pretrained(str((ROOT / cfg["model_path"]).resolve()), local_files_only=True)
    rng = random.Random(int(cfg["seed"]))

    output_dir = (ROOT / cfg["prepared_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_splits: dict[str, Any] = {}
    sha256_map: dict[str, str] = {}

    for split_name, prefix in (("train", "train"), ("validation", "dev")):
        rows: list[Row] = []
        sources: list[Row] = []
        stats: Counter[str] = Counter({"dropped_overlength_turns": 0})
        for source in _split_sources(cfg, prefix):
            source_rows, source_report, source_stats = _prepare_source(
                source,
                tokenizer,
                official_exact=official_exact,
                official_grams=official_grams,
                overlap_words=overlap_words,
            )
            rows.extend(source_rows)
            sources.append(source_report)
            stats.update(source_stats)
        rng.shuffle(rows)
        out_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(out_path, rows)
        sha256_map[split_name] = hashlib.sha256(out_path.read_bytes()).hexdigest()
        report_splits[split_name] = {
            "runs": [run for source in sources for run in source["runs"]],
            "sources": sources,
            "selected_trajectories": sum(source["selected_trajectories"] for source in sources),
            "self_correction_trajectories": sum(source["self_correction_trajectories"] for source in sources),
            "self_correction_turns": sum(source["self_correction_turns"] for source in sources),
            "masked_error_steps": sum(source["masked_error_steps"] for source in sources),
            "turn_examples": len(rows),
            "categories": dict(Counter(row["category"] for row in rows)),
            "with_tool_call": sum(1 for row in rows if row["has_tool_call"]),
            "without_tool_call": sum(1 for row in rows if not row["has_tool_call"]),
            "total_tokens": sum(len(row["input_ids"]) for row in rows),
            "assistant_loss_tokens": sum(sum(1 for label in row["labels"] if label != IGNORE_LABEL) for row in rows),
            "max_example_tokens": max((len(row["input_ids"]) for row in rows), default=0),
            "filter_stats": dict(stats),
        }
        if len(sources) == 1:
            report_splits[split_name]["dataset_dir"] = sources[0]["dataset_dir"]

    report = {
        "config": cfg,
        "splits": report_splits,
        "sha256": sha256_map,
    }
    (output_dir / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("Prepared thinking multi-turn SFT dataset in %s", output_dir)
    LOGGER.info("Summary: %s", json.dumps(report_splits, indent=2))


if __name__ == "__main__":
    main()
