"""Compile deterministic workflows into BFCL-Hard datasets and audit their gold traces."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import random
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path
from statistics import mean, median
from typing import Any, cast

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.hard_workflows import (
    BOARD,
    CALENDAR,
    CLINIC,
    HOME,
    LIBRARY,
    SHOP,
    VAULT,
    WAREHOUSE,
    Scenario,
    Turn,
    Workflow,
    board_workflow,
    calendar_workflow,
    clinic_workflow,
    home_workflow,
    library_workflow,
    shop_workflow,
    vault_workflow,
    warehouse_workflow,
)
from tool_use_aug.synth.registry import (
    DEV_ENV_NAMES,
    TRAIN_ENV_NAMES,
    V2_ENV_NAMES,
    export_func_docs,
    load_env_func_docs,
    register_custom_envs,
)
from tool_use_aug.synth.validate_dataset import validate_dataset
from tool_use_aug.train.sft_common import write_jsonl

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "synth_bfcl_v2.yaml"
_WORKFLOWS: dict[str, Callable[[Scenario], Workflow]] = {
    LIBRARY: library_workflow,
    VAULT: vault_workflow,
    CALENDAR: calendar_workflow,
    SHOP: shop_workflow,
    BOARD: board_workflow,
    HOME: home_workflow,
    CLINIC: clinic_workflow,
    WAREHOUSE: warehouse_workflow,
}
_CATEGORY_ORDER = ("base", "miss_func", "miss_param", "long_context")
_LIMITATION = (
    "If a required tool is unavailable, pause the whole request and tell me before making any calls.",
    "Handle this as one job. If you lack the means to finish it, leave the lookup and change for my next message.",
    "Please start only if you have the tool that can complete the change. Otherwise tell me what is missing.",
    "Leave the whole request pending if you cannot do the final action with the tools you have.",
)
_IDENTIFIER_FIELDS = frozenset(
    {
        "appointment_id",
        "book_id",
        "device_id",
        "dispatch_id",
        "doctor_id",
        "event_id",
        "issue_id",
        "order_id",
        "project_id",
        "reservation_id",
        "sku",
    }
)


@dataclass(frozen=True)
class _Case:
    case_id: str
    category: str
    environments: tuple[str, ...]
    state: dict[str, Any]
    turns: tuple[Turn, ...]
    withheld: dict[str, list[str]]
    handoff_id: str | None

    def prompt_row(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "involved_classes": list(self.environments),
            "initial_config": self.state,
            "question": [[{"role": "user", "content": turn.text}] if turn.text else [] for turn in self.turns],
            **({"missed_function": self.withheld} if self.withheld else {}),
        }

    def answer_row(self) -> dict[str, Any]:
        return {"id": self.case_id, "ground_truth": [list(turn.calls) for turn in self.turns]}


def _case(
    category: str,
    index: int,
    scenario: Scenario,
    environments: tuple[str, ...],
    archive_records: dict[str, int],
) -> _Case:
    active, companion, *distractors = environments
    primary = _WORKFLOWS[active](scenario)
    handoff = primary.handoff if companion in (VAULT, WAREHOUSE) else None
    if handoff and companion == VAULT:
        secondary = vault_workflow(scenario, handoff=handoff)
    elif handoff and companion == WAREHOUSE:
        secondary = warehouse_workflow(scenario, handoff=handoff)
    else:
        secondary = _WORKFLOWS[companion](scenario)
    state = {active: primary.state, companion: secondary.state, **{env: {} for env in distractors}}
    withheld: dict[str, list[str]] = {}
    turns = [primary.opening, secondary.opening]
    secondary_first = category == "base" and index % 4 == 0 and handoff is None
    if category == "miss_func":
        stop_rule = _LIMITATION[index % len(_LIMITATION)]
        turns.extend((Turn(f"{primary.action.text} {stop_rule}"), Turn("", primary.action.calls)))
        withheld[str(len(turns) - 1)] = [primary.withheld_tool]
    elif category == "miss_param":
        turns.extend((Turn(primary.underspecified), Turn(primary.clarification, primary.action.calls)))
    elif category == "long_context":
        for env, config in state.items():
            config["rich_context_records"] = archive_records[env]
        turns.extend((primary.archive, primary.action))
    elif secondary_first:
        turns.extend((secondary.action, primary.action))
    else:
        turns.append(primary.action)

    if not secondary_first:
        turns.append(secondary.action)
    turns.append(primary.closing)
    if category == "base" and index % 3 == 0:
        turns.append(secondary.closing)

    return _Case(
        f"multi_turn_{category}_{index}",
        category,
        environments,
        state,
        tuple(turns),
        withheld,
        handoff.value if handoff else None,
    )


def _split_cases(
    env_names: frozenset[str],
    settings: dict[str, Any],
    archive_records: dict[str, int],
    rng: random.Random,
    first_number: int,
) -> list[_Case]:
    names = sorted(env_names)
    tool_counts = {env: len(load_env_func_docs(env)) for env in names}
    min_tools, max_tools = settings["visible_tools"]
    serial = first_number
    cases = []
    for category in _CATEGORY_ORDER:
        for index in range(settings["counts"][category]):
            main = names[index % len(names)]
            others = [env for env in names if env != main]
            room = 1 if category == "miss_func" else 0
            candidates = [
                rest
                for size in (1, 2)
                for rest in combinations(others, size)
                if min_tools + room <= tool_counts[main] + sum(tool_counts[env] for env in rest) <= max_tools
            ]
            if not candidates:
                raise ValueError(f"No admissible tool menu for {category} / {main}")
            desired = 1 if (index // len(names) + index) % 3 == 0 else 2
            rest = list(rng.choice([c for c in candidates if len(c) == desired] or candidates))
            rng.shuffle(rest)
            scenario = Scenario.from_number(serial, rng.randrange(6))
            cases.append(_case(category, index, scenario, (main, *rest), archive_records))
            serial += 1
    return cases


def _decode_call(call: str) -> dict[str, Any]:
    parsed = ast.parse(call, mode="eval").body
    if not isinstance(parsed, ast.Call) or not isinstance(parsed.func, ast.Name) or parsed.args:
        raise ValueError(f"Invalid generated call {call}")
    return {
        "name": parsed.func.id,
        "arguments": {arg.arg: ast.literal_eval(arg.value) for arg in parsed.keywords},
    }


def _identifiers(value: Any) -> set[tuple[str, str]]:
    if isinstance(value, dict):
        found = {(key, val) for key, val in value.items() if key in _IDENTIFIER_FIELDS and isinstance(val, str)}
        for item in value.values():
            found.update(_identifiers(item))
        return found
    if isinstance(value, list):
        return set().union(*map(_identifiers, value))
    return set()


def _dependent_by_output(calls: list[dict[str, Any]], outputs: list[str], user_text: str) -> bool:
    observed: set[tuple[str, str]] = set()
    for call, output in zip(calls, outputs, strict=True):
        if any(
            isinstance(value, str) and (param, value) in observed and value not in user_text
            for param, value in call["arguments"].items()
        ):
            return True
        observed.update(_identifiers(json.loads(output)))
    return False


def _order_sensitive(
    run: Callable[[list[str], str], tuple[list[str], dict[str, Any]]],
    turn: Turn,
    saved: dict[str, Any],
    expected_state: dict[str, Any],
    outputs: list[str],
) -> bool:
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import state_checker

    for index, (left, right) in enumerate(pairwise(turn.calls)):
        if left == right:
            continue
        for key, instance in saved.items():
            multi_turn_utils.__dict__[key] = deepcopy(instance)
        swapped = [*turn.calls[:index], right, left, *turn.calls[index + 2 :]]
        alternative, state = run(swapped, "v2_swap")
        if Counter(alternative) != Counter(outputs) or not state_checker(state, expected_state)["valid"]:
            return True
    return False


def _audit_case(case: _Case, docs: dict[str, list[dict[str, Any]]], tokenizer: Any) -> tuple[int, int, int, int]:
    from bfcl_eval.constants.default_prompts import DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

    holdouts = {name for names in case.withheld.values() for name in names}
    schemas = [doc for env in case.environments for doc in docs[env]]
    visible = [doc for doc in schemas if doc["name"] not in holdouts]
    available = {doc["name"] for doc in visible}
    messages: list[dict[str, Any]] = []
    initial_size = peak_size = dependent = 0
    verified_handoff = False

    def key(model: str, env: str) -> str:
        return re.sub(r"[-./:]", "_", f"{model}_{case.case_id}_{env}_instance")

    def execute(calls: list[str], model: str) -> tuple[list[str], dict[str, Any]]:
        return multi_turn_utils.execute_multi_turn_func_call(
            calls,
            case.state,
            list(case.environments),
            model,
            case.case_id,
            long_context=case.category == "long_context",
        )

    try:
        execute([], "v2_gold")
        for idx, turn in enumerate(case.turns):
            if str(idx) in case.withheld:
                names = case.withheld[str(idx)]
                revealed = [doc for doc in schemas if doc["name"] in names]
                user_text = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING.format(functions=revealed)
                available.update(names)
                if not set(names).issubset({call.partition("(")[0] for call in turn.calls}):
                    raise ValueError(f"{case.case_id}: incomplete reveal turn")
            else:
                user_text = turn.text
            messages.append({"role": "user", "content": user_text})
            decoded = [_decode_call(call) for call in turn.calls]
            if not {call["name"] for call in decoded}.issubset(available):
                raise ValueError(f"{case.case_id} turn {idx}: call to an unavailable tool")
            snapshot = (
                {
                    key("v2_swap", env): deepcopy(multi_turn_utils.__dict__[key("v2_gold", env)])
                    for env in case.environments
                }
                if 2 <= len(decoded) <= 4
                else {}
            )
            outputs = []
            for call, structured in zip(turn.calls, decoded, strict=True):
                if case.handoff_id is not None and any(
                    isinstance(value, str) and value != case.handoff_id and value.endswith(case.handoff_id)
                    for value in structured["arguments"].values()
                ):
                    if (
                        not any(msg["role"] == "tool" and case.handoff_id in msg["content"] for msg in messages)
                        or case.handoff_id in user_text
                    ):
                        raise ValueError(f"{case.case_id}: handoff does not use a prior tool result")
                    verified_handoff = True
                result, _ = execute([call], "v2_gold")
                output = result[0]
                try:
                    parsed = json.loads(output)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{case.case_id} turn {idx}: invalid response to {call}: {output}") from exc
                if isinstance(parsed, dict) and "error" in parsed:
                    raise ValueError(f"{case.case_id} turn {idx}: {call} failed: {output}")
                outputs.append(output)
                messages.extend(
                    (
                        {"role": "assistant", "content": "", "tool_calls": [structured]},
                        {"role": "tool", "content": output},
                    )
                )
            if snapshot and (
                _dependent_by_output(decoded, outputs, user_text)
                or _order_sensitive(
                    execute,
                    turn,
                    snapshot,
                    {env: multi_turn_utils.__dict__[key("v2_gold", env)] for env in case.environments},
                    outputs,
                )
            ):
                dependent += 1
            if idx == 0:
                prefix = QwenFCHandler._format_prompt(cast(QwenFCHandler, None), messages[:1], visible)
                initial_size = len(tokenizer.encode(prefix, add_special_tokens=False))
            # This text stands in for the teacher's terminal confirmation without adding model-generated context.
            messages.append(
                {"role": "assistant", "content": "Completed." if turn.calls else "Waiting for the missing detail."}
            )
        if case.category == "long_context":
            # For this gold replay, history only grows: there is no generated reasoning to strip.
            prefix = QwenFCHandler._format_prompt(cast(QwenFCHandler, None), messages[:-1], visible)
            peak_size = len(tokenizer.encode(prefix, add_special_tokens=False))
        if case.handoff_id is not None and not verified_handoff:
            raise ValueError(f"{case.case_id}: generated handoff value was never consumed")
    finally:
        for model in ("v2_gold", "v2_swap"):
            for env in case.environments:
                multi_turn_utils.__dict__.pop(key(model, env), None)
    return len(visible), initial_size, peak_size, dependent


def _distribution(values: Sequence[int]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {"p50": median(ordered), "p90": ordered[math.ceil(len(ordered) * 0.9) - 1], "max": max(ordered)}


def _audit_split(
    cases: list[_Case],
    env_names: frozenset[str],
    settings: dict[str, Any],
    acceptance: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    docs = {env: load_env_func_docs(env) for env in env_names}
    observed_envs = {env for case in cases for env in case.environments}
    if observed_envs != env_names:
        raise ValueError(f"Unexpected environment coverage: {observed_envs}")
    turn_min, turn_max = acceptance["turns"]
    tools_min, tools_max = settings["visible_tools"]
    peak_min, peak_max = acceptance["long_context_peak_tokens"]
    tool_counts, initial_sizes, peaks, all_turn_counts, calls_per_turn = [], [], [], [], []
    multi_env = dependent = 0
    per_category: dict[str, Counter[str]] = {category: Counter() for category in _CATEGORY_ORDER}
    for case in cases:
        if not turn_min <= len(case.turns) <= turn_max or not 2 <= len(case.environments) <= 3:
            raise ValueError(f"{case.case_id}: outside turn or environment budget")
        no_calls = [idx for idx, turn in enumerate(case.turns) if not turn.calls]
        blank = [idx for idx, turn in enumerate(case.turns) if not turn.text]
        if case.withheld:
            reveal = int(next(iter(case.withheld)))
            if blank != [reveal] or no_calls != [reveal - 1]:
                raise ValueError(f"{case.case_id}: invalid reveal/blocked turn sequence")
        elif blank or len(no_calls) != int(case.category == "miss_param"):
            raise ValueError(f"{case.case_id}: unexpected blank or zero-call turns")
        visible, initial, peak, chains = _audit_case(case, docs, tokenizer)
        if not tools_min <= visible <= tools_max:
            raise ValueError(f"{case.case_id}: {visible} visible tools outside [{tools_min}, {tools_max}]")
        if peak and not peak_min <= peak <= peak_max:
            raise ValueError(f"{case.case_id}: gold peak {peak} tokens outside [{peak_min}, {peak_max}]")
        counts = [len(turn.calls) for turn in case.turns]
        calls_per_turn.extend(counts)
        tool_counts.append(visible)
        initial_sizes.append(initial)
        if peak:
            peaks.append(peak)
        all_turn_counts.append(len(case.turns))
        multi_env += len(case.environments) >= 2
        dependent += chains
        per_category[case.category].update(cases=1, nonempty=sum(n > 0 for n in counts), dependent=chains)

    nonempty = sum(count > 0 for count in calls_per_turn)
    if multi_env / len(cases) < acceptance["min_multi_environment_fraction"]:
        raise ValueError("Insufficient multi-environment cases")
    if dependent / nonempty < acceptance["min_dependent_turn_fraction"]:
        raise ValueError(f"Insufficient verified dependent turns: {dependent}/{nonempty}")
    return {
        "cases": dict(Counter(case.category for case in cases)),
        "visible_tools": _distribution(tool_counts) | {"min": min(tool_counts)},
        "multi_environment_pct": round(100 * multi_env / len(cases), 2),
        "three_environment_pct": round(100 * sum(len(c.environments) == 3 for c in cases) / len(cases), 2),
        "cross_environment_handoff_cases": sum(c.handoff_id is not None for c in cases),
        "turns": _distribution(all_turn_counts) | {"mean": round(mean(all_turn_counts), 3)},
        "gt_calls_per_turn": _distribution(calls_per_turn) | {"mean": round(mean(calls_per_turn), 3)},
        "multi_call_pct_of_nonempty_turns": round(100 * sum(n > 1 for n in calls_per_turn) / nonempty, 2),
        "dependent_pct_of_nonempty_turns": round(100 * dependent / nonempty, 2),
        "initial_prompt_tokens": _distribution(initial_sizes),
        "long_context_gold_peak_tokens": _distribution(peaks) | {"min": min(peaks)},
        "dependent_turns_by_category": per_category,
    }


def main() -> None:
    """Generate, audit, and publish both BFCL-Hard V2 datasets."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_intermixed_args()
    config = load_config(args.config, args.overrides)
    configure_logging()
    register_custom_envs()
    rng = random.Random(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(PROJECT_ROOT / config["tokenizer_path"], local_files_only=True)
    output = (PROJECT_ROOT / config["output_dir"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    env_splits = {"train": TRAIN_ENV_NAMES & V2_ENV_NAMES, "dev": DEV_ENV_NAMES & V2_ENV_NAMES}
    if TRAIN_ENV_NAMES & DEV_ENV_NAMES:
        raise ValueError("V2 train and dev environment sets overlap")
    with tempfile.TemporaryDirectory(prefix=".synth-bfcl-v2-", dir=output.parent) as scratch:
        staged = Path(scratch)
        first_number = 0
        for split, envs in env_splits.items():
            settings = config["splits"][split]
            cases = _split_cases(envs, settings, config["archive_records"], rng, first_number)
            first_number += len(cases)
            stats = _audit_split(cases, envs, settings, config["acceptance"], tokenizer)
            _LOGGER.info("V2 %s structural stats: %s", split, json.dumps(stats))
            split_dir = staged / split
            export_func_docs(split_dir, sorted(envs))
            for category in _CATEGORY_ORDER:
                selected = [case for case in cases if case.category == category]
                filename = f"BFCL_v4_multi_turn_{category}.json"
                write_jsonl(split_dir / filename, (case.prompt_row() for case in selected))
                write_jsonl(split_dir / "possible_answer" / filename, (case.answer_row() for case in selected))
            validate_dataset(split_dir, split)
        for path in sorted(staged.rglob("*.json")):
            destination = output / path.relative_to(staged)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
    _LOGGER.info("Generated both BFCL-Hard V2 splits under %s", output)
