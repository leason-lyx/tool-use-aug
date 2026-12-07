"""Collect BFCL-verified DAgger recovery data from recorded Student tool errors."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.eval.check_results import load_jsonl
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.build_thinking_sft import (
    DEFAULT_MAX_STEP_OUTPUT_TOKENS,
    CaseCandidate,
    StepTrace,
    TurnTrace,
    _count_tool_errors,
    _extract_step,
    _state_snapshot,
    _tool_call_key,
    build_turn_sft_rows,
)
from tool_use_aug.synth.registry import (
    ENV_SPEC_BY_NAME,
    OFFICIAL_BFCL_ENV_NAMES,
    TRAIN_ENV_NAMES,
    load_env_func_docs,
    register_custom_envs,
)
from tool_use_aug.synth.validate_dataset import load_official_bfcl_queries, normalize_text, word_ngrams
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, read_jsonl, write_jsonl

if TYPE_CHECKING:
    from openai import OpenAI
    from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

LOGGER = logging.getLogger(__name__)
DEFAULT_TEACHER = PROJECT_ROOT / "model_checkpoints/Qwen3.8-27B"
DEFAULT_STUDENT = PROJECT_ROOT / "model_checkpoints/Qwen3-1.7B"
DEFAULT_PORT = 8107
TEACHER_SOURCE = "dagger_recovery"
STUDENT_BFCL_NAME = "Qwen/Qwen3-1.7B-FC"
CaseKey = tuple[str, str]


@dataclass(frozen=True)
class RecoverySettings:
    """Settings for harvesting and recovering Student tool errors.

    Attributes:
        model_path: Checkpoint identifier advertised by the local Teacher server.
        max_cases: Maximum number of unique triggers sent to the Teacher.
        threads: Concurrent recoveries, each with its own simulator instances.
        max_recovery_steps: Maximum Teacher generations including the final reply.
        max_length: Maximum packaged row token count.
        mask_error_steps: Whether to mask the failed Student target.
        think_weight: Loss weight for supervised thinking tokens.
        overlap_words: Official BFCL user-query n-gram size for decontamination.
        temperature: Teacher generation temperature.
        max_tokens: Maximum Teacher output tokens per generation.
        request_timeout_seconds: Local server request timeout.
    """

    model_path: str = str(DEFAULT_TEACHER)
    max_cases: int = 200
    threads: int = 32
    max_recovery_steps: int = 8
    max_length: int = 16384
    mask_error_steps: bool = True
    think_weight: float = 0.25
    overlap_words: int = 13
    temperature: float = 0.001
    max_tokens: int = 4096
    request_timeout_seconds: float = 1800.0


@dataclass(frozen=True)
class _LeakageCheck:
    exact: set[str]
    grams: set[str]
    words: int

    def reject_overlap(self, texts: Iterator[str] | Sequence[str]) -> None:
        for text in texts:
            if normalize_text(text) in self.exact or word_ngrams(text, self.words) & self.grams:
                raise _RecoveryRejectedError("official_bfcl_overlap")


@dataclass(frozen=True)
class _Case:
    category: str
    entry: Row
    ground_truth: list[list[Row]]
    owners: dict[str, str]

    @property
    def case_id(self) -> str:
        return self.entry["id"]

    def tools_at(self, turn_index: int) -> list[Row]:
        return self.entry["function"] + [
            tool
            for reveal_turn, tools in self.entry["missed_function"].items()
            if int(reveal_turn) <= turn_index
            for tool in tools
        ]

    def user_content(self, turn_index: int, *, teacher: bool = False) -> str:
        from bfcl_eval.constants.default_prompts import (
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING,
        )

        if tools := self.entry["missed_function"].get(str(turn_index)):
            if teacher:
                return DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC
            return DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING.format(functions=tools)
        return self.entry["question"][turn_index][0]["content"]


@dataclass(frozen=True)
class _LoggedTurn:
    entry: Row
    snapshot: Row | None


@dataclass(frozen=True)
class _Trigger:
    run_name: str
    case: _Case
    turn_index: int
    history: list[TurnTrace]
    student_steps: list[StepTrace]
    environments: set[str]


@dataclass(frozen=True)
class _Recovery:
    steps: list[StepTrace] | None = None
    reason: str | None = None


@dataclass
class _Harvest:
    triggers: list[_Trigger] = field(default_factory=list)
    counts_by_env: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)
    total: int = 0


class _RecoveryRejectedError(ValueError):
    """A trace or recovery failed a named validation check."""


class _Simulator:
    def __init__(self, case: _Case) -> None:
        self.owners = case.owners
        self.instances: dict[str, Any] = {}
        for name in case.entry["involved_classes"]:
            spec = ENV_SPEC_BY_NAME[name]
            instance = getattr(import_module(spec.module_path), name)()
            instance._load_scenario(
                deepcopy(case.entry["initial_config"].get(name, {})),
                long_context=case.category == "multi_turn_long_context",
            )
            self.instances[name] = instance

    def snapshot(self) -> Row:
        return {
            name: {key: value for key, value in vars(instance).items() if not key.startswith("_")}
            for name, instance in self.instances.items()
        }

    def execute(self, calls: list[Row]) -> list[str]:
        results = []
        for call in calls:
            name = call["name"]
            # Only registered JSON-schema tools can be invoked. BFCL's string evaluator is unnecessary here.
            method = getattr(self.instances[self.owners[name]], name)
            try:
                result = method(**deepcopy(call["arguments"]))
            except Exception as error:
                results.append(f"Error during execution: {error}")
                continue
            if isinstance(result, dict):
                try:
                    result = json.dumps(result)
                except (TypeError, ValueError):
                    result = str(result)
            results.append(str(result))
        return results


def _state_key(state: Row) -> str:
    return json.dumps(state, sort_keys=True, allow_nan=False)


def _gold_call(text: str) -> Row:
    try:
        call = ast.parse(text, mode="eval").body
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.args:
            args = {}
            for item in call.keywords:
                if item.arg is None or item.arg in args:
                    raise ValueError
                args[item.arg] = ast.literal_eval(item.value)
            json.dumps(args, allow_nan=False)
            return {"name": call.func.id, "arguments": args}
    except (SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid literal gold tool call {text!r}") from error
    raise ValueError(f"Invalid literal gold tool call {text!r}")


def _tool_manifest(dataset: Path, env: str) -> list[Row]:
    schema = load_env_func_docs(env)
    path = dataset / "multi_turn_func_doc" / ENV_SPEC_BY_NAME[env].doc_filename
    if read_jsonl(path) != schema:
        raise ValueError(f"{path}: tool definitions differ from the registered Train environment")
    return schema


def _load_case(category: str, entry: Row, answer: Row, docs: dict[str, list[Row]], leakage: _LeakageCheck) -> _Case:
    from bfcl_eval.utils import add_language_specific_hint_to_function_doc

    case_id = entry["id"]
    questions, ground_truth = entry["question"], answer["ground_truth"]
    if not case_id.startswith(f"{category}_") or not questions or len(questions) != len(ground_truth):
        raise ValueError(f"{case_id}: invalid category or mismatched question and answer turns")
    involved = entry["involved_classes"]
    if (
        not involved
        or len(set(involved)) != len(involved)
        or not set(involved) <= TRAIN_ENV_NAMES
        or set(involved) & OFFICIAL_BFCL_ENV_NAMES
    ):
        raise ValueError(f"{case_id}: only registered Train environments are allowed")
    if set(entry["initial_config"]) - set(involved):
        raise ValueError(f"{case_id}: initial configuration contains uninvolved environments")

    # Match BFCL's tool order and its removal of hidden schemas before the first turn.
    functions = [tool for env in involved for tool in docs[env]]
    owners = {tool["name"]: env for env in involved for tool in docs[env]}
    if len(owners) != len(functions):
        raise ValueError(f"{case_id}: duplicate tool definitions")
    reveals: dict[str, list[Row]] = {}
    for turn, names in entry.get("missed_function", {}).items():
        if not 0 < int(turn) < len(questions) or questions[int(turn)] or not names:
            raise ValueError(f"{case_id}: invalid Miss Func reveal")
        reveal = []
        for name in names:
            try:
                index = next(idx for idx, tool in enumerate(functions) if tool["name"] == name)
            except StopIteration as error:
                raise ValueError(f"{case_id}: unavailable or duplicate reveal tool {name!r}") from error
            reveal.append(functions.pop(index))
        reveals[turn] = reveal
    for turn, messages in enumerate(questions):
        if str(turn) in reveals:
            continue
        if (
            len(messages) != 1
            or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), str)
            or not messages[0]["content"].strip()
        ):
            raise ValueError(f"{case_id} turn {turn}: expected one nonempty user message")
        try:
            leakage.reject_overlap([messages[0]["content"]])
        except _RecoveryRejectedError as error:
            raise ValueError(f"{case_id} turn {turn}: {error}") from error
    prepared = dict(entry, function=deepcopy(functions), missed_function=deepcopy(reveals))
    add_language_specific_hint_to_function_doc([prepared])
    case = _Case(category, prepared, [[_gold_call(call) for call in turn] for turn in ground_truth], owners)
    for turn, calls in enumerate(case.ground_truth):
        if any(call["name"] not in {tool["name"] for tool in case.tools_at(turn)} for call in calls):
            raise ValueError(f"{case_id} turn {turn}: gold references an unavailable tool")
    return case


def _index_dataset_rows(path: Path) -> dict[str, Row]:
    rows = {}
    for line, row in load_jsonl(path):
        case_id = row["id"]
        if case_id in rows:
            raise ValueError(f"{path}:{line}: duplicate case ID {case_id}")
        rows[case_id] = row
    return rows


def _load_train_cases(dataset: Path, overlap_words: int) -> tuple[dict[CaseKey, _Case], _LeakageCheck]:
    from bfcl_eval.constants import eval_config

    official_dir = (eval_config.PACKAGE_ROOT / "data").resolve()
    if eval_config.PROMPT_PATH.resolve() != official_dir:
        raise ValueError("Official BFCL prompt path has been overridden; restore it before checking dataset leakage")
    if dataset == official_dir:
        raise ValueError("The official BFCL dataset cannot be used for training")
    exact, grams = load_official_bfcl_queries(overlap_words)
    if not exact or not grams:
        raise ValueError("Official BFCL decontamination queries could not be loaded")
    leakage = _LeakageCheck(exact, grams, overlap_words)
    register_custom_envs()
    cases: dict[CaseKey, _Case] = {}
    docs: dict[str, list[Row]] = {}
    for path in sorted(dataset.glob("BFCL_v4_multi_turn_*.json")):
        category = path.stem.removeprefix("BFCL_v4_")
        prompts = _index_dataset_rows(path)
        answers = _index_dataset_rows(dataset / "possible_answer" / path.name)
        if prompts.keys() != answers.keys():
            raise ValueError(f"{path}: prompt and ground-truth case IDs do not match")
        for case_id, entry in prompts.items():
            for env in entry["involved_classes"]:
                if env not in TRAIN_ENV_NAMES or env in OFFICIAL_BFCL_ENV_NAMES:
                    raise ValueError(f"{case_id}: {env} is outside the registered Train split")
                if env not in docs:
                    docs[env] = _tool_manifest(dataset, env)
            cases[category, case_id] = _load_case(category, entry, answers[case_id], docs, leakage)
    if not cases:
        raise ValueError(f"{dataset}: no BFCL Multi-Turn examples found")
    return cases, leakage


def _run_model(run: Path, dataset: Path, *, student: bool) -> str:
    config = run / "config.resolved.json"
    if not config.is_file():
        config = run / "score/config.resolved.json"
    settings = json.loads(config.read_text(encoding="utf-8"))
    recorded_dataset = settings.get("dataset", {}).get("directory")
    if not recorded_dataset or (PROJECT_ROOT / recorded_dataset).resolve() != dataset:
        raise ValueError(f"{run}: run is not linked to the selected Train dataset")
    model = settings["model"]["bfcl_name"]
    if student and model != STUDENT_BFCL_NAME:
        raise ValueError(f"{run}: expected QwenFCHandler Student model {STUDENT_BFCL_NAME}")
    return model.replace("/", "_")


def _logged_turns(record: Row, *, compact_teacher: bool = False) -> list[_LoggedTurn]:
    turns = []
    snapshot = None
    for entry in record.get("inference_log") or []:
        if (state := _state_snapshot(entry)) is not None:
            snapshot = state
        elif isinstance(entry, dict) and "begin_of_turn_query" in entry:
            if compact_teacher:
                # A saved Teacher request contains the entire growing conversation at every step.
                compact = {"begin_of_turn_query": entry["begin_of_turn_query"]}
                for key, events in entry.items():
                    if key.startswith("step_"):
                        compact[key] = [
                            {"role": "inference_input", "content": {"response": event["content"]["response"]}}
                            if event["role"] == "inference_input"
                            else event
                            for event in events
                            if event["role"] == "tool"
                            or (
                                event["role"] == "inference_input"
                                and isinstance(event["content"], dict)
                                and "response" in event["content"]
                            )
                        ]
                entry = compact
            turns.append(_LoggedTurn(entry, snapshot))
            snapshot = None
    return turns


def _steps(turn: _LoggedTurn) -> Iterator[tuple[int, list[Row]]]:
    indexes = sorted(int(key[5:]) for key in turn.entry if key.startswith("step_") and key[5:].isdigit())
    for index in indexes:
        yield index, turn.entry[f"step_{index}"]


def _match_query(case: _Case, turn: _LoggedTurn, index: int, *, teacher: bool) -> None:
    messages = turn.entry["begin_of_turn_query"]
    expected = [{"role": "user", "content": case.user_content(index, teacher=teacher)}]
    if messages != expected:
        raise _RecoveryRejectedError("query_mismatch")


def _check_tools(step: StepTrace, available: set[str]) -> None:
    if any(call["name"] not in available for call in step.tool_calls):
        raise _RecoveryRejectedError("unavailable_tool_call")


def _student_step(events: list[Row], *, require_thinking: bool) -> StepTrace:
    step = _extract_step(events, require_thinking=require_thinking)
    if step.source_kind != "student":
        raise _RecoveryRejectedError("invalid_student_step")
    assistant = next(event for event in events if event["role"] == "assistant")
    if not isinstance(assistant.get("content"), str):
        raise _RecoveryRejectedError("invalid_student_content")
    # QwenFC strips boundary newlines from thinking but retains spacing in earlier assistant replies.
    reasoning = str(assistant["reasoning_content"]).strip("\n") if step.reasoning else ""
    return replace(step, reasoning=reasoning, content="" if step.tool_calls else assistant["content"])


def _history(case: _Case, traced: list[_LoggedTurn], index: int, *, teacher: bool) -> list[TurnTrace]:
    turns = []
    kind = "teacher" if teacher else "student"
    parse = _extract_step if teacher else _student_step
    for turn_index, turn in enumerate(traced[:index]):
        _match_query(case, turn, turn_index, teacher=teacher)
        steps = []
        available = {doc["name"] for doc in case.tools_at(turn_index)}
        for step_index, events in _steps(turn):
            if step_index != len(steps):
                raise _RecoveryRejectedError("incomplete_prior_turn")
            step = parse(events, require_thinking=False)
            if step.source_kind != kind:
                raise _RecoveryRejectedError("history_trace_kind")
            _check_tools(step, available)
            steps.append(step)
        if not steps or steps[-1].tool_calls or any(not step.tool_calls for step in steps[:-1]):
            raise _RecoveryRejectedError("incomplete_prior_turn")
        turns.append(TurnTrace(turn_index, case.user_content(turn_index), steps))
    return turns


def _teacher_records(runs: dict[Path, str], cases: dict[CaseKey, _Case]) -> dict[CaseKey, list[list[_LoggedTurn]]]:
    records: dict[CaseKey, list[list[_LoggedTurn]]] = {}
    for run, model in runs.items():
        for category in sorted({category for category, _ in cases}):
            filename = f"BFCL_v4_{category}"
            result = run / "result" / model / "multi_turn" / f"{filename}_result.json"
            score = run / "score" / model / "multi_turn" / f"{filename}_score.json"
            if not result.is_file() or not score.is_file():
                LOGGER.warning("Skipping missing fallback Teacher artifacts for %s in %s", category, run)
                continue
            rows = load_jsonl(score)
            _, header = next(rows, (0, {}))
            failures = [row["id"] for _, row in rows]
            failed = set(failures)
            result_ids = set()
            passing = []
            for _, record in load_jsonl(result):
                case_id = record["id"]
                if case_id in result_ids or (category, case_id) not in cases:
                    raise ValueError(f"{result}: unexpected or duplicate Teacher case {case_id}")
                result_ids.add(case_id)
                if case_id not in failed and "traceback" not in record:
                    passing.append((case_id, _logged_turns(record, compact_teacher=True)))
            if (
                len(failures) != len(failed)
                or failed - result_ids
                or header.get("total_count") != len(result_ids)
                or header.get("correct_count") != len(result_ids - failed)
            ):
                raise ValueError(f"{score}: Teacher pass IDs cannot be reconciled with result records")
            for case_id, turns in passing:
                records.setdefault((category, case_id), []).append(turns)
    return records


def _choose_history(
    case: _Case,
    student: list[_LoggedTurn],
    teachers: list[list[_LoggedTurn]],
    index: int,
    gold_state: str,
) -> list[TurnTrace]:
    if index == 0:
        if student[0].snapshot is not None and _state_key(student[0].snapshot) != gold_state:
            raise _RecoveryRejectedError("student_initial_state_mismatch")
        return []
    for traces, teacher in [(student, False), *((trace, True) for trace in teachers)]:
        if index >= len(traces) or traces[index].snapshot is None:
            continue
        if _state_key(cast(Row, traces[index].snapshot)) != gold_state:
            continue
        try:
            return _history(case, traces, index, teacher=teacher)
        except (ValueError, KeyError) as error:
            LOGGER.debug("Rejected aligned prior history for %s turn %d: %s", case.case_id, index, type(error).__name__)
    raise _RecoveryRejectedError("no_state_aligned_history")


def _step_texts(step: StepTrace) -> Iterator[str]:
    yield step.reasoning
    yield step.content
    yield from step.tool_results
    yield from (json.dumps(call["arguments"], ensure_ascii=False) for call in step.tool_calls)


def _replay_student(
    case: _Case, index: int, turn: _LoggedTurn, record: Row, live: _Simulator, gold_state: str
) -> list[StepTrace]:
    _match_query(case, turn, index, teacher=False)
    counts = record.get("output_token_count") or []
    output_counts = counts[index] if index < len(counts) else []
    if not isinstance(output_counts, list):
        output_counts = [output_counts]
    available = {doc["name"] for doc in case.tools_at(index)}
    steps = []
    for step_index, events in _steps(turn):
        if step_index != len(steps):
            raise _RecoveryRejectedError("incomplete_student_prefix")
        step = _student_step(events, require_thinking=True)
        if not step.tool_calls:
            raise _RecoveryRejectedError("invalid_student_step")
        if step_index < len(output_counts):
            count = output_counts[step_index]
            if not isinstance(count, (int, float)):
                raise _RecoveryRejectedError("invalid_student_token_count")
            if count >= DEFAULT_MAX_STEP_OUTPUT_TOKENS:
                raise _RecoveryRejectedError("truncated_student_step")
        _check_tools(step, available)
        outputs = live.execute(step.tool_calls)
        if _state_key(live.snapshot()) != gold_state:
            raise _RecoveryRejectedError("student_mutated_state")
        if outputs != step.tool_results:
            raise _RecoveryRejectedError("student_replay_output_mismatch")
        steps.append(replace(step, tool_results=outputs))
        if _count_tool_errors(outputs):
            return steps
    raise _RecoveryRejectedError("student_error_not_reproduced")


def _execute_gold(case: _Case, simulator: _Simulator, turn: int) -> list[str]:
    outputs = simulator.execute(case.ground_truth[turn])
    if _count_tool_errors(outputs):
        raise ValueError(f"{case.case_id} turn {turn}: ground truth failed in the simulator")
    return outputs


def _observed_errors(turn: _LoggedTurn) -> bool:
    return any(
        _count_tool_errors([str(event["content"])])
        for _, events in _steps(turn)
        for event in events
        if event["role"] == "tool"
    )


def _record_triggers(
    run: Path,
    case: _Case,
    record: Row,
    fallback: list[list[_LoggedTurn]],
    leakage: _LeakageCheck,
    dropped: Counter[str],
) -> Iterator[_Trigger]:
    if "traceback" in record:
        dropped["inference_traceback"] += 1
        return
    turns = _logged_turns(record)
    if len(turns) > len(case.ground_truth):
        dropped["turn_count_mismatch"] += 1
        return
    observed = [index for index, turn in enumerate(turns) if _observed_errors(turn)]
    dropped["empty_ground_truth"] += sum(not case.ground_truth[index] for index in observed)
    eligible = {index for index in observed if case.ground_truth[index]}
    if not eligible:
        return
    gold = _Simulator(case)
    for index in range(max(eligible) + 1):
        if index in eligible:
            gold_state = _state_key(gold.snapshot())
            try:
                steps = _replay_student(case, index, turns[index], record, deepcopy(gold), gold_state)
                history = _choose_history(case, turns, fallback, index, gold_state)
                leakage.reject_overlap(
                    text
                    for step in (*steps, *(s for turn in history for s in turn.steps))
                    for text in _step_texts(step)
                )
            except (ValueError, KeyError) as error:
                reason = str(error) if isinstance(error, _RecoveryRejectedError) else "malformed_student_trace"
                dropped[reason] += 1
            else:
                failed = steps[-1]
                environments = {
                    case.owners[call["name"]]
                    for call, result in zip(failed.tool_calls, failed.tool_results, strict=True)
                    if _count_tool_errors([result])
                }
                yield _Trigger(run.name, case, index, history, steps, environments)
        _execute_gold(case, gold, index)


def _harvest(
    cases: dict[CaseKey, _Case],
    students: dict[Path, str],
    fallback: dict[CaseKey, list[list[_LoggedTurn]]],
    leakage: _LeakageCheck,
    limit: int,
) -> _Harvest:
    report = _Harvest()
    seen = set()
    categories = sorted({category for category, _ in cases})
    for run, model in students.items():
        found = False
        for category in categories:
            result = run / "result" / model / "multi_turn" / f"BFCL_v4_{category}_result.json"
            if not result.is_file():
                continue
            found = True
            ids = set()
            for _, record in load_jsonl(result):
                case_id = record["id"]
                key = category, case_id
                if case_id in ids or key not in cases:
                    raise ValueError(f"{result}: unexpected or duplicate Student case {case_id}")
                ids.add(case_id)
                for trigger in _record_triggers(
                    run, cases[key], record, fallback.get(key, []), leakage, report.dropped
                ):
                    signature = (
                        *key,
                        trigger.turn_index,
                        tuple(map(_tool_call_key, trigger.student_steps[-1].tool_calls)),
                    )
                    if signature in seen:
                        report.dropped["duplicate_trigger"] += 1
                        continue
                    seen.add(signature)
                    report.total += 1
                    report.counts_by_env.update(trigger.environments)
                    if len(report.triggers) < limit:
                        report.triggers.append(trigger)
        if not found:
            raise ValueError(f"{run}: no selected Train dataset result files found")
    report.dropped["case_limit"] = report.total - len(report.triggers)
    return report


def _append_chat(messages: list[Row], step: StepTrace, *, include_reasoning: bool) -> None:
    assistant: Row = {"role": "assistant", "content": step.content or None}
    if include_reasoning and step.reasoning:
        assistant["reasoning_content"] = step.reasoning
    if not step.tool_calls:
        messages.append(assistant)
        return
    call_ids = [f"call_{len(messages)}_{index}" for index in range(len(step.tool_calls))]
    assistant["tool_calls"] = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
        }
        for call_id, call in zip(call_ids, step.tool_calls, strict=True)
    ]
    messages.append(assistant)
    messages.extend(
        {"role": "tool", "tool_call_id": call_id, "content": text}
        for call_id, text in zip(call_ids, step.tool_results, strict=True)
    )


def _teacher_step(client: OpenAI, settings: RecoverySettings, messages: list[Row], tools: list[Row]) -> StepTrace:
    from openai import OpenAIError

    try:
        response = client.chat.completions.create(
            model=settings.model_path,
            messages=cast("list[ChatCompletionMessageParam]", list(messages)),
            tools=cast("list[ChatCompletionToolParam]", tools),
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}},
        )
    except OpenAIError as error:
        raise _RecoveryRejectedError(f"teacher_api_error:{type(error).__name__}") from error
    if not response.choices:
        raise _RecoveryRejectedError("teacher_empty_completion")
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise _RecoveryRejectedError("teacher_truncated_length")
    if choice.finish_reason not in ("stop", "tool_calls"):
        raise _RecoveryRejectedError("teacher_invalid_finish_reason")
    message = choice.message
    reasoning = str(getattr(message, "reasoning_content", None) or "").strip()
    content = str(message.content or "").strip()
    if not reasoning:
        raise _RecoveryRejectedError("teacher_missing_thinking")
    if any(tag in content or tag in reasoning for tag in ("<think>", "</think>")):
        raise _RecoveryRejectedError("teacher_unclosed_think")
    calls = []
    for call in message.tool_calls or []:
        if call.type != "function" or not call.function.name:
            raise _RecoveryRejectedError("teacher_malformed_tool_call")
        try:
            args = json.loads(call.function.arguments)
            json.dumps(args, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise _RecoveryRejectedError("teacher_malformed_tool_call") from error
        if not isinstance(args, dict):
            raise _RecoveryRejectedError("teacher_malformed_tool_call")
        calls.append({"name": call.function.name, "arguments": args})
    if not calls and (choice.finish_reason == "tool_calls" or "<tool_call" in content or "<function=" in content):
        raise _RecoveryRejectedError("teacher_malformed_tool_call")
    if not calls and not content:
        raise _RecoveryRejectedError("teacher_empty_reply")
    return StepTrace(reasoning, "" if calls else content, calls, [], choice.finish_reason)


def _live_recovery(
    trigger: _Trigger, client: OpenAI, settings: RecoverySettings, leakage: _LeakageCheck
) -> list[StepTrace]:
    from bfcl_eval.constants.enums import ModelStyle
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import response_checker, state_checker
    from bfcl_eval.model_handler.utils import convert_to_tool

    case, index = trigger.case, trigger.turn_index
    gold = _Simulator(case)
    for prior in range(index):
        _execute_gold(case, gold, prior)
    live = deepcopy(gold)
    gold_state = _state_key(gold.snapshot())
    expected_outputs = _execute_gold(case, gold, index)

    messages: list[Row] = []
    for turn in trigger.history:
        messages.append({"role": "user", "content": case.user_content(turn.turn_index, teacher=True)})
        for step in turn.steps:
            _append_chat(messages, step, include_reasoning=False)
    messages.append({"role": "user", "content": case.user_content(index, teacher=True)})
    for step in trigger.student_steps:
        replayed = live.execute(step.tool_calls)
        if replayed != step.tool_results or _state_key(live.snapshot()) != gold_state:
            raise _RecoveryRejectedError("student_replay_changed")
        _append_chat(messages, step, include_reasoning=True)

    functions = case.tools_at(index)
    tools = convert_to_tool(functions, GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
    available = {tool["name"] for tool in functions}
    teacher_steps: list[StepTrace] = []
    teacher_outputs: list[str] = []
    seen_batches = set()
    for _ in range(settings.max_recovery_steps):
        step = _teacher_step(client, settings, messages, tools)
        _check_tools(step, available)
        leakage.reject_overlap(_step_texts(step))
        if not step.tool_calls:
            teacher_steps.append(step)
            break

        before = _state_key(live.snapshot())
        results = live.execute(step.tool_calls)
        if _count_tool_errors(results):
            raise _RecoveryRejectedError("teacher_tool_error")
        leakage.reject_overlap(results)
        after = _state_key(live.snapshot())
        batch = (after, tuple(map(_tool_call_key, step.tool_calls)), tuple(results))
        if before == after and batch in seen_batches:
            raise _RecoveryRejectedError("teacher_repeated_no_progress_batch")
        seen_batches.add(batch)
        step = replace(step, tool_results=results)
        teacher_outputs.extend(results)
        teacher_steps.append(step)
        _append_chat(messages, step, include_reasoning=True)
    else:
        raise _RecoveryRejectedError("teacher_step_limit")

    if not state_checker(live.instances, gold.instances)["valid"] or _state_key(live.snapshot()) != _state_key(
        gold.snapshot()
    ):
        raise _RecoveryRejectedError("state_mismatch")
    if not response_checker(teacher_outputs, expected_outputs, index)["valid"]:
        raise _RecoveryRejectedError("response_mismatch")
    return teacher_steps


def _package(trigger: _Trigger, steps: list[StepTrace], tokenizer: Any, settings: RecoverySettings) -> Row | None:
    case, index = trigger.case, trigger.turn_index
    current = TurnTrace(index, case.user_content(index), [*trigger.student_steps, *steps])
    turns = [*trigger.history, current]
    candidate = CaseCandidate(
        run_name=trigger.run_name,
        category=case.category,
        case_id=case.case_id,
        turns=turns,
        functions=case.entry["function"],
        tool_error_count=sum(_count_tool_errors(step.tool_results) for turn in turns for step in turn.steps),
        total_steps=sum(len(turn.steps) for turn in turns),
        total_output_tokens=0,
        source_kind=TEACHER_SOURCE,
    )
    rows, _ = build_turn_sft_rows(
        candidate,
        tokenizer,
        max_length=settings.max_length,
        mask_error_steps=settings.mask_error_steps,
        think_weight=settings.think_weight,
    )
    if not rows or rows[-1]["turn_index"] != index:
        return None
    row = rows[-1]

    if leading_steps := trigger.student_steps[:-1]:
        # Read-only Student steps are context even when supervision of the failed step is enabled.
        leading_turn = replace(current, steps=leading_steps)
        prefix = replace(candidate, turns=[*trigger.history, leading_turn])
        prefix_rows, _ = build_turn_sft_rows(prefix, tokenizer, max_length=settings.max_length)
        prefix_ids = prefix_rows[-1]["input_ids"]
        end = len(prefix_ids)
        if prefix_rows[-1]["turn_index"] != index or row["input_ids"][:end] != prefix_ids:
            raise AssertionError(f"Student context mismatch in {case.case_id} turn {index}")
        row["labels"][:end] = [IGNORE_LABEL] * end
        row["think_mask"][:end] = [0] * end
    return row


def _recover(trigger: _Trigger, client: OpenAI, settings: RecoverySettings, leakage: _LeakageCheck) -> _Recovery:
    try:
        return _Recovery(steps=_live_recovery(trigger, client, settings, leakage))
    except _RecoveryRejectedError as error:
        return _Recovery(reason=str(error))


def _validate_settings(settings: RecoverySettings) -> None:
    if settings.max_cases < 0:
        raise ValueError("max_cases must be nonnegative")
    if (
        min(
            settings.threads,
            settings.max_recovery_steps,
            settings.max_length,
            settings.overlap_words,
            settings.max_tokens,
        )
        <= 0
    ):
        raise ValueError("threads, max_recovery_steps, max_length, overlap_words and max_tokens must be positive")
    if not math.isfinite(settings.think_weight) or settings.think_weight < 0:
        raise ValueError("think_weight must be finite and nonnegative")
    if not math.isfinite(settings.temperature) or settings.temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not math.isfinite(settings.request_timeout_seconds) or settings.request_timeout_seconds <= 0:
        raise ValueError("request_timeout_seconds must be finite and positive")


def _check_teacher_model(client: OpenAI, expected: str) -> None:
    from openai import OpenAIError

    try:
        advertised = {model.id for model in client.models.list().data}
    except OpenAIError as error:
        raise ValueError(f"Could not verify the local Teacher checkpoint ({type(error).__name__})") from error
    if expected not in advertised:
        raise ValueError(f"Local server advertises {sorted(advertised)}, expected Teacher checkpoint {expected}")


def generate_recovery_rows(
    dataset_dir: Path,
    student_runs: Sequence[Path],
    client: OpenAI,
    tokenizer: Any,
    *,
    teacher_runs: Sequence[Path] = (),
    settings: RecoverySettings | None = None,
) -> tuple[list[Row], Row]:
    """Harvest real errors and build Student SFT rows with verified Teacher recovery.

    Args:
        dataset_dir: BFCL-format dataset containing only registered Train environments.
        student_runs: Recorded QwenFCHandler runs on the same dataset.
        client: OpenAI-compatible client for the local Teacher endpoint.
        tokenizer: Local Qwen3-1.7B tokenizer for the SFT row.
        teacher_runs: Optional passing Teacher runs for state-aligned history fallback.
        settings: Generation, decontamination, and packaging controls.

    Returns:
        Ordered SFT rows and a summary of harvest, verification, and packaging.

    Raises:
        ValueError: Settings are invalid, run provenance differs, or Train dataset validation fails.
        OSError: A required run or dataset artifact could not be read.
    """
    settings = settings or RecoverySettings()
    _validate_settings(settings)
    if not student_runs:
        raise ValueError("At least one Student run is required")
    dataset_dir = dataset_dir.resolve()
    students = {path.resolve(): _run_model(path, dataset_dir, student=True) for path in student_runs}
    teachers = {path.resolve(): _run_model(path, dataset_dir, student=False) for path in teacher_runs}
    cases, leakage = _load_train_cases(dataset_dir, settings.overlap_words)
    fallback = _teacher_records(teachers, cases)
    harvest = _harvest(cases, students, fallback, leakage, settings.max_cases)
    LOGGER.info("Harvested %d unique Student error triggers; attempting %d", harvest.total, len(harvest.triggers))
    if harvest.triggers:
        _check_teacher_model(client, settings.model_path)

    rows: list[Row] = []
    per_env: dict[str, Row] = {
        env: {
            "harvested_triggers": count,
            "attempted": 0,
            "recovered_verified": 0,
            "emitted_rows": 0,
            "dropped_reasons": Counter(),
        }
        for env, count in sorted(harvest.counts_by_env.items())
    }
    dropped = +harvest.dropped
    verified = 0

    def run_one(trigger: _Trigger) -> _Recovery:
        return _recover(trigger, client, settings, leakage)

    with ThreadPoolExecutor(max_workers=settings.threads) as workers:
        results = workers.map(run_one, harvest.triggers)
        for trigger, result in zip(harvest.triggers, results, strict=True):
            row = None
            reason = result.reason
            if result.steps is not None:
                verified += 1
                # Hugging Face tokenizers can update padding and truncation settings while encoding.
                row = _package(trigger, result.steps, tokenizer, settings)
                if row is None:
                    reason = "overlength"
            if reason:
                dropped[reason] += 1
            if row is not None:
                rows.append(row)
            for env in trigger.environments:
                stats = per_env[env]
                stats["attempted"] += 1
                stats["recovered_verified"] += result.steps is not None
                stats["emitted_rows"] += row is not None
                if reason:
                    stats["dropped_reasons"][reason] += 1

    for stats in per_env.values():
        stats["recovery_rate"] = stats["recovered_verified"] / stats["attempted"] if stats["attempted"] else 0.0
    attempted = len(harvest.triggers)
    if dropped:
        LOGGER.warning("Dropped triggers or recovery rows: %s", dict(dropped))
    return rows, {
        "dataset_dir": str(dataset_dir),
        "student_runs": [str(path) for path in students],
        "teacher_runs": [str(path) for path in teachers],
        "settings": asdict(settings),
        "harvested_triggers": harvest.total,
        "attempted": attempted,
        "recovered_verified": verified,
        "recovery_rate": verified / attempted if attempted else 0.0,
        "emitted_rows": len(rows),
        "per_env": per_env,
        "dropped_reasons": dict(sorted(dropped.items())),
    }


def _bool_argument(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value.lower() == "true"


def main() -> None:
    """Harvest Student errors, request local Teacher recoveries, and write verified SFT rows."""
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="Hydra YAML settings")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--student-runs", type=Path, nargs="+")
    parser.add_argument("--teacher-runs", type=Path, nargs="+")
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--report-path", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--student-model-path", type=Path)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-recovery-steps", type=int)
    parser.add_argument("--think-weight", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--mask-error-steps", type=_bool_argument)
    parser.add_argument("--request-timeout-seconds", type=float)
    args = vars(parser.parse_args())
    config = args.pop("config", None)
    cfg = (load_config(config) if config is not None else {}) | args
    required = ("dataset_dir", "student_runs", "output_path", "report_path")
    if missing := [key for key in required if not cfg.get(key)]:
        parser.error("missing " + ", ".join("--" + key.replace("_", "-") for key in missing))
    output, report_path = Path(cfg["output_path"]), Path(cfg["report_path"])
    if output.resolve() == report_path.resolve():
        parser.error("--output-path and --report-path must be different")
    port = int(cfg.get("port", DEFAULT_PORT))
    if not 0 < port <= 65535:
        parser.error("--port must be a valid TCP port")
    setting_values = {key: cfg[key] for key in RecoverySettings.__dataclass_fields__ if key in cfg}
    setting_values["model_path"] = str((PROJECT_ROOT / cfg.get("model_path", DEFAULT_TEACHER)).resolve())
    settings = RecoverySettings(**setting_values)
    _validate_settings(settings)
    configure_logging()

    from openai import DefaultHttpxClient, OpenAI
    from transformers import AutoTokenizer

    student_path = (PROJECT_ROOT / cfg.get("student_model_path", DEFAULT_STUDENT)).resolve()
    tokenizer = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
    # The Teacher is a loopback endpoint and must never receive prompts through a configured proxy.
    with OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="local",
        http_client=DefaultHttpxClient(trust_env=False),
        timeout=settings.request_timeout_seconds,
    ) as client:
        rows, summary = generate_recovery_rows(
            Path(cfg["dataset_dir"]),
            [Path(path) for path in cfg["student_runs"]],
            client,
            tokenizer,
            teacher_runs=[Path(path) for path in cfg.get("teacher_runs", [])],
            settings=settings,
        )
    write_jsonl(output, rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d verified recovery rows to %s and report to %s", len(rows), output, report_path)


if __name__ == "__main__":
    main()
