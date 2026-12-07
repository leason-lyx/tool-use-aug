"""Generate and audit the Train-only BFCL-Hard V3 expansion bank."""

from __future__ import annotations

import argparse
import json
import logging
import random
import tempfile
from collections import Counter
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.generate_v2 import _Case, _decode_call, _distribution
from tool_use_aug.synth.generate_v3 import _CAPABILITY_PAUSES, _PARAMETER_PAUSES, _check_case
from tool_use_aug.synth.generate_v3_obstacle import _Attempt, _isolated_backend, _ObstacleCase, _replay, _score
from tool_use_aug.synth.hard_workflows import Scenario, Turn
from tool_use_aug.synth.registry import (
    DEV_ENV_NAMES,
    TRAIN_ENV_NAMES,
    V3_EXPAND_ENV_NAMES,
    export_func_docs,
    load_env_func_docs,
    register_custom_envs,
)
from tool_use_aug.synth.v3_expand_workflows import build_companion, build_primary
from tool_use_aug.synth.validate_dataset import validate_dataset
from tool_use_aug.train.sft_common import write_jsonl

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "synth_bfcl_v3_expand.yaml"
_CATEGORIES = ("base", "miss_func", "miss_param", "long_context")
_SITES = (
    "Sandpiper Court",
    "Cinnabar Annex",
    "Plover Landing",
    "Basswood Walk",
    "Sedge Hall",
    "Gannet Wharf",
    "Fernlight Exchange",
    "Pewter Quay",
    "Hemlock Gallery",
    "Egret Yard",
    "Marigold Pier",
    "Brookstone Arcade",
    "Sunbird Court",
    "Flintmere",
    "Crick Gate",
    "Bluebill Steps",
)
_TOPICS = (
    "collection preview",
    "arrival briefing",
    "routing rehearsal",
    "visitor packet",
    "lighting revision",
    "index correction",
    "model inventory",
    "print proof",
    "handover cart",
    "display rehearsal",
    "access survey",
    "orientation reel",
    "mount review",
    "label comparison",
    "service handover",
    "fixture test",
    "installation note",
    "room walkthrough",
    "gallery exchange",
    "arrival board",
)


def _scenario(serial: int, rng: random.Random) -> Scenario:
    return Scenario(
        7300 + serial,
        _SITES[serial % len(_SITES)],
        _TOPICS[serial // len(_SITES) % len(_TOPICS)],
        (date(2034, 4, 10) + timedelta(days=serial)).isoformat(),
        rng.randrange(6),
    )


def _menu(
    primary: str,
    companion: str,
    docs: dict[str, list[dict[str, Any]]],
    bounds: list[int],
    preferred: int,
    withhold: bool,
    rng: random.Random,
) -> tuple[str, ...]:
    low, high = bounds
    others = sorted(TRAIN_ENV_NAMES - {primary, companion})
    menus: dict[int, list[tuple[str, ...]]] = {3: [], 4: []}
    for size in menus:
        for distractors in combinations(others, size - 2):
            envs = (primary, companion, *distractors)
            total = sum(len(docs[env]) for env in envs)
            if low + withhold <= total <= high:
                menus[size].append(envs)
    available = menus[preferred] or menus[3]
    if not available:
        raise ValueError(f"No admissible tool menu for {primary} and {companion}")
    return rng.choice(available)


def _make_case(
    category: str,
    index: int,
    scenario: Scenario,
    menu: tuple[str, ...],
    obstacle: bool,
    archive_records: dict[str, int],
) -> _ObstacleCase:
    producer, consumer, *distractors = menu
    expansion = build_primary(producer, scenario)
    primary = expansion.workflow
    handoff = primary.handoff
    if handoff is None:
        raise ValueError(f"{producer} must produce a cross-environment reference")
    companion = build_companion(consumer, scenario, handoff)
    state = {producer: primary.state, consumer: companion.state, **{env: {} for env in distractors}}
    attempts: dict[int, _Attempt] = {}
    withheld: dict[str, list[str]] = {}
    turns = [primary.opening]
    if index % 2 == 0:
        turns.append(companion.opening)

    if category == "miss_func":
        pause = _CAPABILITY_PAUSES[index % len(_CAPABILITY_PAUSES)]
        turns.extend((Turn(f"{primary.action.text} {pause}"), Turn("", primary.action.calls)))
        withheld[str(len(turns) - 1)] = [primary.withheld_tool]
    elif category == "miss_param":
        pause = _PARAMETER_PAUSES[index % len(_PARAMETER_PAUSES)]
        turns.extend((Turn(f"{primary.underspecified} {pause}"), Turn(primary.clarification, primary.action.calls)))
    else:
        if category == "long_context":
            state[producer]["rich_context_records"] = archive_records[producer]
            turns.append(primary.archive)
        if obstacle:
            attempts[len(turns)] = expansion.attempt
            turns.append(Turn(expansion.obstacle_prompt, primary.action.calls))
        else:
            turns.append(primary.action)

    if index % 2:
        turns.append(companion.opening)
    turns.append(companion.action)
    if category == "base" or index % 3 == 0:
        turns.append(primary.closing)

    case = _Case(f"multi_turn_{category}_{index}", category, menu, state, tuple(turns), withheld, handoff.value)
    return _ObstacleCase(case, attempts)


def _build_cases(config: dict[str, Any], docs: dict[str, list[dict[str, Any]]]) -> list[_ObstacleCase]:
    rng = random.Random(config["seed"])
    producers = sorted(V3_EXPAND_ENV_NAMES)
    consumers = sorted(TRAIN_ENV_NAMES)
    cases = []
    for category in _CATEGORIES:
        rng.shuffle(producers)
        rng.shuffle(consumers)
        for index in range(config["counts"][category]):
            primary = producers[index % len(producers)]
            companion = consumers[index % len(consumers)]
            if companion == primary:
                companion = consumers[(index + 1) % len(consumers)]
            obstacle_every = config["obstacle_every"].get(category)
            obstacle = obstacle_every is not None and index % obstacle_every == 0
            menu = _menu(
                primary,
                companion,
                docs,
                config["acceptance"]["visible_tools"],
                preferred=4 if index % config["four_env_every"] == 0 else 3,
                withhold=category == "miss_func",
                rng=rng,
            )
            cases.append(
                _make_case(category, index, _scenario(len(cases), rng), menu, obstacle, config["archive_records"])
            )
    return cases


def _verify_handoff(case: _Case, docs: dict[str, list[dict[str, Any]]]) -> None:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

    reference = case.handoff_id
    if reference is None:
        raise ValueError(f"{case.case_id}: missing handoff reference")
    producer, receiver = case.environments[:2]
    producer_tools = {row["name"] for row in docs[producer]}
    receiver_tools = {row["name"] for row in docs[receiver]}
    prefix = []
    for turn in case.turns:
        if reference in turn.text:
            raise ValueError(f"{case.case_id}: the prompt exposes the handoff reference")
        for authored in turn.calls:
            call = _decode_call(authored)
            if call["name"] in producer_tools:
                prefix.append(authored)
            if call["name"] in receiver_tools and any(
                isinstance(arg, str) and arg != reference and arg.endswith(reference)
                for arg in call["arguments"].values()
            ):
                model = "v3_expand_handoff"
                with _isolated_backend(case, model):
                    outputs, _ = execute_multi_turn_func_call(
                        prefix,
                        case.state,
                        [producer],
                        model,
                        case.case_id,
                        long_context=case.category == "long_context",
                    )
                if not any(reference in json.loads(output).values() for output in outputs):
                    raise ValueError(
                        f"{case.case_id}: {producer} did not return the reference before {receiver} used it"
                    )
                return
    raise ValueError(f"{case.case_id}: companion did not use the producer's reference")


def _audit(
    cases: list[_ObstacleCase],
    config: dict[str, Any],
    docs: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
) -> None:
    acceptance = config["acceptance"]
    low, high = acceptance["long_context_peak_tokens"]
    if not 8000 <= low <= high <= 14500:
        raise ValueError("Long-context replay must stay within 8,000–14,500 tokens")
    obstacles: Counter[str] = Counter()
    environment_counts: Counter[int] = Counter()
    active_envs: set[str] = set()
    peak_by_producer: dict[str, list[int]] = {}
    peaks, tools, outliers = [], [], []
    for item in cases:
        case = item.case
        if case.environments[0] not in V3_EXPAND_ENV_NAMES or set(case.environments) & DEV_ENV_NAMES:
            raise ValueError(f"{case.case_id}: invalid Train expansion environment menu")
        _check_case(case, 2, docs, acceptance)
        _verify_handoff(case, docs)
        hidden = sum(len(names) for names in case.withheld.values())
        visible = sum(len(docs[env]) for env in case.environments) - hidden
        tools.append(visible)
        active_envs.update(case.environments[:2])
        environment_counts[len(case.environments)] += 1
        if item.attempts:
            if case.category not in {"base", "long_context"}:
                raise ValueError(f"{case.case_id}: invalid obstacle category")
            obstacles[case.category] += 1
        gold_peak, corrected_peak = _replay(item, docs, tokenizer)
        if case.category == "long_context":
            peak = max(gold_peak, corrected_peak)
            peaks.append(peak)
            peak_by_producer.setdefault(case.environments[0], []).append(peak)
            if not (low <= gold_peak <= high and low <= corrected_peak <= high):
                outliers.append((case.case_id, case.environments[0], gold_peak, corrected_peak))
        _score(item)
    if outliers:
        ranges = {env: (min(values), max(values)) for env, values in peak_by_producer.items()}
        raise ValueError(f"Long-context budget failures: {outliers}. Peak ranges by producer: {ranges}")
    if active_envs != TRAIN_ENV_NAMES or sum(obstacles.values()) < acceptance["min_obstacle_cases"]:
        raise ValueError(f"Insufficient active coverage or obstacle cases: {sorted(active_envs)}, {obstacles}")

    _LOGGER.info(
        "Verified %d gold cases and cross-environment handoffs across %d active Train environments",
        len(cases),
        len(active_envs),
    )
    _LOGGER.info("Verified atomic failures and official BFCL recovery passes: %s", dict(obstacles))
    _LOGGER.info(
        "Environments per case: %s. Visible tools: %s",
        dict(environment_counts),
        _distribution(tools) | {"min": min(tools)},
    )
    _LOGGER.info(
        "Qwen3-1.7B long-context peak tokens including recovery: %s", _distribution(peaks) | {"min": min(peaks)}
    )


def main() -> None:
    """Generate the expansion split after execution, scoring, and decontamination checks.

    Raises:
        ValueError: A fixture, tool trace, dataset layout, or acceptance check fails.
    """
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_intermixed_args()
    config = load_config(args.config, args.overrides)
    configure_logging()
    register_custom_envs()
    tokenizer = AutoTokenizer.from_pretrained(PROJECT_ROOT / config["tokenizer_path"], local_files_only=True)
    target = (PROJECT_ROOT / config["output_dir"] / "train").resolve()
    for old in ("synth_bfcl", "synth_bfcl_v2", "synth_bfcl_v3", "synth_bfcl_v3_obstacle"):
        protected = (PROJECT_ROOT / "data" / old).resolve()
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError(f"Expansion output must be separate from {protected}")

    docs = {env: load_env_func_docs(env) for env in sorted(TRAIN_ENV_NAMES)}
    cases = _build_cases(config, docs)
    _audit(cases, config, docs, tokenizer)

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".synth-expand-") as scratch:
        stage = Path(scratch)
        export_func_docs(stage, sorted(docs))
        for category in _CATEGORIES:
            items = [item.case for item in cases if item.case.category == category]
            filename = f"BFCL_v4_multi_turn_{category}.json"
            write_jsonl(stage / filename, (case.prompt_row() for case in items))
            write_jsonl(stage / "possible_answer" / filename, (case.answer_row() for case in items))
        validate_dataset(stage, "train")
        for source in sorted(stage.rglob("*.json")):
            destination = target / source.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
    _LOGGER.info("Generated BFCL-Hard V3 expansion in %s", target)
