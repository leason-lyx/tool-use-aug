"""Compose, replay, and publish the BFCL-Hard V3 benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.generate_v2 import _audit_case, _Case, _decode_call, _distribution
from tool_use_aug.synth.hard_workflows import (
    BOARD,
    CALENDAR,
    CLINIC,
    HOME,
    LIBRARY,
    SHOP,
    VAULT,
    WAREHOUSE,
    Handoff,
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
    ENV_SPEC_BY_NAME,
    export_func_docs,
    load_env_func_docs,
    register_custom_envs,
)
from tool_use_aug.synth.registry import V3_TRAIN_ENV_NAMES as TRAIN_ENV_NAMES
from tool_use_aug.synth.v3_workflows import (
    BOX,
    CAMPUS,
    CHAT,
    GRID,
    INCIDENT,
    LEDGER,
    REPO,
    RIG,
    TRIP,
    box_workflow,
    campus_workflow,
    chat_workflow,
    grid_workflow,
    incident_workflow,
    ledger_workflow,
    linked_calendar_workflow,
    repo_workflow,
    rig_workflow,
    trip_workflow,
)
from tool_use_aug.synth.validate_dataset import validate_dataset
from tool_use_aug.train.sft_common import write_jsonl

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "synth_bfcl_v3.yaml"
_CATEGORIES = ("base", "miss_func", "miss_param", "long_context")
_BUILDERS: dict[str, Callable[[Scenario], Workflow]] = {
    LIBRARY: library_workflow,
    VAULT: vault_workflow,
    CALENDAR: calendar_workflow,
    SHOP: shop_workflow,
    BOARD: board_workflow,
    HOME: home_workflow,
    CLINIC: clinic_workflow,
    WAREHOUSE: warehouse_workflow,
    REPO: repo_workflow,
    LEDGER: ledger_workflow,
    CHAT: chat_workflow,
    TRIP: trip_workflow,
    RIG: rig_workflow,
    INCIDENT: incident_workflow,
    GRID: grid_workflow,
    BOX: box_workflow,
    CAMPUS: campus_workflow,
}
_LINKED_BUILDERS: dict[str, Callable[..., Workflow]] = {
    VAULT: vault_workflow,
    CALENDAR: linked_calendar_workflow,
    REPO: repo_workflow,
    CHAT: chat_workflow,
    WAREHOUSE: warehouse_workflow,
    CAMPUS: campus_workflow,
}
_PLACES = (
    "Petrel Quay",
    "Alder Arcade",
    "Swan Pavilion",
    "Millet Hall",
    "Orchard Passage",
    "Mallow Works",
    "Canal Atrium",
    "Greyfriar Annex",
    "Bunting Court",
    "Quartz Yard",
    "Causeway Studio",
    "Kestrel Wharf",
    "Clover Station",
    "Wren Market",
    "Pineglass Mews",
    "Spindle House",
    "Cairn Point",
    "Saltwick Hall",
    "Raven Terrace",
    "Willow Gate",
    "Crane Landing",
    "Bellwood Arcade",
    "Oriole Lodge",
    "Gull Point",
)
_TOPICS = (
    "print handover",
    "fixture inspection",
    "route briefing",
    "display proofs",
    "pattern inventory",
    "access notes",
    "packing rehearsal",
    "assembly session",
    "site worksheet",
    "lighting preview",
    "venue survey",
    "mounting plan",
    "diagram review",
    "timetable update",
    "supply check",
    "desk audit",
    "catalogue review",
    "volunteer induction",
    "test layout",
    "map correction",
    "poster trial",
    "service estimate",
    "annex refit",
    "equipment demo",
    "handover rehearsal",
    "programme proof",
    "field review",
    "directional signs",
    "room inspection",
    "workshop count",
    "archive exercise",
    "service launch",
    "print inventory",
    "display preparation",
    "visitor routing",
    "transport audit",
)
_CAPABILITY_PAUSES = (
    "Treat this as one request. If any required capability is missing, tell me and wait without running even the lookup.",
    "Before touching anything, check whether your available tools can complete the entire job. If they cannot, make zero calls.",
    "Leave this whole job pending if you lack the last action. Tell me what is unavailable before calling any tool.",
    "Only begin if you can finish the entire request with your current tools. With any step unavailable, leave every lookup and change untouched.",
    "If your toolkit cannot complete the final change, pause now and tell me. I do not want partial lookups or edits.",
    "Please wait if your available tools cannot finish this request end to end. That includes the preparatory reads.",
    "If a required tool is absent, report that limitation and stop before the first lookup.",
    "Start the first lookup only if the tool needed to finish is available. Otherwise wait without using any tools.",
    "Should your tools lack one of the requested actions, tell me and defer the entire sequence, including the reads.",
    "If you cannot perform the complete operation with the tools currently offered, leave it pending with zero calls.",
    "This job can wait. If any capability is missing, give me a brief explanation and leave all records and lookups alone.",
    "Please do this in one go. If that is impossible with your current tools, stop before pulling any records.",
)
_PARAMETER_PAUSES = (
    "Wait for that detail before using any tool, including for research or verification.",
    "Keep the entire job on hold. Ask for the missing detail and leave the lookups and changes until I answer.",
    "Please ask me before starting. No tool calls are needed until I supply that choice.",
    "Leave this request pending until I give you that information. Please skip even the preliminary lookups.",
    "I will confirm the missing value. Until then, ask me for it and make zero tool calls.",
    "Please defer both checking and changing anything until I reply with the exact detail.",
    "Ask me for the remaining detail, then wait. Do not run a lookup or start any part of the work yet.",
    "I want the whole step done together. Wait for my choice before reading or writing anything with the tools.",
    "Pause at this point and ask what I want to use. Leave the entire lookup and update for the next message.",
    "I need to answer that first. Please ask me and leave even the preparatory calls until my reply.",
    "Hold off on all tools until I supply the final detail. A clarification question is enough for now.",
    "Please wait for the exact value before touching the task, including its read-only checks.",
)


def _scenario(serial: int, rng: random.Random) -> Scenario:
    return Scenario(
        number=serial,
        site=_PLACES[serial % len(_PLACES)],
        topic=_TOPICS[serial // len(_PLACES) % len(_TOPICS)],
        day=(date(2029, 2, 3) + timedelta(days=serial)).isoformat(),
        variant=rng.randrange(6),
    )


def _handoff(env: str, workflow: Workflow) -> Handoff:
    if workflow.handoff is not None:
        return workflow.handoff
    calls = [_decode_call(call) for call in workflow.action.calls]
    if env == VAULT:
        note = next(call["arguments"]["note_name"] for call in calls if "note_name" in call["arguments"])
        return Handoff("proof filename returned by the vault search", note)
    if env == WAREHOUSE:
        sku = next(call["arguments"]["sku"] for call in calls if "sku" in call["arguments"])
        return Handoff("SKU returned by the stock lookup", sku)
    raise ValueError(f"{env} has no authored handoff")


def _menus(
    main: str,
    names: list[str],
    tool_counts: dict[str, int],
    visible_tools: list[int],
    missing_tool: bool,
) -> list[tuple[str, ...]]:
    lo, hi = visible_tools
    available = [env for env in names if env != main]
    return [
        (main, side, *extra)
        for side in available
        if side in _LINKED_BUILDERS
        for size in (1, 2)
        for extra in combinations((env for env in available if env != side), size)
        if lo + missing_tool <= sum(tool_counts[env] for env in (main, side, *extra)) <= hi
    ]


def _make_case(
    category: str,
    index: int,
    s: Scenario,
    menu: tuple[str, ...],
    archive_records: dict[str, int],
) -> tuple[_Case, int]:
    main, side, *extra = menu
    primary = _BUILDERS[main](s)
    handoff = _handoff(main, primary)
    companion = _LINKED_BUILDERS[side](s, handoff=handoff)
    state = {main: primary.state, side: companion.state, **{env: {} for env in extra}}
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
    elif category == "long_context":
        for env, config in state.items():
            config["rich_context_records"] = archive_records[env]
        turns.extend((primary.archive, primary.action))
    else:
        turns.append(primary.action)
    if index % 2:
        turns.append(companion.opening)
    turns.append(companion.action)
    active = 2
    if category == "base" and len(extra) == 2 and index % 5 == 0:
        third = _BUILDERS[extra[0]](s)
        state[extra[0]] = third.state
        turns.extend((third.opening, third.action))
        active = 3
    elif index % 3 != 1:
        turns.append(primary.closing if index % 3 == 0 else companion.closing)
        if category == "base" and index % 4 == 0:
            turns.append(companion.closing if index % 3 == 0 else primary.closing)

    return (
        _Case(f"multi_turn_{category}_{index}", category, menu, state, tuple(turns), withheld, handoff.value),
        active,
    )


def _split_cases(
    split: str,
    counts: dict[str, int],
    names: frozenset[str],
    config: dict[str, Any],
    rng: random.Random,
    serial: int,
    docs: dict[str, list[dict[str, Any]]],
) -> list[tuple[_Case, int]]:
    ordered_names = sorted(names)
    new_weight = config["new_train_primary_weight"] if split == "train" else 1
    pool = ordered_names + [
        env for env in ordered_names if ENV_SPEC_BY_NAME[env].introduced_in == 3 for _ in range(new_weight - 1)
    ]
    tool_counts = {env: len(docs[env]) for env in names}
    visible_tools = config["acceptance"]["visible_tools"]
    result = []
    for category in _CATEGORIES:
        menus = {env: _menus(env, ordered_names, tool_counts, visible_tools, category == "miss_func") for env in names}
        rng.shuffle(pool)
        for index in range(counts[category]):
            main = pool[index % len(pool)]
            if not menus[main]:
                raise ValueError(f"{split}/{category}: no admissible menu for {main}")
            desired = 4 if index % 3 == 0 else 3
            options = [menu for menu in menus[main] if len(menu) == desired]
            menu = rng.choice(options or menus[main])
            result.append(_make_case(category, index, _scenario(serial, rng), menu, config["archive_records"]))
            serial += 1
    return result


def _check_case(
    case: _Case,
    active: int,
    docs: dict[str, list[dict[str, Any]]],
    acceptance: dict[str, Any],
) -> None:
    turn_min, turn_max = acceptance["turns"]
    bound_min, bound_max = acceptance["visible_tools"]
    if not turn_min <= len(case.turns) <= turn_max:
        raise ValueError(f"{case.case_id}: {len(case.turns)} turns outside configured range")
    env_count = len(case.environments)
    if env_count not in (3, 4) or active not in (2, 3) or env_count - active not in (1, 2):
        raise ValueError(f"{case.case_id}: invalid active and distractor distribution")
    all_tools = {doc["name"]: env for env in case.environments for doc in docs[env]}
    held_tools = {name for names in case.withheld.values() for name in names}
    if not bound_min <= len(all_tools) - len(held_tools) <= len(all_tools) <= bound_max:
        raise ValueError(f"{case.case_id}: tool visibility is outside configured bounds")
    zero = [idx for idx, turn in enumerate(case.turns) if not turn.calls]
    empty = [idx for idx, turn in enumerate(case.turns) if not turn.text]
    if case.category == "miss_func":
        if len(case.withheld) != 1 or len(held_tools) != 1 or not held_tools <= all_tools.keys():
            raise ValueError(f"{case.case_id}: expected exactly one withheld tool")
        reveal = int(next(iter(case.withheld)))
        if reveal <= 0 or empty != [reveal] or zero != [reveal - 1] or len(case.turns[reveal].calls) < 2:
            raise ValueError(f"{case.case_id}: invalid blocked/reveal turns")
    elif case.category == "miss_param":
        if case.withheld or empty or len(zero) != 1 or zero[0] == len(case.turns) - 1:
            raise ValueError(f"{case.case_id}: clarification must be followed by execution")
        if len(case.turns[zero[0] + 1].calls) < 2:
            raise ValueError(f"{case.case_id}: clarification must resume the full tool sequence")
    elif case.withheld or empty or zero:
        raise ValueError(f"{case.case_id}: unexpected empty turn or holdout")
    active_envs = {all_tools[_decode_call(call)["name"]] for turn in case.turns for call in turn.calls}
    if len(active_envs) != active:
        raise ValueError(f"{case.case_id}: expected {active} active environments, got {sorted(active_envs)}")


def _audit_split(
    cases: list[tuple[_Case, int]],
    docs: dict[str, list[dict[str, Any]]],
    acceptance: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    low, high = acceptance["long_context_peak_tokens"]
    terminal = len(tokenizer.encode("Completed.<|im_end|>", add_special_tokens=False))
    peaks, initial, menus, turns, calls_per_turn = [], [], [], [], []
    by_environment: dict[str, list[int]] = {}
    outliers = []
    env_use: Counter[str] = Counter()
    dependent = 0
    for case, active in cases:
        _check_case(case, active, docs, acceptance)
        visible, start_size, peak, chains = _audit_case(case, docs, tokenizer)
        initial.append(start_size)
        menus.append(visible)
        turns.append(len(case.turns))
        calls_per_turn.extend(len(turn.calls) for turn in case.turns)
        env_use.update(case.environments)
        dependent += chains
        if peak:
            peak += terminal
            env = case.environments[0]
            peaks.append(peak)
            by_environment.setdefault(env, []).append(peak)
            if not low <= peak <= high or peak >= 15800:
                outliers.append(f"{case.case_id} / {env}: {peak} tokens")
    if outliers:
        ranges = {env: (min(tokens), max(tokens)) for env, tokens in sorted(by_environment.items())}
        raise ValueError(f"Long-context peaks outside the budget: {outliers[:12]}; per-environment ranges: {ranges}")
    if set(env_use) != set(docs):
        raise ValueError("One or more registered environments are absent from this split")
    nonempty = sum(count > 0 for count in calls_per_turn)
    return {
        "counts": dict(Counter(case.category for case, _ in cases)),
        "environment_use": dict(sorted(env_use.items())),
        "environment_counts": {size: sum(len(case.environments) == size for case, _ in cases) for size in (3, 4)},
        "active_workflow_counts": dict(Counter(active for _, active in cases)),
        "verified_handoffs": len(cases),
        "visible_tools": _distribution(menus) | {"min": min(menus)},
        "turns": _distribution(turns) | {"min": min(turns), "mean": round(mean(turns), 3)},
        "calls_per_turn": _distribution(calls_per_turn) | {"mean": round(mean(calls_per_turn), 3)},
        "multi_call_pct_of_nonempty_turns": round(100 * sum(count > 1 for count in calls_per_turn) / nonempty, 2),
        "dependent_pct_of_nonempty_turns": round(100 * dependent / nonempty, 2),
        "initial_prompt_tokens": _distribution(initial),
        "long_context_peak_tokens": _distribution(peaks) | {"min": min(peaks)},
    }


def _verify_scores(split: str, cases: list[tuple[_Case, int]]) -> None:
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
        multi_turn_irrelevance_checker,
    )

    model = f"synth_v3_{split}"
    for case, _ in cases:
        row = case.prompt_row()
        gold = case.answer_row()["ground_truth"]
        trace = [[calls] if calls else [] for calls in gold]
        try:
            for result in (
                multi_turn_irrelevance_checker(trace, gold),
                multi_turn_checker(trace, gold, row, f"multi_turn_{case.category}", model),
            ):
                if not result["valid"]:
                    raise ValueError(f"{case.case_id} failed score replay: {result}")
        finally:
            for role in (model, model + "_ground_truth"):
                for env in case.environments:
                    key = re.sub(r"[-./:]", "_", f"{role}_eval_{case.case_id}_{env}_instance")
                    multi_turn_utils.__dict__.pop(key, None)
    _LOGGER.info("V3 %s passed BFCL state, response, and irrelevance replay on %d gold cases", split, len(cases))


def main() -> None:
    """Generate both V3 splits and publish them after validation.

    Raises:
        ValueError: A case violates a structural or replay requirement.
    """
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
    target = (PROJECT_ROOT / config["output_dir"]).resolve()
    for old in ("synth_bfcl", "synth_bfcl_v2"):
        if target.is_relative_to((PROJECT_ROOT / "data" / old).resolve()):
            raise ValueError(f"V3 output must be separate from {old}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if TRAIN_ENV_NAMES & DEV_ENV_NAMES:
        raise ValueError("Train and dev environments overlap")

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".synth-v3-") as scratch:
        stage = Path(scratch)
        serial = 0
        for split, envs in (("train", TRAIN_ENV_NAMES), ("dev", DEV_ENV_NAMES)):
            docs = {env: load_env_func_docs(env) for env in envs}
            cases = _split_cases(split, config["splits"][split], envs, config, rng, serial, docs)
            serial += len(cases)
            stats = _audit_split(cases, docs, config["acceptance"], tokenizer)
            _LOGGER.info("V3 %s structural stats: %s", split, json.dumps(stats))
            env_dir = stage / split
            export_func_docs(env_dir, sorted(envs))
            for category in _CATEGORIES:
                rows = [case for case, _ in cases if case.category == category]
                name = f"BFCL_v4_multi_turn_{category}.json"
                write_jsonl(env_dir / name, (case.prompt_row() for case in rows))
                write_jsonl(env_dir / "possible_answer" / name, (case.answer_row() for case in rows))
            validate_dataset(env_dir, split)
            _verify_scores(split, cases)
        for source in sorted(stage.rglob("*.json")):
            destination = target / source.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
    _LOGGER.info("Generated BFCL-Hard V3 in %s", target)
