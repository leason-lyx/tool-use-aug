"""Generate and audit Train-only BFCL self-correction cases."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.generate_v2 import _Case, _decode_call, _distribution
from tool_use_aug.synth.generate_v3 import _BUILDERS
from tool_use_aug.synth.hard_workflows import BOARD, CALENDAR, LIBRARY, SHOP, VAULT, Scenario, Turn
from tool_use_aug.synth.registry import V3_TRAIN_ENV_NAMES as TRAIN_ENV_NAMES
from tool_use_aug.synth.registry import export_func_docs, load_env_func_docs, register_custom_envs
from tool_use_aug.synth.v3_workflows import BOX, CHAT, GRID, INCIDENT, LEDGER, REPO, RIG, TRIP, _call
from tool_use_aug.synth.validate_dataset import validate_dataset
from tool_use_aug.train.sft_common import write_jsonl

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "synth_bfcl_v3_obstacle.yaml"
_CATEGORIES = ("base", "miss_func", "miss_param", "long_context")
_SITES = ("Osprey Annex", "Maplemill", "Fern Basin", "Junco Exchange", "Copper Weir", "Marshgate", "Violet Slip")
_PROJECTS = ("winter model", "awning trial", "stairwell display", "blueprint tour", "shadow exhibit", "foundry visit")
_STOP_FOR_TOOL = (
    "Hold the entire request if any capability is unavailable, including the preparatory reads.",
    "Before making a call, check whether every step is supported. If one is missing, tell me and wait.",
    "Keep this pending if a required tool is missing. Leave the records alone until you can finish the whole request.",
    "Only start when your current tools can complete this job. If one is missing, stop before any lookup or change.",
)
_STOP_FOR_VALUE = (
    "Ask me for that detail before running any part of this job, even the lookup.",
    "Wait for my answer before you use a tool. I want the lookup and action done together.",
    "Please ask for the missing value now and leave all calls for when I supply it.",
    "Leave this job queued until I confirm that detail. Skip the preliminary reads as well.",
)


@dataclass(frozen=True)
class _Attempt:
    call: str
    error_text: str


@dataclass(frozen=True)
class _Obstacle:
    state: dict[str, Any]
    opening: Turn
    attempt: _Attempt
    recovery: Turn


@dataclass(frozen=True)
class _ObstacleCase:
    case: _Case
    attempts: dict[int, _Attempt]


def _workspace(s: Scenario) -> _Obstacle:
    folder = s.site.casefold().replace(" ", "-")
    source = s.topic.replace(" ", "-") + ".txt"
    target = "approved-" + source
    location = f"/intake/{folder}"
    move = _call("repo_move", source=source, destination=target)
    return _Obstacle(
        {"directories": ["/", "/intake", location], "files": {f"{location}/{source}": f"Register for {s.site}.\n"}},
        Turn(f"Before we file the {s.topic}, tell me which directory the workspace is in.", (_call("repo_pwd"),)),
        _Attempt(move, "source file does not exist"),
        Turn(
            f"Try renaming {source} to {target} right here first. If it reports the source missing, "
            f"enter intake and then {folder}, and do the same rename there.",
            (_call("repo_enter", path="intake"), _call("repo_enter", path=folder), move),
        ),
    )


def _ledger(s: Scenario) -> _Obstacle:
    source, target = f"RES{s.number}", f"FLT{s.number}"
    amount = 26 + s.number % 19
    transfer = _call("ledger_transfer", source_id=source, destination_id=target, amount=amount)
    return _Obstacle(
        {
            "accounts": {
                source: {"name": f"{s.site} reserve", "balance": 156.0, "currency": "USD", "frozen": True},
                target: {"name": f"{s.topic.title()} float", "balance": 60.0, "currency": "USD", "frozen": False},
            },
            "next_transaction_num": s.number,
        },
        Turn(f"Pull the ledger's currency table for the {s.topic} handover.", (_call("ledger_list_rates"),)),
        _Attempt(transfer, "unfreeze both accounts"),
        Turn(
            f"Send {amount} USD from reserve {source} to float {target}. Put the transfer through first "
            "so we can see if the duty desk has cleared it. If it comes back frozen, check the reserve, "
            "unfreeze the reserve only, and retry the same amount once.",
            (_call("ledger_get_account", account_id=source), _call("ledger_unfreeze", account_id=source), transfer),
        ),
    )


def _team_chat(s: Scenario) -> _Obstacle:
    user, channel = f"CREW{s.number}", f"CH{s.number}"
    passcode = f"elm-{s.number}"
    name = f"{s.site} crew desk"
    message = f"The {s.topic} proofs are at reception."
    post = _call("chat_post_message", channel_id=channel, text=message)
    return _Obstacle(
        {
            "users": {user: {"name": "Kim Holt", "passcode": passcode, "admin": False}},
            "channels": {
                channel: {"name": name, "description": "Crew updates.", "roles": {}, "messages": [], "archived": False}
            },
            "next_message_num": s.number,
        },
        Turn(
            f"Open my team session as {user} with passcode {passcode} for the {s.topic}.",
            (_call("chat_login", user_id=user, passcode=passcode),),
        ),
        _Attempt(post, "join the active channel"),
        Turn(
            f"Try posting '{message}' to {name}, channel {channel}. If it says I haven't joined, "
            "join that channel under the same account and send the original message there.",
            (_call("chat_join_channel", channel_id=channel), post),
        ),
    )


def _itinerary(s: Scenario) -> _Obstacle:
    preferred, alternate = f"LODG{s.number}A", f"LODG{s.number}B"
    backup = f"{s.site} garden guest wing"
    traveler = ("Jo Vale", "Dara Penn", "Elliot Finch")[s.variant % 3]
    stay = {"day": s.day, "price": 68.0, "available": 0, "fee": 5.0, "refundable": True}
    return _Obstacle(
        {
            "stays": {
                preferred: stay | {"name": f"{s.site} courtyard rooms"},
                alternate: stay | {"name": backup, "available": 2},
            },
            "next_hold_num": s.number,
            "next_booking_num": s.number,
        },
        Turn(
            f"Check the itinerary desk for any existing bookings under {traveler} before the {s.topic} visit.",
            (_call("trip_list_bookings", traveler=traveler),),
        ),
        _Attempt(_call("trip_hold_room", option_id=preferred, quantity=1), "enough seats or rooms available"),
        Turn(
            f"Try holding one courtyard room under lodging option {preferred} first. If there is no room left, "
            f"look up '{backup}' for {s.day}, hold one room there, and confirm it for {traveler}. "
            "If the first hold succeeds, confirm that one instead.",
            (
                _call("trip_search_stays", keyword=backup, day=s.day),
                _call("trip_hold_room", option_id=alternate, quantity=1),
                _call("trip_confirm", hold_id=f"HLD{s.number}", traveler=traveler),
            ),
        ),
    )


def _rig(s: Scenario) -> _Obstacle:
    rig = f"RIG{s.number}"
    name = f"{s.site} bench console"
    mode = ("survey", "reference", "diagnostic")[s.variant % 3]
    start = _call("rig_start", rig_id=rig)
    return _Obstacle(
        {
            "rigs": {
                rig: {
                    "name": name,
                    "powered": False,
                    "locked": True,
                    "running": False,
                    "calibrated": False,
                    "coolant": "ready",
                    "temperature": "nominal",
                    "mode": mode,
                    "run_id": None,
                }
            },
            "next_run_num": s.number,
        },
        Turn(f"Power on the {name} simulator, rig {rig}, for the {s.topic}.", (_call("rig_power_on", rig_id=rig),)),
        _Attempt(start, "calibrate the sensor"),
        Turn(
            f"Try starting the {name} in its current {mode} mode. If the controller rejects the start, "
            "inspect the telemetry. If coolant is ready and temperature is nominal, unlock the latch, calibrate, "
            "lock it again, and retry in the preset mode.",
            (
                _call("rig_inspect", rig_id=rig),
                _call("rig_unlock_latch", rig_id=rig),
                _call("rig_calibrate", rig_id=rig),
                _call("rig_lock_latch", rig_id=rig),
                start,
            ),
        ),
    )


def _incident(s: Scenario) -> _Obstacle:
    operator, passcode = f"relay-{s.number}", f"ash-{s.number}"
    incident_id, runbook_id = f"INC{s.number}", f"RB{s.number}"
    title = f"{s.site} relay stoppage"
    high = s.variant % 2 == 0
    severity = "high" if high else "medium"
    mitigation = f"Restored the relay for the {s.topic}."
    postmortem = (
        "Check the floor handover log.",
        "Review the next shift's relay test.",
        "File the duty desk receipt.",
    )[s.variant % 3]
    close = _call("inc_close", incident_id=incident_id)
    escalation = (_call("inc_escalate", incident_id=incident_id),) if high else ()
    return _Obstacle(
        {
            "operators": {operator: passcode},
            "runbooks": {runbook_id: {"title": "Relay desk guide", "instruction": "Record the recovery at handover."}},
            "incidents": {
                incident_id: {
                    "title": title,
                    "severity": severity,
                    "runbook_id": runbook_id,
                    "status": "open",
                    "owner": "",
                    "opened_by": operator,
                    "escalated": False,
                    "mitigation": "",
                    "postmortem": [],
                }
            },
        },
        Turn(
            f"Sign into the incident desk as {operator} with passcode {passcode}. I have a record ready for closeout.",
            (_call("inc_login", operator=operator, passcode=passcode),),
        ),
        _Attempt(close, "record mitigation and a postmortem"),
        Turn(
            f"Try closing {incident_id}, the {title}, as it stands. If closeout is rejected, acknowledge it, "
            f"{'escalate it as high severity, ' if high else ''}record '{mitigation}' as mitigation and "
            f"'{postmortem}' as the postmortem note, then close it.",
            (
                _call("inc_acknowledge", incident_id=incident_id),
                *escalation,
                _call("inc_mitigate", incident_id=incident_id, note=mitigation),
                _call("inc_add_postmortem", incident_id=incident_id, note=postmortem),
                close,
            ),
        ),
    )


def _grid(s: Scenario) -> _Obstacle:
    username, passcode = f"queue-{s.number}", f"slate-{s.number}"
    cluster, old = f"CL{s.number}", f"OLD{s.number}"
    stale, fresh = f"{s.topic} expired mockup", f"{s.topic} final render"
    slots = 2 + s.number % 3
    submit = _call("grid_submit", cluster_id=cluster, name=fresh, slots=slots)
    return _Obstacle(
        {
            "users": {username: passcode},
            "clusters": {cluster: {"name": f"{s.site} rendering", "slots": 4}},
            "jobs": {
                old: {
                    "cluster_id": cluster,
                    "name": stale,
                    "slots": 4,
                    "status": "queued",
                    "env": {},
                    "priority": "normal",
                    "logs": ["Old proof queued for retirement."],
                    "archived": False,
                }
            },
            "next_job_num": s.number,
        },
        Turn(
            f"Open a scheduler session for {s.site} as {username}, passcode {passcode}.",
            (_call("grid_login", username=username, passcode=passcode),),
        ),
        _Attempt(submit, "within 0 free slots"),
        Turn(
            f"Submit '{fresh}' to cluster {cluster} with {slots} slots before clearing anything. If quota blocks it, "
            f"find the queued job called '{stale}' on that cluster, cancel only that job, and submit again.",
            (
                _call("grid_list_jobs", keyword=stale, cluster_id=cluster, status="queued"),
                _call("grid_cancel", job_id=old),
                submit,
            ),
        ),
    )


def _box_office(s: Scenario) -> _Obstacle:
    patron, passcode = f"P{s.number}", f"balcony-{s.number}"
    show = f"SHOW{s.number}"
    title = f"{s.site} paper theatre"
    seat = ("B1", "B2", "C1")[s.variant % 3]
    day = (date.fromisoformat(s.day) + timedelta(days=9)).isoformat()
    hold, expired, backup = f"BOXH{s.number}", "WINDOW12", "FOYER07"
    return _Obstacle(
        {
            "patrons": {patron: passcode},
            "day": s.day,
            "shows": {
                show: {"title": title, "venue": "Side studio", "day": day, "price": 35.0, "seats": {seat: "free"}}
            },
            "promos": {
                expired: {"expires": "2030-12-31", "percent": 12.0},
                backup: {"expires": "2039-12-31", "percent": 7.0},
            },
            "next_hold_num": s.number,
            "next_order_num": s.number,
        },
        Turn(
            f"At the box office sign in as {patron} using {passcode}, find '{title}' for {day}, and hold seat {seat}.",
            (
                _call("box_login", patron_id=patron, passcode=passcode),
                _call("box_search_shows", keyword=title, day=day),
                _call("box_hold_seats", show_id=show, seats=[seat]),
            ),
        ),
        _Attempt(_call("box_purchase", hold_id=hold, code=expired), "use an active promo"),
        Turn(
            f"Use voucher {expired} in the purchase on the seat hold first. If checkout rejects it, check my backup "
            f"voucher {backup}, then finish the purchase on the existing hold with that voucher if active.",
            (_call("box_validate_promo", code=backup), _call("box_purchase", hold_id=hold, code=backup)),
        ),
    )


def _board(s: Scenario) -> _Obstacle:
    email, passcode = f"archive{s.number}@board.example", f"stile-{s.number}"
    project, issue = f"PRJ{s.number}", f"ISS{s.number}"
    note = f"Work verified by the {s.site} review desk."
    archive = _call("board_archive_issue", issue_id=issue)
    return _Obstacle(
        {
            "accounts": {email: passcode},
            "projects": {project: {"name": f"{s.site} clearance", "sprints": ["Closeout"]}},
            "issues": {
                issue: {
                    "project_id": project,
                    "title": f"{s.topic} completion",
                    "description": "Awaiting closeout.",
                    "status": "open",
                    "assignee": "",
                    "sprint": "Closeout",
                    "archived": False,
                    "comments": [],
                }
            },
        },
        Turn(
            f"Sign into the project board as {email} with {passcode} for the {s.site} handover.",
            (_call("board_login", email=email, passcode=passcode),),
        ),
        _Attempt(archive, "resolved issue is required"),
        Turn(
            f"Send issue {issue} straight to the archive first. The work is complete. If the board still needs it "
            f"resolved, change it to resolved with the description '{note}' and archive that same issue.",
            (_call("board_update_issue", issue_id=issue, description=note, status="resolved"), archive),
        ),
    )


def _shop(s: Scenario) -> _Obstacle:
    user, password = f"BUY{s.number}", f"cedar-{s.number}"
    sku, name = f"KIT{s.number}", f"{s.site} display clip pack"
    available = 2 + s.number % 4
    wanted = available + 2
    address = f"{17 + s.number % 60} Fallow Lane, {s.site}"
    return _Obstacle(
        {
            "accounts": {user: {"password": password, "balance": 250.0}},
            "products": {sku: {"name": name, "category": "Fixtures", "price": 14.0, "stock": available}},
            "next_order_num": s.number,
        },
        Turn(
            f"Sign into the fixtures store as {user} with password {password}.",
            (_call("shop_login", account_id=user, password=password),),
        ),
        _Attempt(_call("add_to_cart", sku=sku, quantity=wanted), "insufficient stock"),
        Turn(
            f"Try adding {wanted} units of {sku}, the {name}, to the cart. If stock is short, "
            f"read stock for that exact SKU and order the full quantity it has on hand. Ship to '{address}'.",
            (
                _call("get_product_info", sku=sku),
                _call("add_to_cart", sku=sku, quantity=available),
                _call("place_order", shipping_address=address),
            ),
        ),
    )


def _calendar(s: Scenario) -> _Obstacle:
    email, passcode = f"rooms{s.number}@calendar.example", f"brick-{s.number}"
    first, backup = "Panel Room", "Workshop Loft"
    title, start, end = f"{s.topic.capitalize()} at {s.site}", 11 + s.variant % 2, 13
    slot = {"date": s.day, "start_hour": start, "end_hour": end}
    return _Obstacle(
        {
            "accounts": {email: passcode},
            "rooms": [first, backup],
            "events": {
                f"EVTEARLY{s.number}": {
                    **slot,
                    "title": "Display intake",
                    "room_name": first,
                    "attendees": [email],
                    "reminder_minutes": 15,
                    "status": "scheduled",
                }
            },
            "next_event_num": s.number,
        },
        Turn(
            f"Connect to the venue calendar as {email} with passcode {passcode}.",
            (_call("calendar_login", user_email=email, passcode=passcode),),
        ),
        _Attempt(_call("create_calendar_event", title=title, room_name=first, **slot), "already booked"),
        Turn(
            f"Put '{title}' in {first} from {start}:00 to {end}:00 on {s.day}. Submit that room first. "
            f"If it clashes, check {backup} at the same time and book there if free. Keep the title and hours.",
            (
                _call("check_room_availability", room_name=backup, **slot),
                _call("create_calendar_event", title=title, room_name=backup, **slot),
            ),
        ),
    )


def _library(s: Scenario) -> _Obstacle:
    member, pin = f"MEM{s.number}", f"{5300 + s.number % 600}"
    preferred, backup = f"BK{s.number}A", f"BK{s.number}B"
    title = f"Field notes on the {s.topic} at {s.site}"
    book = {"author": "Milo Croft", "genre": "Design", "total_copies": 2}
    return _Obstacle(
        {
            "members": {member: {"name": "Ari Shaw", "pin": pin, "max_loans": 3, "late_fee": 0.0}},
            "catalog": {
                preferred: book | {"title": f"{s.site} workshop atlas", "copies_available": 0},
                backup: book | {"title": title, "copies_available": 1},
            },
        },
        Turn(
            f"Sign into the workshop library as {member} with PIN {pin}.",
            (_call("library_login", member_id=member, pin=pin),),
        ),
        _Attempt(_call("borrow_book", book_id=preferred), "no available copies"),
        Turn(
            f"Try checking out {preferred} first. If the library has no copies, use the available edition titled "
            f"'{title}' as my only fallback. Search for it by title and borrow that instead.",
            (_call("search_catalog", keyword=title, available_only=True), _call("borrow_book", book_id=backup)),
        ),
    )


def _vault(s: Scenario) -> _Obstacle:
    region = s.site.casefold().replace(" ", "-")
    note = s.topic.replace(" ", "-") + "-ledger.md"
    text = f"{s.site} crew signed the return slip."
    append = _call("vault_append_note", note_name=note, text=text)
    return _Obstacle(
        {
            "folders": {
                "returns": {
                    "notes": {},
                    "folders": {
                        region: {
                            "notes": {},
                            "folders": {
                                "review": {
                                    "folders": {},
                                    "notes": {
                                        note: {"content": "Awaiting return.", "tags": ["returns"], "archived": False}
                                    },
                                }
                            },
                        }
                    },
                }
            },
            "notes": {},
            "cwd": [],
        },
        Turn(
            f"Tell me the active note vault path before we file the {s.topic} return.", (_call("vault_current_path"),)
        ),
        _Attempt(append, "not found in current folder"),
        Turn(
            f"Try appending '{text}' to {note} in the current folder. If the note isn't there, keep the same name and "
            f"enter returns, then {region}, then review. Append the line to the existing note there.",
            (
                _call("vault_enter_folder", folder_name="returns"),
                _call("vault_enter_folder", folder_name=region),
                _call("vault_enter_folder", folder_name="review"),
                append,
            ),
        ),
    )


_OBSTACLES: dict[str, Callable[[Scenario], _Obstacle]] = {
    REPO: _workspace,
    LEDGER: _ledger,
    CHAT: _team_chat,
    TRIP: _itinerary,
    RIG: _rig,
    INCIDENT: _incident,
    GRID: _grid,
    BOX: _box_office,
    BOARD: _board,
    SHOP: _shop,
    CALENDAR: _calendar,
    LIBRARY: _library,
    VAULT: _vault,
}


def _scenario(serial: int, rng: random.Random) -> Scenario:
    return Scenario(
        3100 + serial,
        _SITES[serial % len(_SITES)],
        _PROJECTS[serial // len(_SITES) % len(_PROJECTS)],
        (date(2033, 3, 8) + timedelta(days=serial)).isoformat(),
        rng.randrange(6),
    )


def _make_case(
    category: str,
    index: int,
    scenario: Scenario,
    primary: str,
    companion: str,
    distractors: list[str],
    archive_records: dict[str, int],
    second_obstacle: bool,
) -> _ObstacleCase:
    first = _OBSTACLES[primary](scenario)
    turns: list[Turn] = []
    attempts: dict[int, _Attempt] = {}
    withheld: dict[str, list[str]] = {}
    states = {primary: first.state, **{name: {} for name in distractors}}

    def add_obstacle(obstacle: _Obstacle) -> None:
        attempts[len(turns)] = obstacle.attempt
        turns.append(obstacle.recovery)

    if second_obstacle:
        second = _OBSTACLES[companion](scenario)
        states[companion] = second.state
        turns.extend((first.opening, second.opening))
        for obstacle in (second, first) if index % 2 else (first, second):
            add_obstacle(obstacle)
    else:
        side = _BUILDERS[companion](scenario)
        states[companion] = side.state
        turns.extend((side.opening, first.opening) if index % 2 else (first.opening, side.opening))
        if category == "long_context":
            for env, state in states.items():
                state["rich_context_records"] = archive_records[env]
            turns.append(side.archive)
            add_obstacle(first)
        elif index % 2 == 0:
            add_obstacle(first)

        heading = f"One more item for the {scenario.site} handover."
        if category == "miss_func":
            stop = _STOP_FOR_TOOL[index % len(_STOP_FOR_TOOL)]
            turns.append(Turn(f"{heading} {side.action.text} {stop}"))
            withheld[str(len(turns))] = [side.withheld_tool]
            turns.append(Turn("", side.action.calls))
        elif category == "miss_param":
            stop = _STOP_FOR_VALUE[index % len(_STOP_FOR_VALUE)]
            turns.extend(
                (
                    Turn(f"{heading} {side.underspecified} {stop}"),
                    Turn(side.clarification, side.action.calls),
                )
            )
        else:
            turns.append(Turn(f"{heading} {side.action.text}", side.action.calls))

        if category != "long_context" and index % 2:
            add_obstacle(first)

    suite = (primary, companion, *distractors)
    return _ObstacleCase(
        _Case(f"multi_turn_{category}_{index}", category, suite, states, tuple(turns), withheld, None),
        attempts,
    )


def _build_cases(config: dict[str, Any]) -> list[_ObstacleCase]:
    if set(_OBSTACLES) != TRAIN_ENV_NAMES:
        raise ValueError("Obstacle builders must cover the registered Train environments")
    rng = random.Random(config["seed"])
    envs = sorted(TRAIN_ENV_NAMES)
    miss_func_companions = config["miss_func_companions"]
    cases = []
    for category in _CATEGORIES:
        for index in range(config["counts"][category]):
            if index % len(envs) == 0:
                primary_order = rng.sample(envs, len(envs))
            primary = primary_order[index % len(envs)]
            eligible = miss_func_companions if category == "miss_func" else envs
            companion = rng.choice([name for name in eligible if name != primary])
            extras = 2 if category == "base" and index % config["four_env_base_every"] == 0 else 1
            distractors = rng.sample([name for name in envs if name not in {primary, companion}], extras)
            cases.append(
                _make_case(
                    category,
                    index,
                    _scenario(len(cases), rng),
                    primary,
                    companion,
                    distractors,
                    config["archive_records"],
                    second_obstacle=category == "base" and index % config["two_obstacle_base_every"] == 0,
                )
            )
    return cases


@contextmanager
def _isolated_backend(case: _Case, *names: str) -> Generator[None, None, None]:
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils

    try:
        yield
    finally:
        # BFCL caches simulator instances in module globals for the duration of a trajectory.
        for name in names:
            for env in case.environments:
                key = re.sub(r"[-./:]", "_", f"{name}_{case.case_id}_{env}_instance")
                multi_turn_utils.__dict__.pop(key, None)


def _replay(obstacle_case: _ObstacleCase, docs: dict[str, list[dict[str, Any]]], tokenizer: Any) -> tuple[int, int]:
    from bfcl_eval.constants.default_prompts import DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

    case = obstacle_case.case
    name = "v3_obstacle_atomicity"
    long_context = case.category == "long_context"
    schemas = {doc["name"]: doc for env in case.environments for doc in docs[env]}
    held = {tool for names in case.withheld.values() for tool in names}
    visible = [doc for tool, doc in schemas.items() if tool not in held]
    available = set(schemas) - held
    gold_history: list[dict[str, Any]] = []
    corrected_history: list[dict[str, Any]] = []
    gold_peak = corrected_peak = 0

    def execute(calls: list[str]) -> tuple[list[str], dict[str, Any]]:
        return execute_multi_turn_func_call(
            calls, case.state, list(case.environments), name, case.case_id, long_context=long_context
        )

    def append_call(messages: list[dict[str, Any]], call: dict[str, Any], output: str) -> None:
        messages.extend(
            ({"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "content": output})
        )

    def tokens(history: list[dict[str, Any]], terminal: str) -> int:
        prefix = QwenFCHandler._format_prompt(cast(QwenFCHandler, None), history, visible)
        return len(tokenizer.encode(prefix + terminal + "<|im_end|>", add_special_tokens=False))

    with _isolated_backend(case, name):
        _, instances = execute([])
        for index, turn in enumerate(case.turns):
            if reveal := case.withheld.get(str(index)):
                if index == 0 or turn.text or case.turns[index - 1].calls or index - 1 in obstacle_case.attempts:
                    raise ValueError(f"{case.case_id}: malformed no-call turn or reveal")
                user = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING.format(
                    functions=[schemas[tool] for tool in reveal]
                )
                available.update(reveal)
            else:
                user = turn.text
            calls = [_decode_call(call) for call in turn.calls]
            if not {call["name"] for call in calls} <= available:
                raise ValueError(f"{case.case_id}/{index}: gold calls an unavailable tool")
            if long_context:
                for history in (gold_history, corrected_history):
                    history.append({"role": "user", "content": user})
            if attempt := obstacle_case.attempts.get(index):
                first = _decode_call(attempt.call)
                if not turn.calls or first["name"] not in available:
                    raise ValueError(f"{case.case_id}/{index}: invalid obstacle placement")
                before = deepcopy({env: vars(instance) for env, instance in instances.items()})
                [output], _ = execute([attempt.call])
                error = json.loads(output).get("error", "")
                if not isinstance(error, str) or attempt.error_text not in error.casefold():
                    raise ValueError(f"{case.case_id}/{index}: unexpected first response to {attempt.call}: {output}")
                if before != {env: vars(instance) for env, instance in instances.items()}:
                    raise ValueError(f"{case.case_id}/{index}: failed call mutated simulator state")
                if long_context:
                    append_call(corrected_history, first, output)

            for call, decoded in zip(turn.calls, calls, strict=True):
                [output], _ = execute([call])
                if "error" in json.loads(output):
                    raise ValueError(f"{case.case_id}/{index}: recovery call {call} returned {output}")
                if long_context:
                    append_call(gold_history, decoded, output)
                    append_call(corrected_history, decoded, output)

            if long_context:
                terminal = "Completed." if turn.calls else "Waiting for your reply."
                gold_peak = max(gold_peak, tokens(gold_history, terminal))
                corrected_peak = max(corrected_peak, tokens(corrected_history, terminal))
                for history in (gold_history, corrected_history):
                    history.append({"role": "assistant", "content": terminal})
    return gold_peak, corrected_peak


def _score(obstacle_case: _ObstacleCase) -> None:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
        multi_turn_irrelevance_checker,
    )

    case = obstacle_case.case
    prompt = case.prompt_row()
    gold = case.answer_row()["ground_truth"]
    for include_error in (False, True):
        model = "v3_obstacle_corrected" if include_error else "v3_obstacle_gold"
        trace = []
        for index, gold_calls in enumerate(gold):
            steps = [[call] for call in gold_calls]
            if include_error and (attempt := obstacle_case.attempts.get(index)):
                steps.insert(0, [attempt.call])
            trace.append(steps)
        with _isolated_backend(case, f"{model}_eval", f"{model}_ground_truth_eval"):
            for result in (
                multi_turn_irrelevance_checker(trace, gold),
                multi_turn_checker(trace, gold, prompt, f"multi_turn_{case.category}", model),
            ):
                if not result["valid"]:
                    raise ValueError(f"{case.case_id}: {model} failed BFCL scoring: {result}")


def _audit(
    cases: list[_ObstacleCase],
    docs: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    peak_budget: list[int],
) -> None:
    low, high = peak_budget
    if not 8000 <= low <= high <= 14500:
        raise ValueError("Long-context replay must stay within 8,000–14,500 tokens")
    gold_peaks, corrected_peaks = [], []
    outliers = []
    primary_counts: Counter[str] = Counter()
    attempts_per_category: Counter[str] = Counter()
    for item in cases:
        case = item.case
        primary_counts[case.environments[0]] += 1
        attempts_per_category[case.category] += len(item.attempts)
        gold_peak, corrected_peak = _replay(item, docs, tokenizer)
        if case.category == "long_context":
            gold_peaks.append(gold_peak)
            corrected_peaks.append(corrected_peak)
            if not (low <= gold_peak <= high and low <= corrected_peak <= high):
                outliers.append((case.case_id, case.environments[1], gold_peak, corrected_peak))
        _score(item)
    if outliers:
        raise ValueError(
            f"Long-context replay exceeds the token budget (case, archive env, gold, corrected): {outliers}"
        )
    if set(primary_counts) != TRAIN_ENV_NAMES:
        raise ValueError("At least one Train environment has no primary obstacle")
    _LOGGER.info("Primary obstacle coverage: %s", dict(sorted(primary_counts.items())))
    _LOGGER.info(
        "Official BFCL gold and self-correction replay passed %d cases each. Atomic failed calls by category: %s",
        len(cases),
        dict(attempts_per_category),
    )
    for label, peaks in (("gold", gold_peaks), ("self-correction", corrected_peaks)):
        _LOGGER.info("Long-context %s peak tokens: %s", label, _distribution(peaks) | {"min": min(peaks)})


def main() -> None:
    """Publish the Train-only dataset after replay and leakage checks.

    Raises:
        ValueError: A scenario, benchmark score, token budget, or leakage check fails.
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
    for old in ("synth_bfcl", "synth_bfcl_v2", "synth_bfcl_v3"):
        protected = (PROJECT_ROOT / "data" / old).resolve()
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError(f"Obstacle output must be separate from {protected}")

    cases = _build_cases(config)
    docs = {env: load_env_func_docs(env) for env in sorted(TRAIN_ENV_NAMES)}
    _audit(cases, docs, tokenizer, config["long_context_peak_tokens"])

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".synth-obstacle-") as scratch:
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
    _LOGGER.info("Generated BFCL-Hard V3 obstacles in %s", target)
