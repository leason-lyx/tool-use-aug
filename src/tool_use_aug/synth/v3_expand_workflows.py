"""Author expansion workflows and data-dependent handoffs across Train APIs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta

from tool_use_aug.synth.generate_v2 import _decode_call
from tool_use_aug.synth.generate_v3 import _BUILDERS, _LINKED_BUILDERS
from tool_use_aug.synth.generate_v3_obstacle import _Attempt
from tool_use_aug.synth.hard_workflows import BOARD, LIBRARY, SHOP, Handoff, Scenario, Turn, Workflow
from tool_use_aug.synth.v3_workflows import BOX, GRID, INCIDENT, LEDGER, RIG, TRIP, _call

BIO = "BioBenchAPI"
DOCK = "ShipDockAPI"
POWER = "EnergyGridAPI"
STUDIO = "MediaStudioAPI"
DOCKET = "LegalDocketAPI"


@dataclass(frozen=True)
class ExpansionWorkflow:
    """A regular workflow and an optional attempt before its recovery sequence."""

    workflow: Workflow
    attempt: _Attempt
    obstacle_prompt: str


def _bio(s: Scenario) -> ExpansionWorkflow:
    operator, passcode = f"bench{s.number}", f"tint-{s.number}"
    primary, child, lot = f"REF{s.number}", f"CARD{s.number}", f"LOT{s.number}A"
    stock = f"{s.site} color-reference card"
    label = f"{s.topic} check card"
    result = f"QC{s.number}"
    state = {
        "users": {operator: passcode},
        "samples": {primary: {"label": stock, "phase": "stock", "quarantined": False, "release_code": ""}},
        "reagents": {
            lot: {"label": "Amber color indicator", "status": "ready"},
            f"LOT{s.number}B": {"label": "Slate color indicator", "status": "ready"},
        },
        "next_sample_num": s.number,
        "next_result_num": s.number,
    }
    incubate = _call("bio_incubate", sample_id=child)
    process = (
        _call("bio_centrifuge", sample_id=child),
        incubate,
        _call("bio_check_reagent", reagent_id=lot),
        _call("bio_run_assay", sample_id=child, reagent_id=lot),
    )
    instructions = f"Check that indicator lot {lot} is ready and use it to record the simulated color assay."
    return ExpansionWorkflow(
        Workflow(
            state,
            Turn(
                f"Sign into the training workbench as {operator} with {passcode}. Look up '{stock}' and split one inert "
                f"child record labeled '{label}'.",
                (
                    _call("bio_login", operator=operator, passcode=passcode),
                    _call("bio_list_samples", keyword=stock),
                    _call("bio_split_aliquot", sample_id=primary, label=label),
                ),
            ),
            Turn(f"Record separation and then incubation for that virtual child. {instructions}", process),
            Turn(
                "Log the QC reading we just made with the disposition review.",
                (_call("bio_log_qc", result_id=result, disposition="review"),),
            ),
            Turn("Pull the full historical workbench QC register for my comparison.", (_call("bio_audit"),)),
            "bio_run_assay",
            "Record separation and incubation on that virtual child and run the color assay after checking the indicator. "
            "I still need to choose the exact indicator lot.",
            f"Use lot {lot}. Proceed with the preparation, readiness check and assay now.",
            Handoff("QC result ID from the simulated color assay", result),
        ),
        _Attempt(incubate, "requires the separated phase"),
        f"Try recording incubation for the virtual child straight away. If the simulator rejects the phase, record "
        f"separation first and retry incubation. {instructions}",
    )


def _dock(s: Scenario) -> ExpansionWorkflow:
    operator, passcode = f"pier{s.number}", f"fender-{s.number}"
    vessel, cargo = f"SHIP{s.number}", f"CARGO{s.number}"
    name = f"{s.site} packet vessel"
    berth = ("Pier Linen", "Pier Flint")[s.variant % 2]
    crane, release = "Hoist Seven", f"customs-{s.number}"
    movement = f"MOVE{s.number}"
    state = {
        "operators": {operator: passcode},
        "vessels": {vessel: {"name": name, "day": s.day, "berth": "", "crane": "", "capacity": 3}},
        "berths": {berth: {"cranes": [crane, "Hoist Two"]}},
        "containers": {
            cargo: {"label": f"{s.topic} consignment", "hold": True, "clearance": release, "location": "yard"}
        },
        "next_movement_num": s.number,
    }
    load = _call("dock_load_container", vessel_id=vessel, container_id=cargo)
    process = (
        _call("dock_check_customs", container_id=cargo),
        _call("dock_clear_customs", container_id=cargo, release_code=release),
        load,
    )
    return ExpansionWorkflow(
        Workflow(
            state,
            Turn(
                f"Open the terminal session as {operator} with {passcode}. Find '{name}' on {s.day}, berth it at "
                f"{berth}, and assign {crane}.",
                (
                    _call("dock_login", operator=operator, passcode=passcode),
                    _call("dock_list_vessels", keyword=name, day=s.day),
                    _call("dock_assign_berth", vessel_id=vessel, berth=berth),
                    _call("dock_allocate_crane", vessel_id=vessel, crane=crane),
                ),
            ),
            Turn(
                f"Check the customs hold on {cargo}. Record authorized release {release}, then load it onto the vessel.",
                process,
            ),
            Turn(
                "Show the current onboard manifest of the vessel we just loaded.",
                (_call("dock_manifest", vessel_id=vessel),),
            ),
            Turn("Retrieve the complete terminal archive of berth and cargo records.", (_call("dock_audit"),)),
            "dock_load_container",
            f"Check customs and load {cargo} onto our vessel after recording the release. I have yet to give you the release reference.",
            f"The release reference is {release}. Check the hold, record the release, and load now.",
            Handoff("cargo movement reference returned by the terminal", movement),
        ),
        _Attempt(load, "remains on customs hold"),
        f"Try loading container {cargo} onto the assigned vessel now. If the terminal rejects it on customs grounds, "
        f"check the hold, record the approved release {release}, and retry the same load.",
    )


def _power(s: Scenario) -> ExpansionWorkflow:
    operator, passcode = f"sim{s.number}", f"circuit-{s.number}"
    station, name = f"SIM{s.number}", f"{s.site} model feeder"
    permit, receipt = f"permit-{s.number}", f"DISP{s.number}"
    units = 3 + s.variant % 4
    direction = ("charge", "discharge")[s.variant % 2]
    station_arg = {"station_id": station}
    dispatch = _call(f"power_{direction}", **station_arg, units=units)
    state = {
        "operators": {operator: passcode},
        "stations": {
            station: {
                "name": name,
                "breaker_closed": False,
                "authorized": False,
                "ticket": permit,
                "stored": 12,
                "capacity": 24,
                "reserve": 4,
                "feeders": [6, 4],
                "feeder_limit": 8,
            }
        },
        "next_dispatch_num": s.number,
    }
    process = (
        _call("power_breaker_status", **station_arg),
        _call("power_authorize", **station_arg, ticket=permit),
        _call("power_close_breaker", **station_arg),
        dispatch,
    )
    return ExpansionWorkflow(
        Workflow(
            state,
            Turn(
                f"Sign into the grid simulator as {operator} with {passcode}. Find '{name}' and display the evening tariff.",
                (
                    _call("power_login", operator=operator, passcode=passcode),
                    _call("power_list_substations", keyword=name),
                    _call("power_tariff", period="evening"),
                ),
            ),
            Turn(
                f"Read the virtual breaker's status. Validate training permit {permit} at the interlock and close the "
                f"virtual breaker. Then {direction} {units} training units.",
                process,
            ),
            Turn(
                "At that same training substation, set the feeder load to five units each and show the current battery level.",
                (
                    _call("power_balance_feeders", **station_arg, first=5, second=5),
                    _call("power_battery_status", **station_arg),
                ),
            ),
            Turn(
                "Retrieve the historical dispatch telemetry without a filter for the simulator review.",
                (_call("power_audit"),),
            ),
            f"power_{direction}",
            f"Read the virtual breaker status, validate permit {permit} and close the breaker before a {direction}. "
            "I still need to confirm the exact whole-unit amount.",
            f"Use exactly {units} training units. Do the entire interlock and dispatch sequence now.",
            Handoff("dispatch receipt ID from the simulator", receipt),
        ),
        _Attempt(dispatch, "requires a closed simulated breaker"),
        f"First try the {direction} of {units} units in the simulator. If the virtual breaker blocks it, inspect its "
        f"status, validate training permit {permit}, close the virtual breaker, and try the same dispatch again.",
    )


def _studio(s: Scenario) -> ExpansionWorkflow:
    editor, passcode = f"editor{s.number}", f"splice-{s.number}"
    project, asset, job = f"PROJ{s.number}", f"CLIP{s.number}", f"RENDER{s.number}"
    name = f"{s.site} {s.topic} take"
    codec, kind = ("h264", "video") if s.variant % 2 else ("wav", "audio")
    start, end = 2 + s.variant, 18 + s.variant
    output = f"Review cut {s.number}"
    state = {
        "users": {editor: passcode},
        "projects": {project: {"name": f"{s.topic} reel", "lock_owner": None}},
        "assets": {asset: {"project_id": project, "name": name, "duration": 40, "kind": kind, "audio_target": None}},
        "next_render_num": s.number,
    }
    lock = _call("studio_acquire_render_lock", project_id=project)
    render = _call("studio_submit_render", project_id=project, asset_id=asset, codec=codec, output_name=output)
    return ExpansionWorkflow(
        Workflow(
            state,
            Turn(
                f"Use {editor} and passcode {passcode} at the studio. In project {project}, find just '{name}', trim "
                f"it from second {start} through the exclusive endpoint {end}, and normalize to -16 LUFS.",
                (
                    _call("studio_login", editor=editor, passcode=passcode),
                    _call("studio_list_assets", project_id=project, keyword=name),
                    _call("studio_trim_clip", asset_id=asset, start=start, end=end),
                    _call("studio_normalize_audio", asset_id=asset, target=-16),
                ),
            ),
            Turn(
                f"Acquire the render lock on this project and submit that clip using {codec} under the exact export name '{output}'.",
                (lock, render),
            ),
            Turn(
                "Read the submitted job's status and release my project render lock.",
                (_call("studio_render_status", job_id=job), _call("studio_release_render_lock", project_id=project)),
            ),
            Turn(
                "Open the studio's entire history of edits and render submissions for the delivery review.",
                (_call("studio_audit"),),
            ),
            "studio_submit_render",
            f"Acquire the project render lock and export the prepared clip with {codec}. I will supply the exact export name.",
            f"Use '{output}' as the export name. Acquire the lock and queue the export now.",
            Handoff("render job ID created for the studio export", job),
        ),
        _Attempt(render, "must hold the project render lock"),
        f"Try submitting the prepared clip with {codec} under the name '{output}' first. If the studio rejects the "
        "export for lack of a lock, acquire the project render lock and submit the same export again.",
    )


def _docket(s: Scenario) -> ExpansionWorkflow:
    attorney, passcode = f"counsel{s.number}", f"receipt-{s.number}"
    matter, exhibit, filing = f"MAT{s.number}", f"EX{s.number}", f"FILE{s.number}"
    title = f"{s.site} {s.topic} review"
    brief = f"{s.topic.capitalize()} filing {s.number}"
    opened = (date.fromisoformat(s.day) - timedelta(days=3)).isoformat()
    summary = f"The {s.site} record confirms receipt of the display."
    state = {
        "attorneys": {attorney: passcode},
        "matters": {matter: {"title": title, "owner": attorney, "opened": opened, "filing_days": 10}},
        "exhibits": {
            exhibit: {
                "matter_id": matter,
                "title": "Review exhibit",
                "source": "mock-exhibit",
                "tags": [],
                "privileged": True,
                "public_summary": "",
            }
        },
        "day": s.day,
        "next_filing_num": s.number,
        "next_exhibit_num": s.number + 1,
    }
    file = _call("docket_file_brief", matter_id=matter, exhibit_id=exhibit, title=brief)
    process = (
        _call("docket_review_privilege", exhibit_id=exhibit),
        _call("docket_record_redaction", exhibit_id=exhibit, public_summary=summary),
        file,
    )
    return ExpansionWorkflow(
        Workflow(
            state,
            Turn(
                f"Sign in at the fictional docket as {attorney} with {passcode}. Find the matter '{title}', "
                "check its deadline, and list its exhibits.",
                (
                    _call("docket_login", attorney=attorney, passcode=passcode),
                    _call("docket_search_matters", keyword=title),
                    _call("docket_deadline", matter_id=matter),
                    _call("docket_list_exhibits", matter_id=matter),
                ),
            ),
            Turn(
                f"Review privilege on the listed exhibit. Record this approved public summary verbatim: '{summary}' "
                f"Then file '{brief}' in that matter with the cleared exhibit.",
                process,
            ),
            Turn(
                "Show the filing receipts for the matter after our submission.",
                (_call("docket_list_filings", matter_id=matter),),
            ),
            Turn("Retrieve the full public historical docket audit for comparison.", (_call("docket_audit"),)),
            "docket_file_brief",
            f"Check privilege on the listed exhibit and clear it before filing '{brief}'. I am still choosing the approved public wording.",
            f"The approved public wording is '{summary}' Complete the review, clearance and filing now.",
            Handoff("receipt ID of the brief filed in the fictional docket", filing),
        ),
        _Attempt(file, "needs an approved public summary"),
        f"Try filing '{brief}' with the listed exhibit as it stands. If privilege clearance blocks it, review the exhibit, "
        f"record the approved public summary '{summary}' and submit the same brief again.",
    )


_PRIMARY = {BIO: _bio, DOCK: _dock, POWER: _power, STUDIO: _studio, DOCKET: _docket}


def build_primary(environment: str, scenario: Scenario) -> ExpansionWorkflow:
    """Build an expansion scenario with a normal and error-first route.

    Args:
        environment: One of the five expansion simulators.
        scenario: Shared case identifiers, date, and theme.

    Returns:
        Authored workflow and a recoverable first attempt.
    """
    return _PRIMARY[environment](scenario)


def _existing_companion(env: str, s: Scenario, handoff: Handoff) -> Workflow:
    if env in _LINKED_BUILDERS:
        return _LINKED_BUILDERS[env](s, handoff=handoff)

    flow = _BUILDERS[env](s)
    source, value = handoff.description, handoff.value
    prefix = "Review reference "
    reference = prefix + value
    if env == LIBRARY:
        book, title = f"REFBOOK{s.number}", f"Review register {value}"
        flow.state["catalog"][book] = {
            "title": title,
            "author": "Venue Records Desk",
            "genre": "Community Reference",
            "copies_available": 1,
            "total_copies": 1,
        }
        turn = Turn(
            f"Find the available Community Reference volume titled 'Review register ' followed by the {source}, "
            "and check out that exact copy.",
            (
                _call("search_catalog", keyword=title, genre="Community Reference", available_only=True),
                _call("borrow_book", book_id=book),
            ),
        )
    elif env == BOARD:
        project = next(iter(flow.state["projects"]))
        project_name = flow.state["projects"][project]["name"]
        title = f"{s.topic.capitalize()} receipt review"
        turn = Turn(
            f"Open an issue called '{title}' in the project '{project_name}'. Give it the description "
            f"'{prefix}' followed by the {source}.",
            (_call("board_create_issue", project_id=project, title=title, description=reference),),
        )
    elif env == SHOP:
        sku, item = next(iter(flow.state["products"].items()))
        address = f"Receiving desk, {s.site}, reference "
        turn = Turn(
            f"In Field Kits, look up '{item['name']}' at $30 or less and add one to the cart. "
            f"Place the order to '{address}' followed by the {source}.",
            (
                _call("search_products", keyword=item["name"], category="Field Kits", max_price=30.0),
                _call("add_to_cart", sku=sku, quantity=1),
                _call("place_order", shipping_address=address + value),
            ),
        )
    elif env == LEDGER:
        account, row = next((key, item) for key, item in flow.state["accounts"].items() if not item["frozen"])
        amount = 8 + s.variant
        turn = Turn(
            f"Post a {amount} EUR handling expense to '{row['name']}'. Use the memo '{prefix}' followed by the {source}.",
            (_call("ledger_expense", account_id=account, amount=amount, memo=reference),),
        )
    elif env == TRIP:
        stay = bool(flow.state["stays"])
        label = "lodging" if stay else "route"
        search = "trip_search_stays" if stay else "trip_search_routes"
        hold = "trip_hold_room" if stay else "trip_hold_seat"
        option, row = next(iter(flow.state["stays" if stay else "routes"].items()))
        turn = Turn(
            f"Find {label} '{row['name']}' for {s.day} and hold {'one room' if stay else 'one seat'}. Confirm for "
            f"the desk group under the traveler label '{prefix}' followed by the {source}.",
            (
                _call(search, keyword=row["name"], day=s.day),
                _call(hold, option_id=option, quantity=1),
                _call("trip_confirm", hold_id=f"HLD{flow.state['next_hold_num']}", traveler=reference),
            ),
        )
    elif env == RIG:
        old, row = next(iter(flow.state["rigs"].items()))
        linked = f"RIG-{value}"
        flow.state["rigs"][linked] = row | {"name": reference}
        flow = replace(
            flow,
            opening=Turn(
                f"Show standby readings for the training console {old} before the review.",
                (_call("rig_inspect", rig_id=old),),
            ),
        )
        turn = Turn(
            f"List the training consoles and then inspect the one named '{prefix}' followed by the {source}.",
            (_call("rig_list"), _call("rig_inspect", rig_id=linked)),
        )
    elif env == INCIDENT:
        book, row = next(iter(flow.state["runbooks"].items()))
        turn = Turn(
            f"Find '{row['title']}' in the runbook index. Use it to open a low-severity review ticket named "
            f"'{prefix}' followed by the {source}.",
            (
                _call("inc_search_runbooks", keyword=row["title"]),
                _call("inc_open", title=reference, severity="low", runbook_id=book),
            ),
        )
    elif env == GRID:
        cluster, row = next(iter(flow.state["clusters"].items()))
        turn = Turn(
            f"On '{row['name']}', submit a one-slot review job named '{prefix}' followed by the {source}.",
            (_call("grid_submit", cluster_id=cluster, name=reference, slots=1),),
        )
    elif env == BOX:
        show, row = next(iter(flow.state["shows"].items()))
        code = f"DESK-{value}"
        flow.state["promos"][code] = {"expires": "2040-12-31", "percent": 5.0}
        turn = Turn(
            f"Find '{row['title']}' on {row['day']} and hold A1. Check the voucher made from 'DESK-' followed by the "
            f"{source} and use it to purchase that hold if active.",
            (
                _call("box_search_shows", keyword=row["title"], day=row["day"]),
                _call("box_hold_seats", show_id=show, seats=["A1"]),
                _call("box_validate_promo", code=code),
                _call("box_purchase", hold_id=f"BOXH{flow.state['next_hold_num']}", code=code),
            ),
        )
    else:
        raise ValueError(f"No authored expansion handoff for {env}")
    return replace(flow, action=turn)


def _new_companion(env: str, s: Scenario, handoff: Handoff) -> Workflow:
    flow = build_primary(env, s).workflow
    source, value = handoff.description, handoff.value
    prefix = "Review reference "
    reference = prefix + value
    login = _decode_call(flow.opening.calls[0])["arguments"]
    if env == BIO:
        opening = Turn(
            f"Open the workbench catalog as {login['operator']} with {login['passcode']}.",
            flow.opening.calls[:1],
        )
        action = Turn(
            f"Register an inert color-reference card labeled '{prefix}' followed by the {source}.",
            (_call("bio_register_sample", label=reference),),
        )
    elif env == DOCK:
        vessel, row = next(iter(flow.state["vessels"].items()))
        berth = next(iter(flow.state["berths"]))
        row["name"] = reference
        opening = Turn(
            f"Open the terminal schedule as {login['operator']} with {login['passcode']}.",
            flow.opening.calls[:1],
        )
        action = Turn(
            f"Find the vessel named '{prefix}' followed by the {source} in the {s.day} schedule and berth it "
            f"at {berth}.",
            (
                _call("dock_list_vessels", keyword=reference, day=s.day),
                _call("dock_assign_berth", vessel_id=vessel, berth=berth),
            ),
        )
    elif env == POWER:
        flow.state["tariffs"] = {"evening": 21, reference: 18}
        opening = Turn(
            f"Sign into the tariff simulator as {login['operator']} with {login['passcode']}.",
            flow.opening.calls[:1],
        )
        action = Turn(
            f"At the tariff desk, look up the exact simulated period named '{prefix}' followed by the {source}.",
            (_call("power_tariff", period=reference),),
        )
    elif env == STUDIO:
        opening = flow.opening
        export = _decode_call(flow.action.calls[-1])["arguments"]
        export["output_name"] = reference
        action = Turn(
            f"Take the studio render lock and queue the prepared clip using {export['codec']}. For the export name, "
            f"use '{prefix}' followed by the {source}.",
            (*flow.action.calls[:-1], _call("studio_submit_render", **export)),
        )
    elif env == DOCKET:
        opening = flow.opening
        matter = next(iter(flow.state["matters"]))
        action = Turn(
            f"Upload a public exhibit to that fictional matter. Give it the title '{prefix}' followed by the {source}. "
            "Use source reference 'review-attachment'.",
            (
                _call(
                    "docket_upload_exhibit",
                    matter_id=matter,
                    title=reference,
                    source="review-attachment",
                    privileged=False,
                ),
            ),
        )
    else:
        raise ValueError(f"No expansion companion workflow for {env}")
    return replace(flow, opening=opening, action=action)


def build_companion(environment: str, scenario: Scenario, handoff: Handoff) -> Workflow:
    """Build a companion workflow that consumes an earlier result.

    Args:
        environment: A Train simulator distinct from the result producer.
        scenario: Shared case identifiers, date, and theme.
        handoff: Reference produced by a successful primary tool call.

    Returns:
        Companion state with a setup stage and an action that uses the reference.
    """
    if environment in _PRIMARY:
        return _new_companion(environment, scenario, handoff)
    return _existing_companion(environment, scenario, handoff)
