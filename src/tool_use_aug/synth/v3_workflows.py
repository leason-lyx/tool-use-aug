"""Fixture-backed, precondition-rich workflows for the BFCL-Hard V3 case bank."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from typing import Any

from tool_use_aug.synth.hard_workflows import Handoff, Scenario, Turn, Workflow, calendar_workflow

REPO = "RepoWorkspaceAPI"
LEDGER = "LedgerCalcAPI"
CHAT = "TeamChatAPI"
TRIP = "ItineraryDeskAPI"
RIG = "LabRigAPI"
INCIDENT = "IncidentDeskAPI"
GRID = "ComputeGridAPI"
BOX = "BoxOfficeAPI"
CAMPUS = "CampusLabAPI"


def _call(tool: str, /, **args: Any) -> str:
    return f"{tool}({', '.join(f'{key}={value!r}' for key, value in args.items())})"


def linked_calendar_workflow(s: Scenario, *, handoff: Handoff) -> Workflow:
    """Schedule a review named for a record created in another environment.

    Args:
        s: Shared scenario details.
        handoff: Earlier tool identifier to include in the meeting title.

    Returns:
        Calendar state and stages for checking the room and scheduling the review.
    """
    workflow = calendar_workflow(s)
    room = "Lantern Room"
    title_prefix = f"{s.site} review for "
    slot = {"date": s.day, "start_hour": 13, "end_hour": 14, "room_name": room}
    return replace(
        workflow,
        action=Turn(
            f"Check whether {room} is free on {s.day} from 13:00 to 14:00. If it is, book it for "
            f"'{title_prefix}' followed by the {handoff.description} from the earlier task.",
            (
                _call("check_room_availability", **slot),
                _call("create_calendar_event", title=title_prefix + handoff.value, **slot),
            ),
        ),
        closing=Turn(
            f"Show the schedule for {s.day} so I can verify the new {room} review was added.",
            (_call("list_calendar_events", date=s.day),),
        ),
    )


def repo_workflow(s: Scenario, *, handoff: Handoff | None = None) -> Workflow:
    """Build an ordered path and file reconciliation workflow.

    Args:
        s: Shared scenario details.
        handoff: Optional earlier tool identifier to record in the working file.

    Returns:
        Workspace state and authored stages.
    """
    branch = s.site.casefold().replace(" ", "-")
    folder = f"/handovers/{branch}/working"
    topic = s.topic.replace(" ", "-")
    draft, proof = f"{topic}-draft.txt", f"{topic}-approved.txt"
    output = f"{topic}-handoff.txt"
    note = f"Retain the signed {s.site} worksheet."
    state = {
        "directories": ["/", "/handovers", f"/handovers/{branch}", folder],
        "files": {f"{folder}/{draft}": "west rail\naccess sheet\n", f"{folder}/{proof}": "east ramp\naccess sheet\n"},
    }
    if s.variant % 2 == 0 and handoff is None:
        lookup = _call("repo_diff", source=draft, destination=proof)
        tool, target = "repo_copy", output
        action = Turn(
            f"Compare {draft} with {proof} as a unified diff. Use the workspace copy operation to make {output} "
            "from the approved file so the original stays in place.",
            (lookup, _call(tool, source=proof, destination=output)),
        )
        pending = f"I need the diff from {draft} to {proof} and a copy of the approved version. I'll give you its new filename."
        answer = f"Call the copy {output}. Run the comparison and make the copy now."
    else:
        lookup = _call("repo_grep", path=draft, pattern="access")
        tool, target = "repo_append", draft
        content = f"the exact line '{note}' with a trailing newline"
        if handoff:
            content = f"'Linked record: ' followed by the {handoff.description} from the earlier task"
            note = f"Linked record: {handoff.value}"
        action = Turn(
            f"Find the lines containing 'access' in {draft}, then use the workspace append operation to add "
            f"{content} to that file.",
            (lookup, _call(tool, path=draft, text=note if handoff else note + "\n")),
        )
        pending = f"Find the 'access' lines in {draft} and add the handover line I'll dictate next."
        answer = f"Append '{note}' followed by a newline. Please run the search and append it."
    return Workflow(
        state,
        Turn(
            f"Open handovers, then {branch}, then working in the text workspace. List that directory when you arrive.",
            (
                _call("repo_enter", path="handovers"),
                _call("repo_enter", path=branch),
                _call("repo_enter", path="working"),
                _call("repo_list"),
            ),
        ),
        action,
        Turn(
            f"Sort the lines in {target} in place and then count the lines and words in the result.",
            (_call("repo_sort", path=target), _call("repo_count", path=target)),
        ),
        Turn(
            "Retrieve the complete text of /archive/survey-register.txt for the filing review.",
            (_call("repo_read", path="/archive/survey-register.txt"),),
        ),
        tool,
        pending,
        answer,
        Handoff("absolute path of the updated workspace file", f"{folder}/{target}"),
    )


def ledger_workflow(s: Scenario) -> Workflow:
    """Build a frozen-account or calculated-fee workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Ledger state and authored stages.
    """
    source, dest = f"AC{s.number + 2500}A", f"AC{s.number + 2500}B"
    source_name, dest_name = f"{s.site} reserve", f"{s.topic.title()} float"
    transaction = s.number + 4800
    charge = 40 + 4 * (s.number % 18)
    state = {
        "accounts": {
            source: {"name": source_name, "balance": 400.0, "currency": "USD", "frozen": True},
            dest: {"name": dest_name, "balance": 120.0, "currency": "EUR", "frozen": False},
        },
        "next_transaction_num": transaction,
    }
    details = _call("ledger_get_account", account_id=source)
    thaw = _call("ledger_unfreeze", account_id=source)
    if s.variant % 2:
        tool = "ledger_transfer"
        request = f"Open the details of '{source_name}' and unfreeze it for the transfer to '{dest_name}'."
        action = Turn(
            f"{request} Transfer exactly {charge} USD from that reserve to the float.",
            (details, thaw, _call(tool, source_id=source, destination_id=dest, amount=charge)),
        )
        pending = f"{request} I'll tell you how many US dollars to transfer."
        answer = f"Use exactly {charge} USD. Please perform all parts of the transfer now."
        closing = Turn(
            "Freeze the reserve account again and show its final details.",
            (_call("ledger_freeze", account_id=source), details),
        )
    else:
        tool = "ledger_expense"
        memo = f"{s.site} materials invoice"
        plan = f"Calculate a 5 percent fee and inclusive total for the '{memo}', then unfreeze '{source_name}' to post the expense."
        action = Turn(
            f"The invoice is {charge} USD before fees. {plan} Post the calculated total using '{memo}' as the exact memo.",
            (
                _call("ledger_fee", amount=charge, percent=5),
                thaw,
                _call(tool, account_id=source, amount=round(charge * 1.05, 2), memo=memo),
            ),
        )
        pending = f"{plan} Use '{memo}' as the memo. I still need to confirm the base invoice amount."
        answer = (
            f"The amount before the fee is {charge} USD. Calculate it and post the inclusive total to the reserve now."
        )
        closing = Turn(
            f"Audit transactions for the memo '{memo}' and put the matched expense in the 'Materials' category.",
            (
                _call("ledger_audit", keyword=memo),
                _call("ledger_categorize", transaction_id=f"LDG{transaction}", category="Materials"),
            ),
        )
    return Workflow(
        state,
        Turn(
            "Pull the list of our budget accounts, with balances, currencies, and freeze status.",
            (_call("ledger_list_accounts"),),
        ),
        action,
        closing,
        Turn(
            "Show every transaction in the ledger, including the historical adjustments, for the audit.",
            (_call("ledger_audit"),),
        ),
        tool,
        pending,
        answer,
        Handoff("transaction ID of the new ledger entry", f"LDG{transaction}"),
    )


def chat_workflow(s: Scenario, *, handoff: Handoff | None = None) -> Workflow:
    """Build a channel or direct-message workflow.

    Args:
        s: Shared scenario details.
        handoff: Optional identifier to transmit from a prior workflow.

    Returns:
        Team state and authored stages.
    """
    user, recipient, standby = (f"USR{s.number + 1450}{suffix}" for suffix in ("A", "B", "C"))
    channel = f"CH{s.number + 1100}"
    name = f"{s.site} proof desk"
    recipient_name = f"Robin Bell at {s.site}"
    passcode = f"marsh-{s.number + 292}"
    message_no = s.number + 5700
    message = f"The {s.topic} worksheet is ready for review."
    if handoff:
        message = f"Linked record: {handoff.value}"
        quoted = f"'Linked record: ' followed by the {handoff.description} from the earlier task"
    else:
        quoted = f"'{message}'"
    state = {
        "users": {
            user: {"name": f"Desk lead at {s.site}", "passcode": passcode, "admin": False},
            recipient: {"name": recipient_name, "passcode": "reference-only", "admin": False},
            standby: {"name": f"Robin Cruz at {s.site}", "passcode": "backup-only", "admin": False},
        },
        "channels": {
            channel: {
                "name": name,
                "description": f"Corrections for {s.topic}.",
                "roles": {recipient: "owner"},
                "messages": [],
                "archived": False,
            }
        },
        "next_message_num": message_no,
    }
    if s.variant % 2 or handoff:
        tool = "chat_post_message"
        lead = f"Find '{name}' in the active channel directory and join the match."
        action = Turn(
            f"{lead} Post exactly {quoted} in that channel.",
            (
                _call("chat_list_channels"),
                _call("chat_join_channel", channel_id=channel),
                _call(tool, channel_id=channel, text=message),
            ),
        )
        pending = f"{lead} Send my exact announcement there once I dictate it."
        closing = Turn(
            "Read the channel history, then edit the announcement we posted so it says "
            "'Review moved to the next shift.'",
            (
                _call("chat_read_channel", channel_id=channel),
                _call(
                    "chat_edit_message",
                    channel_id=channel,
                    message_id=f"MSG{message_no}",
                    text="Review moved to the next shift.",
                ),
            ),
        )
    else:
        tool = "chat_send_direct"
        lead = f"Search the team directory for '{recipient_name}'."
        action = Turn(
            f"{lead} Send the matching member a direct message saying exactly {quoted}.",
            (_call("chat_find_user", name=recipient_name), _call(tool, user_id=recipient, text=message)),
        )
        pending = f"{lead} I want to send that person a direct message and will give you its wording next."
        closing = Turn("Sign me out of the team workspace.", (_call("chat_logout"),))
    return Workflow(
        state,
        Turn(
            f"Sign into the team workspace as {user} with passcode {passcode}, then search membership for my full display name, "
            f"'Desk lead at {s.site}'.",
            (
                _call("chat_login", user_id=user, passcode=passcode),
                _call("chat_find_user", name=f"Desk lead at {s.site}"),
            ),
        ),
        action,
        closing,
        Turn(
            "Show the entire channel directory, including archived channels, for the desk audit.",
            (_call("chat_list_channels", include_archived=True),),
        ),
        tool,
        pending,
        f"Use exactly '{message}'. Please perform the lookup and send it now.",
        Handoff("message ID from our team correspondence", f"MSG{message_no}"),
    )


def trip_workflow(s: Scenario) -> Workflow:
    """Build a search, hold, quote, and booking workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Booking desk state and authored stages.
    """
    stay = s.variant % 2 == 1
    label = "lodging" if stay else "route"
    title = f"{s.site} {s.topic} {'guest wing' if stay else 'shuttle'}"
    option, next_option = f"OPT{s.number + 3300}A", f"OPT{s.number + 3300}B"
    traveler = f"Dana Wells {s.number + 14}"
    day2 = (date.fromisoformat(s.day) + timedelta(days=1)).isoformat()
    hold_no, book_no = s.number + 5000, s.number + 7000
    item = {"name": title, "day": s.day, "price": 46.0 + s.number % 9, "available": 5, "fee": 4.0, "refundable": True}
    state = {"routes": {}, "stays": {}, "next_hold_num": hold_no, "next_booking_num": book_no}
    state["stays" if stay else "routes"] = {option: item, next_option: item | {"day": day2}}
    get_tool = "trip_search_stays" if stay else "trip_search_routes"
    hold_tool = "trip_hold_room" if stay else "trip_hold_seat"
    seats = "two rooms" if stay else "two seats"
    lead = f"Find the {label} '{title}' on {s.day}. Put {seats} on hold and get the full quote with fees and loyalty credit."
    if s.variant % 3:
        tail = Turn(
            f"Find bookings under '{traveler}' and move the one we just made to the matching {label} on {day2}.",
            (
                _call("trip_list_bookings", traveler=traveler),
                _call("trip_reschedule", booking_id=f"TRIP{book_no}", option_id=next_option),
            ),
        )
    else:
        tail = Turn(
            f"List bookings under '{traveler}' and cancel the one we just made for the refundable fare.",
            (_call("trip_list_bookings", traveler=traveler), _call("trip_cancel", booking_id=f"TRIP{book_no}")),
        )
    return Workflow(
        state,
        Turn(
            f"For our itinerary, look up {label} options matching '{title}' on {day2} so we have the alternate date on file.",
            (_call(get_tool, keyword=title, day=day2),),
        ),
        Turn(
            f"{lead} Then confirm the hold under the traveler name '{traveler}'.",
            (
                _call(get_tool, keyword=title, day=s.day),
                _call(hold_tool, option_id=option, quantity=2),
                _call("trip_quote", hold_id=f"HLD{hold_no}"),
                _call("trip_confirm", hold_id=f"HLD{hold_no}", traveler=traveler),
            ),
        ),
        tail,
        Turn(
            f"Retrieve all {'lodging options' if stay else 'routes'} across dates for the itinerary desk inventory.",
            (_call(get_tool),),
        ),
        "trip_confirm",
        f"{lead} The traveler name for confirmation is still to come.",
        f"Book it under '{traveler}'. Please do the search, hold, quote and confirmation now.",
        Handoff("booking ID from itinerary confirmation", f"TRIP{book_no}"),
    )


def rig_workflow(s: Scenario) -> Workflow:
    """Build a complete latch, calibration, and run interlock chain.

    Args:
        s: Shared scenario details.

    Returns:
        Rig state and authored stages.
    """
    rig_id = f"RIG{s.number + 2400}"
    name = f"{s.site} {s.topic} console"
    run_no = s.number + 7600
    mode = ("survey", "reference", "diagnostic")[s.variant % 3]
    state = {
        "rigs": {
            rig_id: {
                "name": name,
                "powered": False,
                "locked": True,
                "running": False,
                "calibrated": False,
                "coolant": "ready",
                "temperature": "nominal",
                "mode": "",
                "run_id": None,
            }
        },
        "next_run_num": run_no,
    }
    lead = (
        "Calibrate the sensor with the latch open, lock it again for the run, and start only after selecting the mode."
    )
    return Workflow(
        state,
        Turn(
            f"List the simulator instruments and inspect coolant and temperature for '{name}'. "
            "If coolant is ready and temperature is nominal, power on that rig and unlock its latch for calibration.",
            (
                _call("rig_list"),
                _call("rig_inspect", rig_id=rig_id),
                _call("rig_power_on", rig_id=rig_id),
                _call("rig_unlock_latch", rig_id=rig_id),
            ),
        ),
        Turn(
            f"{lead} Use {mode} mode.",
            (
                _call("rig_calibrate", rig_id=rig_id),
                _call("rig_lock_latch", rig_id=rig_id),
                _call("rig_set_mode", rig_id=rig_id, mode=mode),
                _call("rig_start", rig_id=rig_id),
            ),
        ),
        Turn(
            "Stop the run and power down that console once it is idle.",
            (_call("rig_stop", rig_id=rig_id), _call("rig_power_off", rig_id=rig_id)),
        ),
        Turn(
            "Read the full simulator event log across every console for the service record.", (_call("rig_read_log"),)
        ),
        "rig_start",
        f"{lead} I'm still choosing the mode.",
        f"Run it in {mode} mode. You can do the complete calibration and start sequence now.",
        Handoff("run ID returned by the simulator", f"RUN{run_no}"),
    )


def incident_workflow(s: Scenario) -> Workflow:
    """Build a status-gated on-call incident workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Incident desk state and authored stages.
    """
    operator, code = f"triage-{s.number}", f"amber-{s.number + 300}"
    book = f"RB{s.number + 1500}"
    topic = f"{s.topic.title()} triage"
    title = f"{s.site} {s.topic} interruption"
    incident_no = s.number + 4900
    severity = "high" if s.variant % 2 else "medium"
    action_tool = "inc_escalate" if severity == "high" else "inc_assign"
    owner = f"First response desk at {s.site}"
    update = (
        "Escalate the incident immediately after acknowledging it."
        if severity == "high"
        else f"Assign the acknowledged incident to '{owner}'."
    )
    action = _call(action_tool, incident_id=f"INC{incident_no}", **({} if severity == "high" else {"owner": owner}))
    state = {
        "operators": {operator: code},
        "schedule": {s.day: {"primary": "Lee Ash", "backup": "River Long"}},
        "runbooks": {book: {"title": topic, "instruction": "Log the disruption and confirm who owns the response."}},
        "next_incident_num": incident_no,
    }
    note = "The duty desk confirmed the interruption is contained."
    return Workflow(
        state,
        Turn(
            f"Open an incident desk session as {operator} with passcode {code}. Check both on-call contacts for {s.day}.",
            (_call("inc_login", operator=operator, passcode=code), _call("inc_on_call", day=s.day)),
        ),
        Turn(
            f"Find the runbook titled '{topic}'. Use it to open '{title}' at {severity} severity and acknowledge it. {update}",
            (
                _call("inc_search_runbooks", keyword=topic),
                _call("inc_open", title=title, severity=severity, runbook_id=book),
                _call("inc_acknowledge", incident_id=f"INC{incident_no}"),
                action,
            ),
        ),
        Turn(
            f"On the incident we just opened, record mitigation as '{note}', attach 'Follow up at handover.' "
            "as the postmortem, and close the record.",
            (
                _call("inc_mitigate", incident_id=f"INC{incident_no}", note=note),
                _call("inc_add_postmortem", incident_id=f"INC{incident_no}", note="Follow up at handover."),
                _call("inc_close", incident_id=f"INC{incident_no}"),
            ),
        ),
        Turn(
            "Search the entire runbook library without a title filter for the desk audit.",
            (_call("inc_search_runbooks"),),
        ),
        action_tool,
        f"I need the '{topic}' runbook for a {severity}-severity incident. I'll give you the exact incident title. "
        f"Once I do, open it, acknowledge it, then finish triage. {update}",
        f"Title it '{title}'. Please begin and finish the triage now.",
        Handoff("incident ID assigned by the desk", f"INC{incident_no}"),
    )


def grid_workflow(s: Scenario) -> Workflow:
    """Build an ordered quota recovery and job submission workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Compute scheduler state and authored stages.
    """
    operator, code = f"queue-{s.number}", f"heron-{s.number + 311}"
    cluster, old = f"GRID{s.number + 1200}", f"JOBOLD{s.number}"
    cluster_name = f"{s.site} render queue"
    old_name, new_name = f"{s.topic} draft proofs", f"{s.topic} definitive proofs"
    job_no, quantity = s.number + 5100, 2 + s.number % 3
    state = {
        "users": {operator: code},
        "clusters": {cluster: {"name": cluster_name, "slots": 5}},
        "jobs": {
            old: {
                "cluster_id": cluster,
                "name": old_name,
                "status": "queued",
                "env": {},
                "priority": "normal",
                "slots": 4,
                "archived": False,
                "logs": ["Draft still queued."],
            }
        },
        "next_job_num": job_no,
    }
    prefix = f"Check quotas on '{cluster_name}'. Find the queued job '{old_name}' on that cluster and cancel it to free space."
    action = (
        _call("grid_quota", cluster_id=cluster),
        _call("grid_list_jobs", keyword=old_name, cluster_id=cluster, status="queued"),
        _call("grid_cancel", job_id=old),
        _call("grid_submit", cluster_id=cluster, name=new_name, slots=quantity),
    )
    if s.variant % 2:
        follow = Turn(
            "Read the new job's log, then set its priority to high while it is queued.",
            (
                _call("grid_logs", job_id=f"JOB{job_no}"),
                _call("grid_set_priority", job_id=f"JOB{job_no}", priority="high"),
            ),
        )
    else:
        follow = Turn(
            "Read the log of the replacement job, then set its REVIEW_STAGE variable to proof.",
            (
                _call("grid_logs", job_id=f"JOB{job_no}"),
                _call("grid_set_env", job_id=f"JOB{job_no}", variable="REVIEW_STAGE", value="proof"),
            ),
        )
    return Workflow(
        state,
        Turn(
            f"Sign into the compute queue as {operator} using {code}, then list configured clusters and their slot limits.",
            (_call("grid_login", username=operator, passcode=code), _call("grid_list_clusters")),
        ),
        Turn(f"{prefix} Submit the replacement as '{new_name}' with {quantity} slots.", action),
        follow,
        Turn(
            "List all compute jobs for the roster review across every cluster and status, including archived ones.",
            (_call("grid_list_jobs", include_archived=True),),
        ),
        "grid_submit",
        f"{prefix} I need a replacement named '{new_name}' and will confirm its exact slot count.",
        f"Give the replacement exactly {quantity} slots. Please begin the quota review, cancellation and submission now.",
        Handoff("new job ID returned by the compute queue", f"JOB{job_no}"),
    )


def box_workflow(s: Scenario) -> Workflow:
    """Build a seating workflow with an expired-promo fallback.

    Args:
        s: Shared scenario details.

    Returns:
        Box office state and authored stages.
    """
    patron, code = f"P{s.number + 3900}", f"balcony-{s.number + 163}"
    title = f"{s.site} {s.topic} matinee"
    show = f"SHOW{s.number + 2800}"
    day = (date.fromisoformat(s.day) + timedelta(days=10)).isoformat()
    hold_no, order_no = s.number + 6200, s.number + 8300
    seats, replacement = (["A1", "A2"], "B2") if s.variant % 2 else (["B1", "B2"], "A2")
    state = {
        "patrons": {patron: code},
        "day": s.day,
        "shows": {
            show: {
                "title": title,
                "day": day,
                "venue": "Annex",
                "price": 32.0,
                "seats": {"A1": "free", "A2": "free", "B1": "free", "B2": "free", "C1": "sold"},
            }
        },
        "promos": {
            "PREVIEW10": {"expires": "2028-01-01", "percent": 10.0},
            "MATINEE08": {"expires": "2035-12-31", "percent": 8.0},
        },
        "next_hold_num": hold_no,
        "next_order_num": order_no,
    }
    lookup = f"Find '{title}' on {day} and examine the seat map."
    promo = "Check PREVIEW10 first. If it expired, check MATINEE08 and use it for purchase if active."
    buy = (
        _call("box_search_shows", keyword=title, day=day),
        _call("box_seat_map", show_id=show),
        _call("box_hold_seats", show_id=show, seats=seats),
        _call("box_validate_promo", code="PREVIEW10"),
        _call("box_validate_promo", code="MATINEE08"),
        _call("box_purchase", hold_id=f"BOXH{hold_no}", code="MATINEE08"),
    )
    if s.variant % 3:
        follow = Turn(
            f"List my orders and exchange {seats[0]} in the order we just bought for free seat {replacement}.",
            (
                _call("box_list_orders"),
                _call("box_exchange_seat", order_id=f"TIX{order_no}", old_seat=seats[0], new_seat=replacement),
            ),
        )
    else:
        follow = Turn(
            "List my orders and cancel the tickets we just purchased, with the allowed refund.",
            (_call("box_list_orders"), _call("box_cancel_order", order_id=f"TIX{order_no}")),
        )
    return Workflow(
        state,
        Turn(
            f"Open the box office for patron {patron} with passcode {code}, then show my current orders.",
            (_call("box_login", patron_id=patron, passcode=code), _call("box_list_orders")),
        ),
        Turn(f"{lookup} Hold {seats[0]} and {seats[1]} and buy the held tickets. {promo}", buy),
        follow,
        Turn(
            "Retrieve the whole venue show's calendar across dates without a title filter for the listings audit.",
            (_call("box_search_shows"),),
        ),
        "box_purchase",
        f"{lookup} I want two tickets but will pick the actual seats in the next message. "
        f"Hold and purchase my chosen pair. {promo}",
        f"Use {seats[0]} and {seats[1]}. Please do the seat lookup, hold, promo checks and purchase now.",
        Handoff("order ID from the ticket purchase", f"TIX{order_no}"),
    )


def campus_workflow(s: Scenario, *, handoff: Handoff | None = None) -> Workflow:
    """Build a certification and availability gated maker-lab booking.

    Args:
        s: Shared scenario details.
        handoff: Optional identifier from earlier tool output for the usage report.

    Returns:
        Maker-lab state and authored stages.
    """
    badge, pin = f"BDG{s.number + 1700}", f"{5200 + s.number % 1900:04d}"
    equipment, standby = f"EQ{s.number + 2400}A", f"EQ{s.number + 2400}B"
    title = f"{s.site} {s.topic} light table"
    lab_no = s.number + 6450
    cert = "Studio Induction"
    slot = "09:00" if s.variant % 2 else "11:30"
    quantity = 2 + s.number % 4
    end_date = (date.fromisoformat(s.day) + timedelta(days=2)).isoformat()
    state: dict[str, Any] = {
        "members": {badge: {"name": f"Studio desk at {s.site}", "pin": pin, "certifications": [cert]}},
        "equipment": {
            equipment: {
                "name": title,
                "certification": cert,
                "location": "South studio",
                "slots": {s.day: ["09:00", "11:30"], end_date: ["14:00", "15:30"]},
            },
            standby: {"name": f"{title} display only", "certification": cert, "location": "Display hall", "slots": {}},
        },
        "materials": {"acetate sheets": 30},
        "next_reservation_num": lab_no,
    }
    steps = (
        _call("lab_search_equipment", keyword=title),
        _call("lab_availability", equipment_id=equipment, day=s.day),
        _call("lab_reserve", equipment_id=equipment, day=s.day, slot=slot),
        _call(
            "lab_checkout_consumables", reservation_id=f"LABRES{lab_no}", material="acetate sheets", quantity=quantity
        ),
    )
    setup = f"Search for '{title}' and check the South studio match for available bench times on {s.day}."
    supply = f"Check out {quantity} acetate sheets against that reservation."
    message = f"{setup} Reserve the {slot} slot. {supply}"
    if handoff:
        message += f" Log a usage report for the reservation with 'Linked record: ' plus the {handoff.description} from earlier."
        steps = (
            *steps,
            _call("lab_log_usage", reservation_id=f"LABRES{lab_no}", report=f"Linked record: {handoff.value}"),
        )
    close = Turn(
        f"List my active lab reservations, then move the one we made to {end_date} at 14:00.",
        (
            _call("lab_list_reservations"),
            _call("lab_reschedule", reservation_id=f"LABRES{lab_no}", day=end_date, slot="14:00"),
        ),
    )
    return Workflow(
        state,
        Turn(
            f"Sign in with campus badge {badge} and PIN {pin}. Verify that the badge holds {cert} certification.",
            (_call("lab_login", badge_id=badge, pin=pin), _call("lab_verify_certification", certification=cert)),
        ),
        Turn(message, steps),
        close,
        Turn(
            "Show the complete campus lab equipment catalogue with no name filter for our desk audit.",
            (_call("lab_search_equipment"),),
        ),
        "lab_reserve",
        f"{setup} Reserve my chosen time once I send it. {supply}",
        f"Use {slot}. Please carry out the lookup, reservation and consumables checkout now.",
        Handoff("bench reservation ID from the campus lab", f"LABRES{lab_no}"),
    )
