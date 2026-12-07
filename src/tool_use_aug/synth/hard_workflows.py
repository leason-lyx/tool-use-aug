"""Scenario fixtures and dependent tool workflows for BFCL-Hard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

LIBRARY = "LibraryAPI"
VAULT = "NoteVaultAPI"
CALENDAR = "CalendarAPI"
SHOP = "OrderHubAPI"
BOARD = "ProjectBoardAPI"
HOME = "SmartHomeAPI"
CLINIC = "ClinicAPI"
WAREHOUSE = "WarehouseAPI"


@dataclass(frozen=True)
class Scenario:
    """Shared details that make the paired environments part of the same job."""

    number: int
    site: str
    topic: str
    day: str
    variant: int

    @classmethod
    def from_number(cls, number: int, variant: int) -> Scenario:
        """Derive a unique fixture from its serial and workflow variant.

        Args:
            number: Stable case serial.
            variant: Deterministic workflow choice.

        Returns:
            Scenario shared by activities in one case.
        """
        locations = (
            "Lark Quay",
            "Juniper Hall",
            "Osprey Market",
            "Sedge Annex",
            "Elm Court",
            "Bracken Pier",
            "Ferry Arcade",
            "Willow Mews",
            "Birch Pavilion",
            "Teal Works",
            "Heather Yard",
            "Glass Wharf",
        )
        topics = (
            "staging plan",
            "signage survey",
            "lighting handover",
            "access review",
            "display change",
            "building open day",
            "equipment audit",
            "storage refit",
            "volunteer briefing",
            "route test",
            "exhibit setup",
            "packing rehearsal",
            "site inventory",
            "room trial",
            "delivery rehearsal",
        )
        return cls(
            number,
            locations[number % len(locations)],
            topics[number // len(locations) % len(topics)],
            (date(2028, 1, 8) + timedelta(days=number)).isoformat(),
            variant,
        )


@dataclass(frozen=True)
class Turn:
    """One authored request and its expected tool calls."""

    text: str
    calls: tuple[str, ...] = ()


@dataclass(frozen=True)
class Handoff:
    """An output identifier that a second environment consumes by reference."""

    description: str
    value: str


@dataclass(frozen=True)
class Workflow:
    """An environment fixture and the stages of a task within it."""

    state: dict[str, Any]
    opening: Turn
    action: Turn
    closing: Turn
    archive: Turn
    withheld_tool: str
    underspecified: str
    clarification: str
    handoff: Handoff | None = None


def _call(name: str, **args: Any) -> str:
    return f"{name}({', '.join(f'{key}={value!r}' for key, value in args.items())})"


def library_workflow(s: Scenario) -> Workflow:
    """Build a catalog and circulation workflow for the scenario.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    title = f"{s.site} {s.topic} handbook"
    alternative = f"{s.site} {s.topic} maps"
    patron = f"READ{s.number:04d}"
    pin = f"{(7417 + s.number * 13) % 10000:04d}"
    book_id, other_id, decoy_id = (f"LB{s.number:04d}{suffix}" for suffix in ("A", "B", "C"))
    hold = s.variant % 2 == 1
    genre = "Community Reference"
    state = {
        "members": {patron: {"name": f"Survey reader {s.number}", "pin": pin, "max_loans": 5, "late_fee": 0.0}},
        "catalog": {
            book_id: {
                "title": title,
                "author": "Jo Mercer",
                "genre": genre,
                "copies_available": 0 if hold else 2,
                "total_copies": 2,
            },
            other_id: {
                "title": alternative,
                "author": "Eden Crane",
                "genre": genre,
                "copies_available": 0 if hold else 1,
                "total_copies": 1,
            },
            decoy_id: {
                "title": title,
                "author": "Adele Wynn",
                "genre": "Travel",
                "copies_available": 1,
                "total_copies": 1,
            },
        },
    }
    verb, tool = ("place a hold on", "place_hold") if hold else ("check out", "borrow_book")
    query = _call("search_catalog", keyword=title, genre=genre)
    return Workflow(
        state,
        Turn(
            f"At the library for the {s.site} job, use card {patron} and PIN {pin}. Once signed in, show its "
            "current loans, holds and fees.",
            (_call("library_login", member_id=patron, pin=pin), _call("list_my_loans")),
        ),
        Turn(
            f"Search Community Reference by the full phrase '{title}' in title or author, including unavailable "
            f"copies, then {verb} the Community Reference match.",
            (query, _call(tool, book_id=book_id)),
        ),
        Turn(
            "Show my updated circulation account with loans, holds and fees. Open the full catalogue record of the "
            "Community Reference item we just put on hold."
            if hold
            else "Show my current loans, holds and fees, then renew the loan we just made once.",
            (_call("list_my_loans"), _call("get_book_details" if hold else "renew_loan", book_id=book_id)),
        ),
        Turn(
            "For the archive review, retrieve the whole library catalogue, across all genres and availability levels.",
            (_call("search_catalog"),),
        ),
        tool,
        f"Search Community Reference using the title phrase I am choosing for the {s.site} job, then {verb} that match. "
        "Wait for my choice before starting the search.",
        f"The phrase is '{title}'. Include unavailable copies in the search, then go ahead.",
        Handoff("catalogue ID of the Community Reference book", book_id),
    )


def vault_workflow(s: Scenario, *, handoff: Handoff | None = None) -> Workflow:
    """Build a three-level vault navigation and editing workflow.

    Args:
        s: Shared scenario details.
        handoff: Optional prior tool output to record in the proof note.

    Returns:
        Vault state and authored workflow.
    """
    site_folder = s.site.casefold().replace(" ", "-")
    topic = s.topic.replace(" ", "-")
    note, other = f"{topic}-proof.md", f"{topic}-draft.md"
    text = f"Retain the revised {s.site} sketch for the handover."
    tag = f"review-{topic}"
    path = ["workrooms", site_folder, "proofs"]
    leaf = {
        "folders": {},
        "notes": {
            note: {"content": f"{s.site} revision marked for review.", "tags": ["proof"], "archived": False},
            other: {"content": f"{s.site} annotations awaiting sign-off.", "tags": ["draft"], "archived": False},
        },
    }
    parent = {"folders": {"proofs": leaf}, "notes": {}}
    state = {
        "folders": {"workrooms": {"folders": {site_folder: parent}, "notes": {}}},
        "notes": {},
        "rich_archive_path": path,
    }
    append = handoff is not None or s.variant % 2 == 0
    if handoff:
        text = f"Linked record: {handoff.value}"
        edit = f"Append one line to the match beginning 'Linked record: ' followed by the {handoff.description} from the earlier lookup."
    elif append:
        edit = f"Append this exact line to the matching note: '{text}'."
    else:
        edit = f"Put the exact tag '{tag}' on the matching note."
    tool = "vault_append_note" if append else "vault_tag_note"
    update = _call(tool, note_name=note, **({"text": text} if append else {"tag": tag}))
    return Workflow(
        state,
        Turn(
            f"In the vault, start at the root and open workrooms, then {site_folder}, then proofs. "
            "List the immediate contents of proofs, omitting archived notes.",
            (*(_call("vault_enter_folder", folder_name=folder) for folder in path), _call("vault_list_items")),
        ),
        Turn(
            f"Search all item names below the current folder for '{topic}-proof'. {edit}",
            (_call("vault_find_items", keyword=f"{topic}-proof"), update),
        ),
        Turn(
            "Move the proof note we edited up one level and go up to the same parent folder yourself. Read its full "
            "text and tags there.",
            (
                _call("vault_move_note", note_name=note, target_folder=".."),
                _call("vault_enter_folder", folder_name=".."),
                _call("vault_read_note", note_name=note),
            ),
        ),
        Turn(
            "Within proofs, go into survey-archive and read the entire survey-register.md with its tags. Then return "
            "one level to proofs.",
            (
                _call("vault_enter_folder", folder_name="survey-archive"),
                _call("vault_read_note", note_name="survey-register.md"),
                _call("vault_enter_folder", folder_name=".."),
            ),
        ),
        tool,
        f"Find the note with '{topic}-proof' in its name below the current folder and "
        + ("add my new line to it." if append else "add the tag I am about to choose.")
        + " Hold the lookup and edit "
        "until I give you the exact wording.",
        f"Use exactly '{text if append else tag}'. Please do the lookup and edit now.",
    )


def calendar_workflow(s: Scenario) -> Workflow:
    """Build a dated room lookup and meeting update workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    email = f"desk{s.number}@calendar.example"
    code = f"heather-{s.number + 321}"
    title = f"{s.site} {s.topic}"
    date_b = (date.fromisoformat(s.day) + timedelta(days=1)).isoformat()
    event_id = f"EVT{s.number + 7000}"
    second_id = f"EVT{s.number + 10000}"
    guest = f"review{s.number}@calendar.example"
    lead = 25 + s.number % 31
    mode = s.variant % 3
    destination = date_b if mode == 2 else s.day
    event = {
        "title": title,
        "date": s.day,
        "room_name": "Sketch Room",
        "start_hour": 9,
        "end_hour": 10,
        "attendees": [email],
        "reminder_minutes": 15,
        "status": "scheduled",
    }
    state = {
        "accounts": {email: code},
        "rooms": ["Sketch Room", "Lantern Room"],
        "events": {event_id: event, second_id: event | {"room_name": "Lantern Room"}},
    }
    if mode == 0:
        tool, args = "add_event_attendee", {"attendee_email": guest}
        instruction, missing, answer = f"invite {guest}", "invite the reviewer", f"The reviewer's address is {guest}."
    elif mode == 1:
        tool, args = "set_event_reminder", {"minutes_before": lead}
        instruction = f"set its reminder to {lead} minutes before it starts"
        missing, answer = "change its reminder lead time", f"Make the lead time {lead} minutes."
    else:
        tool, args = "reschedule_calendar_event", {"new_date": date_b, "new_start_hour": 14, "new_end_hour": 16}
        instruction = f"move it to {date_b} from 14:00 to 16:00, keeping the room"
        missing, answer = f"move it to {date_b} in the same room", "Use the 14:00 to 16:00 slot."
    return Workflow(
        state,
        Turn(
            f"Open the workspace calendar for {email} with passcode {code}. List the scheduled bookings on {date_b}.",
            (_call("calendar_login", user_email=email, passcode=code), _call("list_calendar_events", date=date_b)),
        ),
        Turn(
            f"Pull the schedule for {s.day}, find '{title}' in Sketch Room, then {instruction}.",
            (_call("list_calendar_events", date=s.day), _call(tool, event_id=event_id, **args)),
        ),
        Turn(
            f"List scheduled bookings on {destination}, then open the full details of the Sketch Room meeting "
            f"called '{title}' from that list.",
            (_call("list_calendar_events", date=destination), _call("get_calendar_event", event_id=event_id)),
        ),
        Turn(
            "Pull the entire calendar schedule across all dates for the records audit.",
            (_call("list_calendar_events"),),
        ),
        tool,
        f"Look up '{title}' in Sketch Room on {s.day} and {missing}. Please hold the whole request until I confirm the "
        "remaining detail.",
        answer + " Please find the meeting and make the change now.",
        Handoff("event ID of the Sketch Room booking", event_id),
    )


def shop_workflow(s: Scenario) -> Workflow:
    """Build a product lookup, checkout and order reconciliation workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    account = f"BUY{s.number + 150}"
    password = f"canvas-{s.number + 503}"
    item = f"{s.site} {s.topic} pouch"
    sku, decoy = f"SHP{s.number}A", f"SHP{s.number}B"
    address = f"{s.number + 4} Alder Passage, {s.site}"
    qty = 2 + s.number % 3
    discount = s.variant % 2 == 0
    order_num = s.number + 5500
    state = {
        "accounts": {account: {"password": password, "balance": 400.0}},
        "products": {
            sku: {"name": item, "category": "Field Kits", "price": 25.0, "stock": 12},
            decoy: {"name": f"{item} display sample", "category": "Display", "price": 20.0, "stock": 8},
        },
        "promo_codes": {"KITDAYS": {"discount_rate": 0.1, "min_subtotal": 40.0}},
        "next_order_num": order_num,
    }
    promo = (_call("apply_promo_code", code="KITDAYS"),) if discount else ()
    request = (
        f"Search Field Kits for names containing '{item}' at $30 or less. Put {qty} of the result in my cart"
        + (" and apply KITDAYS" if discount else "")
        + "."
    )
    return Workflow(
        state,
        Turn(
            f"Sign into the equipment store with account {account} and password {password}. Then show the cart "
            "with its items and totals.",
            (_call("shop_login", account_id=account, password=password), _call("view_cart")),
        ),
        Turn(
            f"{request} Place the order to '{address}'.",
            (
                _call("search_products", keyword=item, category="Field Kits", max_price=30.0),
                _call("add_to_cart", sku=sku, quantity=qty),
                *promo,
                _call("place_order", shipping_address=address),
            ),
        ),
        Turn(
            "Open the full record for the order just placed so I can check the shipment details. Then cancel that "
            "order and refund it to the store wallet.",
            (_call("get_order_status", order_id=f"ORD{order_num}"), _call("cancel_order", order_id=f"ORD{order_num}")),
        ),
        Turn(
            "Retrieve the full store product catalogue for the stockroom inventory, across all categories and prices.",
            (_call("search_products"),),
        ),
        "place_order",
        f"{request} I want to place the order. Wait for my delivery address before you begin the lookup, cart work or checkout.",
        f"Deliver this order to '{address}'. Do the lookup and check out the cart now.",
        Handoff("order ID from checkout", f"ORD{order_num}"),
    )


def board_workflow(s: Scenario) -> Workflow:
    """Build a project and issue search with a dependent change.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    email = f"desk{s.number}@board.example"
    code = f"gannet-{s.number + 622}"
    reviewer = f"reviewer{s.number}@board.example"
    other_reviewer = f"relief{s.number}@board.example"
    project = f"{s.site} {s.topic}"
    pid, other_pid = f"PRJ{s.number + 1100}", f"PRJ{s.number + 5100}"
    iid, other_iid = f"ISS{s.number + 1100}", f"ISS{s.number + 5100}"
    title = f"Proof the {s.topic} worksheet"
    issue = {
        "project_id": pid,
        "title": title,
        "description": "Cross-check the tray count before filing.",
        "status": "open",
        "assignee": "",
        "comments": [],
        "sprint": "Survey",
        "archived": False,
    }
    state = {
        "accounts": {email: code, reviewer: "personal-review", other_reviewer: "relief-review"},
        "projects": {
            pid: {"name": project, "sprints": ["Survey", "Review", "Follow-up"]},
            other_pid: {"name": f"{s.site} reserve work", "sprints": ["Survey", "Review", "Follow-up"]},
        },
        "issues": {iid: issue, other_iid: issue | {"project_id": other_pid}},
    }
    mode = s.variant % 3
    note = f"Check the annotated {s.site} copy before signing."
    if mode == 0:
        tool, args = "board_assign_issue", {"assignee": reviewer}
        directive, missing = f"assign the match to {reviewer}", "assign the match to the reviewer I choose"
        clarification = f"Use {reviewer} as assignee."
    elif mode == 1:
        tool, args = "board_move_to_sprint", {"sprint": "Review"}
        directive, missing = "move the match into Review", "move the match into the sprint I choose"
        clarification = "Send it to the Review sprint."
    else:
        tool, args = "board_comment_issue", {"text": note}
        directive, missing = f"comment with the exact line '{note}'", "post the note I am about to dictate"
        clarification = f"Use this exact comment: '{note}'"
    return Workflow(
        state,
        Turn(
            f"Open the project tracker as {email} using {code}. Show the projects and their sprints so I can "
            "identify the main board.",
            (_call("board_login", email=email, passcode=code), _call("board_list_projects")),
        ),
        Turn(
            f"In the project named '{project}', search open issues for '{title}', then {directive}.",
            (
                _call("board_search_issues", project_id=pid, keyword=title, status="open"),
                _call(tool, issue_id=iid, **args),
            ),
        ),
        Turn(
            "Open the issue that we just changed and inspect its full record, then set its status to resolved "
            "and replace its description with 'Worksheet signed and filed.' Archive it after that.",
            (
                _call("board_get_issue", issue_id=iid),
                _call("board_update_issue", issue_id=iid, description="Worksheet signed and filed.", status="resolved"),
                _call("board_archive_issue", issue_id=iid),
            ),
        ),
        Turn(
            "For the intake count, search all active issues across the full workspace regardless of project or status.",
            (_call("board_search_issues"),),
        ),
        tool,
        f"Search open issues for '{title}' in '{project}' and {missing}. Wait for my next message before querying or editing.",
        clarification + " Please find the open issue and update it now.",
        Handoff("issue ID from the project tracker", iid),
    )


def home_workflow(s: Scenario) -> Workflow:
    """Build a hub workflow that requires room inventory before a device change.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    hub = f"HUB{s.number + 460}"
    pin = f"{(5962 + s.number * 17) % 10000:04d}"
    room = f"{s.site} Demo Room"
    light, thermo, plug = (f"{prefix}{s.number + 1500}" for prefix in ("LGT", "THM", "PLG"))
    state = {
        "homes": {hub: pin},
        "rooms": [room, "UtilityWing"],
        "scenes": {},
        "devices": {
            light: {"room": room, "kind": "light", "power": True, "brightness": 45},
            thermo: {"room": room, "kind": "thermostat", "power": True, "target_celsius": 21, "mode": "auto"},
            plug: {"room": room, "kind": "plug", "power": False},
        },
    }
    mode = s.variant % 3
    if mode == 0:
        brightness = 18 + s.number % 61
        device, kind, tool = light, "light", "set_light_brightness"
        change = f"set its brightness to {brightness} percent"
        partial = "set the light to the brightness I will specify"
        clarification = f"I want the light at {brightness} percent."
        args: dict[str, Any] = {"brightness": brightness}
    elif mode == 1:
        temp = 18 + s.number % 9
        device, kind, tool = thermo, "thermostat", "set_thermostat_temp"
        change = f"set its target to {temp} degrees Celsius in heat mode"
        partial = "set the thermostat to my target temperature in heat mode"
        clarification = f"Use {temp} degrees Celsius."
        args = {"target_celsius": temp, "mode": "heat"}
    else:
        device, kind, tool = plug, "plug", "set_device_power"
        change = "switch that plug on"
        partial = "set the plug's power to the state I will confirm"
        clarification = "Switch it on."
        args = {"power_on": True}
    lookup = _call("list_room_devices", room_name=room)
    return Workflow(
        state,
        Turn(
            f"Connect to the home hub {hub} with PIN {pin} and list all configured rooms for the {s.topic}.",
            (_call("hub_authenticate", home_id=hub, pin=pin), _call("list_home_rooms")),
        ),
        Turn(
            f"List the devices in {room}, identify its {kind}, then {change}.",
            (lookup, _call(tool, device_id=device, **args)),
        ),
        Turn(
            f"Pull the device list for {room} one more time and open the complete state of the {kind} we adjusted.",
            (lookup, _call("get_device_state", device_id=device)),
        ),
        Turn(
            "Show all devices in UtilityWing for the maintenance inventory.",
            (_call("list_room_devices", room_name="UtilityWing"),),
        ),
        tool,
        f"From the device list in {room}, {partial}. Please wait for that confirmation before getting the list or making a change.",
        clarification + " Look up the device in the room first.",
        Handoff(f"device ID of the demo room's {kind}", device),
    )


def clinic_workflow(s: Scenario) -> Workflow:
    """Build a fictional provider and appointment lookup workflow.

    Args:
        s: Shared scenario details.

    Returns:
        Initial environment state and authored workflow.
    """
    patient_id = f"PT{s.number + 1100}"
    year = 1960 + s.number % 38
    doctor_id, other = f"DR{s.number + 1100}", f"DR{s.number + 5100}"
    appt_num = s.number + 7100
    another_day = (date.fromisoformat(s.day) + timedelta(days=2)).isoformat()
    reason = f"{s.site} follow-up paperwork"
    specialty = ("Dermatology", "Physiotherapy", "Optometry", "Audiology")[s.number % 4]
    state = {
        "patients": {patient_id: {"name": f"Appointment member {s.number}", "birth_year": year}},
        "doctors": {
            doctor_id: {
                "name": f"Dr. Ellis Grove at {s.site}",
                "specialty": specialty,
                "schedule": {s.day: ["09:30", "14:30"], another_day: ["10:00", "15:00"]},
            },
            other: {"name": f"Dr. Nia Moss at {s.site}", "specialty": specialty, "schedule": {another_day: ["13:30"]}},
        },
        "appointments": {
            f"APT{appt_num - 1}": {
                "patient_id": patient_id,
                "doctor_id": doctor_id,
                "date": s.day,
                "slot": "08:30",
                "reason": "Records review",
                "status": "booked",
            },
        },
        "next_appointment_num": appt_num,
        "prescriptions": {},
        "lab_results": [],
    }
    book = s.variant % 2 == 0
    slot = ("09:30" if s.number % 2 else "14:30") if book else ("15:00" if s.number % 2 else "10:00")
    if book:
        tool = "book_appointment"
        prefix = f"Find {specialty} doctors with openings on {s.day} and show the matching doctor's full schedule."
        action = Turn(
            f"{prefix} Book the {slot} slot that day with exact reason '{reason}'.",
            (
                _call("search_doctors", specialty=specialty, day=s.day),
                _call("get_doctor_schedule", doctor_id=doctor_id),
                _call(tool, doctor_id=doctor_id, date=s.day, slot=slot, reason=reason),
            ),
        )
        underspecified = (
            f"{prefix} I want to book a slot that day with reason '{reason}'. "
            "Hold the search and booking until I confirm the slot."
        )
        follow_id, follow_name = f"APT{appt_num}", "the new appointment"
    else:
        tool = "reschedule_appointment"
        prefix = f"List my appointments and find the Records review on {s.day}."
        action = Turn(
            f"{prefix} Move that visit to {another_day} at {slot}, with the same doctor.",
            (
                _call("list_appointments"),
                _call(tool, appointment_id=f"APT{appt_num - 1}", new_date=another_day, new_slot=slot),
            ),
        )
        underspecified = (
            f"{prefix} Move that visit to {another_day} with the same doctor. "
            "Wait for my choice of time before looking up or moving the visit."
        )
        follow_id, follow_name = f"APT{appt_num - 1}", "the visit we moved"
    return Workflow(
        state,
        Turn(
            f"Sign into the {s.site} clinic portal using patient ID {patient_id} and birth year {year}. "
            "Show all appointments on the signed-in record.",
            (_call("clinic_login", patient_id=patient_id, birth_year=year), _call("list_appointments")),
        ),
        action,
        Turn(
            f"List all appointments to check the portal record, then cancel {follow_name}.",
            (_call("list_appointments"), _call("cancel_appointment", appointment_id=follow_id)),
        ),
        Turn(
            "Show the full provider directory across all specialties and availability dates for reception.",
            (_call("search_doctors"),),
        ),
        tool,
        underspecified,
        f"Please use {slot} and go ahead with the lookup and change.",
        Handoff(f"booking ID of {follow_name}", follow_id),
    )


def warehouse_workflow(s: Scenario, *, handoff: Handoff | None = None) -> Workflow:
    """Build stock lookup and dispatch or movement chains.

    Args:
        s: Shared scenario details.
        handoff: Optional prior tool output to include in the dispatch label.

    Returns:
        Warehouse state and authored workflow.
    """
    operator = f"bay-{s.number}"
    password = f"canopy-{s.number + 762}"
    sku, decoy = f"WHS{s.number}A", f"WHS{s.number}B"
    item = f"{s.site} {s.topic} sleeves"
    label = f"{s.site} {s.topic} dispatch"
    destination = f"Rack {s.number % 9 + 1}, {s.site} service entrance"
    res_num, dsp_num = s.number + 5100, s.number + 8100
    qty = 2 + s.number % 4
    state = {
        "accounts": {operator: password},
        "zones": ["Bulk", "Staging", "Returns"],
        "inventory": {
            sku: {
                "name": item,
                "description": "Wrapped in clear film, marked for the demonstration.",
                "on_hand": {"Bulk": 18, "Staging": 2},
                "reserved": {},
            },
            decoy: {
                "name": f"{item} sample",
                "description": "Display sample retained for returns.",
                "on_hand": {"Returns": 3},
                "reserved": {},
            },
        },
        "next_reservation_num": res_num,
        "next_dispatch_num": dsp_num,
    }
    lookup = f"Find stock kept in Bulk with '{item}' in its name."
    search = _call("warehouse_search_skus", keyword=item, zone="Bulk")
    mode = 0 if handoff else s.variant % 3
    if mode == 0:
        tool = "warehouse_create_dispatch"
        label_request = f"named '{label}'"
        listing = f"with exact label '{label}'"
        if handoff:
            label_request = (
                f"whose label starts with '{label} / ' followed by the {handoff.description} from the earlier task"
            )
            listing = "with the exact label we formed for the service delivery"
            label = f"{label} / {handoff.value}"
        action = Turn(
            f"{lookup} Reserve {qty} of the matching SKU from Bulk and create a dispatch {label_request} "
            f"to '{destination}' for that reservation.",
            (
                search,
                _call("warehouse_reserve_stock", sku=sku, zone="Bulk", quantity=qty),
                _call(tool, reservation_id=f"RES{res_num}", label=label, destination=destination),
            ),
        )
        missing = (
            f"{lookup} Reserve {qty} from Bulk and create the dispatch '{label}'. "
            "Pause the entire lookup and dispatch workflow until I send the delivery destination."
        )
        clarification = f"The exact destination is '{destination}'. Please do the whole dispatch workflow now."
        finish = "ship" if s.number % 2 else "cancel"
        closing = Turn(
            f"List dispatches {listing}, then {finish} the pending dispatch from that list.",
            (
                _call("warehouse_list_dispatches", label=label),
                _call(f"warehouse_{finish}_dispatch", dispatch_id=f"DSP{dsp_num}"),
            ),
        )
    else:
        transfer = mode == 1
        if transfer:
            tool = "warehouse_transfer_stock"
            move = _call(tool, sku=sku, from_zone="Bulk", to_zone="Staging", quantity=qty)
            directive, partial = (f"move {qty} units from Bulk to Staging", "move a quantity from Bulk to Staging")
        else:
            tool = "warehouse_receive_stock"
            move = _call(tool, sku=sku, zone="Bulk", quantity=qty)
            directive, partial = (
                f"receive {qty} additional units into Bulk",
                "receive a quantity of new units into Bulk",
            )
        action = Turn(
            f"{lookup} Read the matching SKU's inventory balance in Bulk, then {directive}.",
            (search, _call("warehouse_get_stock", sku=sku, zone="Bulk"), move),
        )
        missing = (
            f"{lookup} Read the item's Bulk balance, then {partial}. Wait for the exact count before "
            "you look up stock or change it."
        )
        clarification = f"Use exactly {qty} units. Proceed with the lookup and stock change."
        zone = "Staging" if transfer else "Bulk"
        closing = Turn(
            f"Search stock by '{item}' in Bulk to identify our SKU, then show the full {zone} "
            "stock balance for that SKU after the change.",
            (search, _call("warehouse_get_stock", sku=sku, zone=zone)),
        )
    return Workflow(
        state,
        Turn(
            f"Sign in to the warehouse as {operator} with {password}. Then list all configured zones for the "
            f"{s.site} inventory session.",
            (_call("warehouse_login", operator=operator, passcode=password), _call("warehouse_list_zones")),
        ),
        action,
        closing,
        Turn(
            "Pull every SKU in the warehouse catalogue with its inventory, across all zones.",
            (_call("warehouse_search_skus"),),
        ),
        tool,
        missing,
        clarification,
    )
