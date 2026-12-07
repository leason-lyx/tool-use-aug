"""Held-out CalendarAPI environment for meeting scheduling and room conflict management."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import calendar_archive

DEFAULT_STATE: dict[str, Any] = {
    "accounts": {"maya@acme.org": "cal2026"},
    "rooms": ["Cedar", "Maple", "Birch"],
    "events": {
        "EVT101": {
            "title": "Weekly Sync",
            "date": "2026-06-10",
            "start_hour": 10,
            "end_hour": 11,
            "room_name": "Cedar",
            "attendees": ["maya@acme.org", "liam@acme.org"],
            "reminder_minutes": 15,
            "status": "scheduled",
        }
    },
    "next_event_num": 102,
    "current_user": None,
}

_API_PREFIX = (
    "This tool belongs to CalendarAPI, which manages workspace meetings, conference room "
    "availability, attendees, rescheduling, cancellations, and reminders. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "calendar_login",
        "description": f"{_API_PREFIX}Authenticate a calendar user with email and passcode.",
        "parameters": {
            "type": "dict",
            "properties": {
                "user_email": {"type": "string", "description": "Workspace email address."},
                "passcode": {"type": "string", "description": "Account passcode."},
            },
            "required": ["user_email", "passcode"],
        },
        "response": {
            "type": "dict",
            "properties": {"logged_in": {"type": "boolean", "description": "Whether login succeeded."}},
        },
    },
    {
        "name": "calendar_get_login_status",
        "description": f"{_API_PREFIX}Check whether a user is logged in to the calendar.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Authentication status."},
                "user_email": {"type": "string", "description": "Logged-in email or null."},
            },
        },
    },
    {
        "name": "list_calendar_events",
        "description": f"{_API_PREFIX}List scheduled calendar events, optionally filtered to a single YYYY-MM-DD date.",
        "parameters": {
            "type": "dict",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Optional YYYY-MM-DD date filter; empty returns all scheduled events.",
                    "default": "",
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"events": {"type": "array", "description": "Matching scheduled events."}},
        },
    },
    {
        "name": "get_calendar_event",
        "description": f"{_API_PREFIX}Retrieve full details for a specific event ID.",
        "parameters": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Unique event ID (e.g., 'EVT101')."},
            },
            "required": ["event_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"event_id": {"type": "string", "description": "Event details."}},
        },
    },
    {
        "name": "check_room_availability",
        "description": f"{_API_PREFIX}Check if a conference room is free on a given date and 24-hour time range.",
        "parameters": {
            "type": "dict",
            "properties": {
                "room_name": {"type": "string", "description": "Conference room name."},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format."},
                "start_hour": {"type": "integer", "description": "Start hour in 24-hour clock (0-23)."},
                "end_hour": {"type": "integer", "description": "End hour in 24-hour clock (1-24)."},
            },
            "required": ["room_name", "date", "start_hour", "end_hour"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "available": {"type": "boolean", "description": "True if no conflicting event uses the room."},
                "conflicts": {"type": "array", "description": "Conflicting event IDs, if any."},
            },
        },
    },
    {
        "name": "create_calendar_event",
        "description": f"{_API_PREFIX}Schedule a new calendar event after validating room availability.",
        "parameters": {
            "type": "dict",
            "properties": {
                "title": {"type": "string", "description": "Meeting title."},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format."},
                "start_hour": {"type": "integer", "description": "Start hour in 24-hour clock (0-23)."},
                "end_hour": {"type": "integer", "description": "End hour in 24-hour clock (1-24)."},
                "room_name": {
                    "type": "string",
                    "description": "Optional conference room name; empty for virtual meeting.",
                    "default": "",
                },
                "attendees": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of attendee email addresses.",
                    "default": [],
                },
            },
            "required": ["title", "date", "start_hour", "end_hour"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Created event ID."},
                "status": {"type": "string", "description": "Scheduling status."},
            },
        },
    },
    {
        "name": "reschedule_calendar_event",
        "description": f"{_API_PREFIX}Move an existing scheduled event to a new date and hour range.",
        "parameters": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Event ID to reschedule."},
                "new_date": {"type": "string", "description": "New date in YYYY-MM-DD format."},
                "new_start_hour": {"type": "integer", "description": "New start hour (0-23)."},
                "new_end_hour": {"type": "integer", "description": "New end hour (1-24)."},
            },
            "required": ["event_id", "new_date", "new_start_hour", "new_end_hour"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Reschedule confirmation."}},
        },
    },
    {
        "name": "add_event_attendee",
        "description": f"{_API_PREFIX}Invite an additional attendee email to a scheduled event.",
        "parameters": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Event ID to update."},
                "attendee_email": {"type": "string", "description": "Attendee email address to add."},
            },
            "required": ["event_id", "attendee_email"],
        },
        "response": {
            "type": "dict",
            "properties": {"attendees": {"type": "array", "description": "Updated sorted attendee list."}},
        },
    },
    {
        "name": "cancel_calendar_event",
        "description": f"{_API_PREFIX}Cancel an existing scheduled calendar event.",
        "parameters": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Event ID to cancel."},
            },
            "required": ["event_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Cancellation confirmation."}},
        },
    },
    {
        "name": "set_event_reminder",
        "description": f"{_API_PREFIX}Update the reminder lead time in minutes for a scheduled event.",
        "parameters": {
            "type": "dict",
            "properties": {
                "event_id": {"type": "string", "description": "Event ID to update."},
                "minutes_before": {"type": "integer", "description": "Reminder minutes before start (0-1440)."},
            },
            "required": ["event_id", "minutes_before"],
        },
        "response": {
            "type": "dict",
            "properties": {"reminder_minutes": {"type": "integer", "description": "Saved reminder minutes."}},
        },
    },
]


class CalendarAPI:
    """Stateful calendar and conference room simulator compatible with BFCL multi-turn evaluation."""

    def __init__(self) -> None:
        self.accounts: dict[str, str] = {}
        self.rooms: list[str] = []
        self.events: dict[str, dict[str, Any]] = {}
        self.next_event_num: int = 100
        self.current_user: str | None = None
        self._api_description = _API_PREFIX

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load calendar state and optionally inject historical distractor events."""
        defaults = deepcopy(DEFAULT_STATE)
        self.accounts = deepcopy(scenario.get("accounts", defaults["accounts"]))
        self.rooms = list(scenario.get("rooms", defaults["rooms"]))
        self.events = deepcopy(scenario.get("events", defaults["events"]))
        self.next_event_num = int(scenario.get("next_event_num", defaults["next_event_num"]))
        self.current_user = scenario.get("current_user", defaults["current_user"])
        if long_context and (count := scenario.get("rich_context_records", 0)):
            self.events.update(calendar_archive(count, self.rooms))
        elif long_context:
            for idx in range(1, 45):
                event_id = f"EVTLC{idx:03d}"
                if event_id in self.events:
                    continue
                day = ((idx - 1) % 28) + 1
                month = 1 + ((idx - 1) // 28)
                self.events[event_id] = {
                    "title": f"Archived Standing Briefing #{idx}",
                    "date": f"2025-{month:02d}-{day:02d}",
                    "start_hour": 8 + (idx % 8),
                    "end_hour": 9 + (idx % 8),
                    "room_name": self.rooms[idx % len(self.rooms)] if self.rooms else "",
                    "attendees": ["archive-bot@acme.org"],
                    "reminder_minutes": 10,
                    "status": "scheduled",
                }

    def _conflicts(
        self, room_name: str, date: str, start_hour: int, end_hour: int, ignore_event_id: str | None = None
    ) -> list[str]:
        found: list[str] = []
        for event_id in sorted(self.events):
            if event_id == ignore_event_id:
                continue
            event = self.events[event_id]
            if event["status"] != "scheduled" or event["room_name"] != room_name or event["date"] != date:
                continue
            if start_hour < event["end_hour"] and event["start_hour"] < end_hour:
                found.append(event_id)
        return found

    def calendar_login(self, user_email: str, passcode: str) -> dict[str, Any]:
        """Authenticate a calendar account."""
        if self.accounts.get(user_email) != passcode:
            return {"error": "Invalid calendar email or passcode."}
        self.current_user = user_email
        return {"logged_in": True, "user_email": user_email}

    def calendar_get_login_status(self) -> dict[str, Any]:
        """Return calendar authentication state."""
        return {"logged_in": self.current_user is not None, "user_email": self.current_user}

    def list_calendar_events(self, date: str = "") -> dict[str, Any]:
        """List scheduled events, optionally for one date."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        items: list[dict[str, Any]] = []
        for event_id in sorted(self.events):
            event = self.events[event_id]
            if event["status"] != "scheduled":
                continue
            if date and event["date"] != date:
                continue
            items.append({"event_id": event_id, **event})
        return {"events": items}

    def get_calendar_event(self, event_id: str) -> dict[str, Any]:
        """Retrieve one calendar event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        event = self.events.get(event_id)
        if event is None:
            return {"error": f"Event '{event_id}' not found."}
        return {"event_id": event_id, **event}

    def check_room_availability(self, room_name: str, date: str, start_hour: int, end_hour: int) -> dict[str, Any]:
        """Check whether a room is free during the requested slot."""
        if room_name not in self.rooms:
            return {"error": f"Unknown conference room '{room_name}'."}
        if not (0 <= start_hour < end_hour <= 24):
            return {"error": "Invalid time range: require 0 <= start_hour < end_hour <= 24."}
        conflicts = self._conflicts(room_name, date, start_hour, end_hour)
        return {"available": len(conflicts) == 0, "conflicts": conflicts}

    def create_calendar_event(
        self,
        title: str,
        date: str,
        start_hour: int,
        end_hour: int,
        room_name: str = "",
        attendees: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a new scheduled event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        if not (0 <= start_hour < end_hour <= 24):
            return {"error": "Invalid time range: require 0 <= start_hour < end_hour <= 24."}
        if room_name:
            if room_name not in self.rooms:
                return {"error": f"Unknown conference room '{room_name}'."}
            conflicts = self._conflicts(room_name, date, start_hour, end_hour)
            if conflicts:
                return {"error": f"Room '{room_name}' is already booked by {conflicts}."}
        event_id = f"EVT{self.next_event_num}"
        self.next_event_num += 1
        merged_attendees = sorted(dict.fromkeys([self.current_user, *(attendees or [])]))
        self.events[event_id] = {
            "title": title,
            "date": date,
            "start_hour": start_hour,
            "end_hour": end_hour,
            "room_name": room_name,
            "attendees": merged_attendees,
            "reminder_minutes": 15,
            "status": "scheduled",
        }
        return {"event_id": event_id, "status": "scheduled"}

    def reschedule_calendar_event(
        self, event_id: str, new_date: str, new_start_hour: int, new_end_hour: int
    ) -> dict[str, Any]:
        """Reschedule an existing event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        event = self.events.get(event_id)
        if event is None or event["status"] != "scheduled":
            return {"error": f"Scheduled event '{event_id}' not found."}
        if not (0 <= new_start_hour < new_end_hour <= 24):
            return {"error": "Invalid time range: require 0 <= new_start_hour < new_end_hour <= 24."}
        if event["room_name"]:
            conflicts = self._conflicts(
                event["room_name"], new_date, new_start_hour, new_end_hour, ignore_event_id=event_id
            )
            if conflicts:
                return {"error": f"Room '{event['room_name']}' conflicts with {conflicts}."}
        event["date"] = new_date
        event["start_hour"] = new_start_hour
        event["end_hour"] = new_end_hour
        return {"status": f"Rescheduled '{event_id}' to {new_date} {new_start_hour}:00-{new_end_hour}:00."}

    def add_event_attendee(self, event_id: str, attendee_email: str) -> dict[str, Any]:
        """Add an attendee to a scheduled event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        event = self.events.get(event_id)
        if event is None or event["status"] != "scheduled":
            return {"error": f"Scheduled event '{event_id}' not found."}
        if attendee_email not in event["attendees"]:
            event["attendees"] = sorted([*event["attendees"], attendee_email])
        return {"attendees": list(event["attendees"])}

    def cancel_calendar_event(self, event_id: str) -> dict[str, Any]:
        """Cancel a scheduled event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        event = self.events.get(event_id)
        if event is None:
            return {"error": f"Event '{event_id}' not found."}
        if event["status"] == "cancelled":
            return {"error": f"Event '{event_id}' is already cancelled."}
        event["status"] = "cancelled"
        return {"status": f"Cancelled event '{event_id}'."}

    def set_event_reminder(self, event_id: str, minutes_before: int) -> dict[str, Any]:
        """Set reminder lead time on an event."""
        if self.current_user is None:
            return {"error": "Authentication required. Please log in to CalendarAPI."}
        event = self.events.get(event_id)
        if event is None or event["status"] != "scheduled":
            return {"error": f"Scheduled event '{event_id}' not found."}
        if not (0 <= minutes_before <= 1440):
            return {"error": "Reminder must be between 0 and 1440 minutes."}
        event["reminder_minutes"] = minutes_before
        return {"reminder_minutes": minutes_before}
