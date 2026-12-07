"""Enforce a deterministic incident workflow in a simulated on-call desk."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "operators": {"desk": "iris-ops"},
    "schedule": {"2028-01-08": {"primary": "Lea Wynn", "backup": "Samir Moss"}},
    "runbooks": {
        "RB101": {"title": "Display queue service", "instruction": "Check the visual queue and notify the duty desk."}
    },
    "incidents": {},
    "current_operator": None,
    "next_incident_num": 301,
}


class IncidentDeskAPI:
    """Track on-call ownership, triage, mitigation, and closure."""

    def __init__(self) -> None:
        self.operators: dict[str, str] = {}
        self.schedule: dict[str, dict[str, str]] = {}
        self.runbooks: dict[str, dict[str, Any]] = {}
        self.incidents: dict[str, dict[str, Any]] = {}
        self.current_operator: str | None = None
        self.next_incident_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.operators, self.schedule, self.runbooks = state["operators"], state["schedule"], state["runbooks"]
        self.incidents, self.current_operator, self.next_incident_num = (
            state["incidents"],
            state["current_operator"],
            state["next_incident_num"],
        )
        if long_context:
            for idx in range(state.get("rich_context_records", 69)):
                row = archive_record(
                    idx,
                    ("display interruptions", "intake backlog", "schedule delays", "queue alerts"),
                    "Record start time, triage owner and mitigation status before the desk handover.",
                )
                self.runbooks.setdefault(
                    f"RBARCH{idx:04d}",
                    {**row, "instruction": "Review the public status notice and route to the duty lead."},
                )

    def _active(self, incident_id: str) -> dict[str, Any] | None:
        return self.incidents.get(incident_id) if self.current_operator is not None else None

    def _result(self, incident_id: str) -> dict[str, Any]:
        return {"incident_id": incident_id, **deepcopy(self.incidents[incident_id])}

    def inc_login(self, operator: str, passcode: str) -> dict[str, Any]:
        """Authenticate an incident desk operator.

        Args:
            operator: Incident desk operator identifier.
            passcode: Exact simulator account passcode.

        Returns:
            Result containing operator, or a structured error.
        """
        if operator not in self.operators or self.operators[operator] != passcode:
            return {"error": "Invalid incident desk credentials."}
        self.current_operator = operator
        return {"operator": operator}

    def inc_on_call(self, day: str) -> dict[str, Any]:
        """Read both on-call contacts for a scheduled date.

        Args:
            day: Date in YYYY-MM-DD format.

        Returns:
            Result containing day, primary, backup, or a structured error.
        """
        if self.current_operator is None:
            return {"error": "Sign in to view the on-call schedule."}
        if day not in self.schedule:
            return {"error": f"No on-call shift is configured for {day}."}
        return {"day": day, **self.schedule[day]}

    def inc_search_runbooks(self, keyword: str = "") -> dict[str, Any]:
        """Find runbooks by case-insensitive title substring.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.

        Returns:
            Result containing runbooks, or a structured error.
        """
        if self.current_operator is None:
            return {"error": "Sign in before searching runbooks."}
        return {
            "runbooks": [
                {"runbook_id": key, **row}
                for key, row in sorted(self.runbooks.items())
                if keyword.casefold() in row["title"].casefold()
            ]
        }

    def inc_open(self, title: str, severity: str, runbook_id: str) -> dict[str, Any]:
        """Open a new incident using an existing runbook and severity.

        Args:
            title: Exact title of the incident.
            severity: Incident severity, low, medium, or high.
            runbook_id: Runbook ID returned by search.

        Returns:
            Result containing incident id, title, status, or a structured error.
        """
        if self.current_operator is None or runbook_id not in self.runbooks or not title.strip():
            return {"error": "Authentication, a title and an existing runbook are required."}
        if severity not in {"low", "medium", "high"}:
            return {"error": "Severity must be low, medium or high."}
        key = f"INC{self.next_incident_num}"
        while key in self.incidents:
            self.next_incident_num += 1
            key = f"INC{self.next_incident_num}"
        self.next_incident_num += 1
        self.incidents[key] = {
            "title": title,
            "severity": severity,
            "runbook_id": runbook_id,
            "status": "open",
            "owner": "",
            "opened_by": self.current_operator,
            "escalated": False,
            "mitigation": "",
            "postmortem": [],
        }
        return self._result(key)

    def inc_get(self, incident_id: str) -> dict[str, Any]:
        """Read one incident and its current status.

        Args:
            incident_id: Incident ID returned by creation or listing.

        Returns:
            Result containing incident id, title, status, owner, or a structured error.
        """
        if self._active(incident_id) is None:
            return {"error": "Unknown incident or incident desk authentication required."}
        return self._result(incident_id)

    def inc_list(self, status: str = "") -> dict[str, Any]:
        """List incidents with an optional exact status filter.

        Args:
            status: Exact status filter, or empty for all.

        Returns:
            Result containing incidents, or a structured error.
        """
        if self.current_operator is None:
            return {"error": "Sign in before listing incidents."}
        return {
            "incidents": [
                self._result(key)
                for key, item in sorted(self.incidents.items())
                if not status or item["status"] == status
            ]
        }

    def inc_acknowledge(self, incident_id: str) -> dict[str, Any]:
        """Acknowledge an open incident and start its triage.

        Args:
            incident_id: Incident ID returned by creation or listing.

        Returns:
            Result containing incident id, status, owner, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] != "open":
            return {"error": "Only an open incident can be acknowledged by a signed-in operator."}
        item["status"], item["owner"] = "acknowledged", self.current_operator
        return self._result(incident_id)

    def inc_assign(self, incident_id: str, owner: str) -> dict[str, Any]:
        """Assign an acknowledged or escalated incident to a named operator.

        Args:
            incident_id: Incident ID returned by creation or listing.
            owner: Exact operator or team name.

        Returns:
            Result containing incident id, status, owner, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] not in {"acknowledged", "escalated"} or not owner.strip():
            return {"error": "Acknowledge the incident first and provide a nonempty owner."}
        item["owner"] = owner
        return self._result(incident_id)

    def inc_escalate(self, incident_id: str) -> dict[str, Any]:
        """Escalate an acknowledged high-severity incident.

        Args:
            incident_id: Incident ID returned by creation or listing.

        Returns:
            Result containing incident id, status, escalated, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] != "acknowledged" or item["severity"] != "high":
            return {"error": "Acknowledge the high-severity incident before escalating."}
        item["status"], item["escalated"] = "escalated", True
        return self._result(incident_id)

    def inc_mitigate(self, incident_id: str, note: str) -> dict[str, Any]:
        """Record mitigation after acknowledgement and any required escalation.

        Args:
            incident_id: Incident ID returned by creation or listing.
            note: Exact note to attach.

        Returns:
            Result containing incident id, status, mitigation, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] not in {"acknowledged", "escalated"} or not note.strip():
            return {"error": "Supply a mitigation note for an acknowledged incident."}
        if item["severity"] == "high" and not item["escalated"]:
            return {"error": "Escalate a high-severity incident before recording mitigation."}
        item["status"], item["mitigation"] = "mitigated", note
        return self._result(incident_id)

    def inc_add_postmortem(self, incident_id: str, note: str) -> dict[str, Any]:
        """Attach a note to a mitigated or closed incident.

        Args:
            incident_id: Incident ID returned by creation or listing.
            note: Exact note to attach.

        Returns:
            Result containing incident id, status, postmortem, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] not in {"mitigated", "closed"} or not note.strip():
            return {"error": "A mitigated incident and nonempty postmortem note are required."}
        item["postmortem"].append(note)
        return self._result(incident_id)

    def inc_close(self, incident_id: str) -> dict[str, Any]:
        """Close an incident after mitigation and a postmortem note.

        Args:
            incident_id: Incident ID returned by creation or listing.

        Returns:
            Result containing incident id, status, or a structured error.
        """
        item = self._active(incident_id)
        if item is None or item["status"] != "mitigated" or not item["postmortem"]:
            return {"error": "Record mitigation and a postmortem note before closing."}
        item["status"] = "closed"
        return self._result(incident_id)


FUNC_DOCS = [
    tool_doc(
        "inc_login",
        "Authenticate an incident desk operator.",
        {
            "operator": ("string", "Incident desk operator identifier."),
            "passcode": ("string", "Exact simulator account passcode."),
        },
        {"operator": ("string", "Operator.")},
    ),
    tool_doc(
        "inc_on_call",
        "Read both on-call contacts for a scheduled date.",
        {"day": ("string", "Date in YYYY-MM-DD format.")},
        {"day": ("string", "Day."), "primary": ("string", "Primary."), "backup": ("string", "Backup.")},
    ),
    tool_doc(
        "inc_search_runbooks",
        "Find runbooks by case-insensitive title substring.",
        {"keyword": ("string", "Case-insensitive substring filter, or empty for all.")},
        {"runbooks": ("array", "Runbooks.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "inc_open",
        "Open a new incident using an existing runbook and severity.",
        {
            "title": ("string", "Exact title of the incident."),
            "severity": ("string", "Incident severity, low, medium, or high."),
            "runbook_id": ("string", "Runbook ID returned by search."),
        },
        {
            "incident_id": ("string", "Incident id."),
            "title": ("string", "Title."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "inc_get",
        "Read one incident and its current status.",
        {"incident_id": ("string", "Incident ID returned by creation or listing.")},
        {
            "incident_id": ("string", "Incident id."),
            "title": ("string", "Title."),
            "status": ("string", "Current lifecycle status."),
            "owner": ("string", "Owner."),
        },
    ),
    tool_doc(
        "inc_list",
        "List incidents with an optional exact status filter.",
        {"status": ("string", "Exact status filter, or empty for all.")},
        {"incidents": ("array", "Incidents.")},
        defaults={"status": ""},
    ),
    tool_doc(
        "inc_acknowledge",
        "Acknowledge an open incident and start its triage.",
        {"incident_id": ("string", "Incident ID returned by creation or listing.")},
        {
            "incident_id": ("string", "Incident id."),
            "status": ("string", "Current lifecycle status."),
            "owner": ("string", "Owner."),
        },
    ),
    tool_doc(
        "inc_assign",
        "Assign an acknowledged or escalated incident to a named operator.",
        {
            "incident_id": ("string", "Incident ID returned by creation or listing."),
            "owner": ("string", "Exact operator or team name."),
        },
        {
            "incident_id": ("string", "Incident id."),
            "status": ("string", "Current lifecycle status."),
            "owner": ("string", "Owner."),
        },
    ),
    tool_doc(
        "inc_escalate",
        "Escalate an acknowledged high-severity incident.",
        {"incident_id": ("string", "Incident ID returned by creation or listing.")},
        {
            "incident_id": ("string", "Incident id."),
            "status": ("string", "Current lifecycle status."),
            "escalated": ("boolean", "Escalated."),
        },
    ),
    tool_doc(
        "inc_mitigate",
        "Record mitigation after acknowledgement and any required escalation.",
        {
            "incident_id": ("string", "Incident ID returned by creation or listing."),
            "note": ("string", "Exact note to attach."),
        },
        {
            "incident_id": ("string", "Incident id."),
            "status": ("string", "Current lifecycle status."),
            "mitigation": ("string", "Mitigation."),
        },
    ),
    tool_doc(
        "inc_add_postmortem",
        "Attach a note to a mitigated or closed incident.",
        {
            "incident_id": ("string", "Incident ID returned by creation or listing."),
            "note": ("string", "Exact note to attach."),
        },
        {
            "incident_id": ("string", "Incident id."),
            "status": ("string", "Current lifecycle status."),
            "postmortem": ("array", "Postmortem."),
        },
    ),
    tool_doc(
        "inc_close",
        "Close an incident after mitigation and a postmortem note.",
        {"incident_id": ("string", "Incident ID returned by creation or listing.")},
        {"incident_id": ("string", "Incident id."), "status": ("string", "Current lifecycle status.")},
    ),
]
