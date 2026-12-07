"""In-memory berth, crane, and cargo operations for a training terminal."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "operators": {"planner": "agate-pier"},
    "vessels": {"VS301": {"name": "Cedar Tern", "day": "2034-08-17", "berth": "", "crane": "", "capacity": 3}},
    "berths": {"Pier Birch": {"cranes": ["Hoist One", "Hoist Two"]}},
    "containers": {
        "CN301": {"label": "Display frames", "hold": True, "clearance": "paper-release", "location": "yard"}
    },
    "movements": {},
    "next_movement_num": 501,
    "archive": [],
    "operator": None,
}


class ShipDockAPI:
    """Manage virtual berth reservations and the cargo movement journal."""

    def __init__(self) -> None:
        self._load_scenario({})

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.operators: dict[str, str] = state["operators"]
        self.vessels: dict[str, dict[str, Any]] = state["vessels"]
        self.berths: dict[str, dict[str, Any]] = state["berths"]
        self.containers: dict[str, dict[str, Any]] = state["containers"]
        self.movements: dict[str, dict[str, Any]] = state["movements"]
        self.next_movement_num: int = state["next_movement_num"]
        self.archive: list[dict[str, Any]] = state["archive"]
        self.operator: str | None = state["operator"]
        if long_context:
            self.archive.extend(
                archive_record(
                    index,
                    ("berth sheet", "crane assignment", "yard tally"),
                    "Match each booking slip to the terminal log.",
                )
                for index in range(state.get("rich_context_records", 65))
            )

    def dock_login(self, operator: str, passcode: str) -> dict[str, Any]:
        """Authenticate a terminal planner.

        Args:
            operator: Terminal planner username.
            passcode: Planner passcode.

        Returns:
            Operator name or a structured error.
        """
        if not passcode or self.operators.get(operator) != passcode:
            return {"error": "Terminal credentials were rejected."}
        self.operator = operator
        return {"operator": operator}

    def dock_list_vessels(self, keyword: str = "", day: str = "") -> dict[str, Any]:
        """Read the vessel schedule.

        Args:
            keyword: Case-insensitive vessel name filter.
            day: Optional arrival date.

        Returns:
            Matching scheduled vessels or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a terminal session first."}
        return {
            "vessels": [
                {"vessel_id": key, **row}
                for key, row in sorted(self.vessels.items())
                if (not day or row["day"] == day) and keyword.casefold() in row["name"].casefold()
            ]
        }

    def dock_list_berths(self) -> dict[str, Any]:
        """Read berth names and their cranes.

        Returns:
            Berth inventory or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a terminal session first."}
        return {"berths": deepcopy(self.berths)}

    def dock_assign_berth(self, vessel_id: str, berth: str) -> dict[str, Any]:
        """Assign an unoccupied berth for the vessel's arrival day.

        Args:
            vessel_id: Scheduled vessel identifier.
            berth: Exact berth name.

        Returns:
            Berth assignment or a structured error.
        """
        vessel = self.vessels.get(vessel_id)
        if self.operator is None or vessel is None or berth not in self.berths:
            return {"error": "Sign in and choose a known vessel and berth."}
        if any(
            key != vessel_id and item["day"] == vessel["day"] and item["berth"] == berth
            for key, item in self.vessels.items()
        ):
            return {"error": "This berth is already assigned on the vessel's arrival day."}
        if vessel["berth"] != berth:
            vessel.update(berth=berth, crane="")
        return {"vessel_id": vessel_id, "berth": berth}

    def dock_allocate_crane(self, vessel_id: str, crane: str) -> dict[str, Any]:
        """Assign a crane serving the vessel's berth.

        Args:
            vessel_id: Vessel with a berth assignment.
            crane: Exact crane name at that berth.

        Returns:
            Crane assignment or a structured error.
        """
        vessel = self.vessels.get(vessel_id)
        if self.operator is None or vessel is None or not vessel["berth"]:
            return {"error": "Sign in and assign a berth before selecting a crane."}
        if crane not in self.berths[vessel["berth"]]["cranes"]:
            return {"error": "The crane does not serve the vessel's berth."}
        if any(
            key != vessel_id and item["day"] == vessel["day"] and item["crane"] == crane
            for key, item in self.vessels.items()
        ):
            return {"error": "The crane is already allocated on the vessel's arrival day."}
        vessel["crane"] = crane
        return {"vessel_id": vessel_id, "crane": crane}

    def dock_list_containers(self, keyword: str = "") -> dict[str, Any]:
        """Search cargo by label.

        Args:
            keyword: Optional case-insensitive cargo label filter.

        Returns:
            Cargo identifiers and locations or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a terminal session first."}
        return {
            "containers": [
                {"container_id": key, "label": row["label"], "location": row["location"]}
                for key, row in sorted(self.containers.items())
                if keyword.casefold() in row["label"].casefold()
            ]
        }

    def dock_check_customs(self, container_id: str) -> dict[str, Any]:
        """Read whether cargo has an outstanding customs hold.

        Args:
            container_id: Cargo registry identifier.

        Returns:
            Hold status or a structured error.
        """
        if self.operator is None or container_id not in self.containers:
            return {"error": "Open a terminal session and select known cargo."}
        return {"container_id": container_id, "hold": self.containers[container_id]["hold"]}

    def dock_clear_customs(self, container_id: str, release_code: str) -> dict[str, Any]:
        """Record an authorized customs release.

        Args:
            container_id: Held cargo identifier.
            release_code: Reference supplied by customs.

        Returns:
            Updated hold status or a structured error.
        """
        row = self.containers.get(container_id)
        if (
            self.operator is None
            or row is None
            or not row["hold"]
            or not release_code
            or row["clearance"] != release_code
        ):
            return {"error": "An active hold and matching customs release are required."}
        row["hold"] = False
        return {"container_id": container_id, "hold": False}

    def _move(self, vessel_id: str, container_id: str, *, loading: bool) -> dict[str, Any]:
        vessel, cargo = self.vessels.get(vessel_id), self.containers.get(container_id)
        if self.operator is None or vessel is None or cargo is None or not vessel["berth"] or not vessel["crane"]:
            return {"error": "Sign in and allocate a berth and crane for the vessel before moving cargo."}
        if cargo["hold"]:
            return {"error": "Cargo remains on customs hold."}
        if loading:
            if cargo["location"] != "yard":
                return {"error": "Only yard containers can be loaded."}
            if sum(item["location"] == vessel_id for item in self.containers.values()) >= vessel["capacity"]:
                return {"error": "The vessel's cargo capacity has been reached."}
        elif cargo["location"] != vessel_id:
            return {"error": "The container is not on this vessel."}
        key = f"MOVE{self.next_movement_num}"
        while key in self.movements:
            self.next_movement_num += 1
            key = f"MOVE{self.next_movement_num}"
        self.next_movement_num += 1
        cargo["location"] = vessel_id if loading else "yard"
        row = {"movement_id": key, "vessel_id": vessel_id, "container_id": container_id, "location": cargo["location"]}
        self.movements[key] = row
        return dict(row)

    def dock_load_container(self, vessel_id: str, container_id: str) -> dict[str, Any]:
        """Load cleared yard cargo onto an assigned vessel.

        Args:
            vessel_id: Vessel with a berth and crane.
            container_id: Yard cargo to load.

        Returns:
            Movement reference or a structured error.
        """
        return self._move(vessel_id, container_id, loading=True)

    def dock_unload_container(self, vessel_id: str, container_id: str) -> dict[str, Any]:
        """Unload cleared cargo from an assigned vessel.

        Args:
            vessel_id: Vessel carrying the cargo.
            container_id: Cargo to return to the yard.

        Returns:
            Movement reference or a structured error.
        """
        return self._move(vessel_id, container_id, loading=False)

    def dock_manifest(self, vessel_id: str) -> dict[str, Any]:
        """Read the vessel's current cargo manifest.

        Args:
            vessel_id: Scheduled vessel identifier.

        Returns:
            Onboard cargo and the vessel identifier or a structured error.
        """
        if self.operator is None or vessel_id not in self.vessels:
            return {"error": "Open a terminal session and select a scheduled vessel."}
        return {
            "vessel_id": vessel_id,
            "cargo": [
                {"container_id": key, "label": row["label"]}
                for key, row in sorted(self.containers.items())
                if row["location"] == vessel_id
            ],
        }

    def dock_audit(self, keyword: str = "") -> dict[str, Any]:
        """Read the terminal's movement and archived planning records.

        Args:
            keyword: Optional case-insensitive record filter.

        Returns:
            Matching audit entries or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a terminal session first."}
        records = [*self.movements.values(), *self.archive]
        return {"records": deepcopy([record for record in records if keyword.casefold() in str(record).casefold()])}


_OPERATOR = ("string", "Terminal planner name.")
_VESSEL = ("string", "Vessel identifier from the schedule.")
_BERTH = ("string", "Exact berth name.")
_CRANE = ("string", "Exact crane name.")
_CARGO = ("string", "Container identifier from the yard list.")
_FILTER = ("string", "Case-insensitive filter. Empty returns all records.")
_HOLD = {"container_id": _CARGO, "hold": ("boolean", "Whether customs still holds the cargo.")}
_TRANSFER = {"vessel_id": _VESSEL, "container_id": _CARGO}
_MOVEMENT = {
    **_TRANSFER,
    "movement_id": ("string", "New movement reference."),
    "location": ("string", "Resulting cargo location."),
}

FUNC_DOCS = [
    tool_doc(
        "dock_login",
        "Open a terminal planning session.",
        {"operator": _OPERATOR, "passcode": ("string", "Planner passcode.")},
        {"operator": _OPERATOR},
    ),
    tool_doc(
        "dock_list_vessels",
        "Read the vessel schedule by name and arrival date.",
        {"keyword": _FILTER, "day": ("string", "Optional ISO arrival date.")},
        {"vessels": ("array", "Vessel schedule.")},
        defaults={"keyword": "", "day": ""},
    ),
    tool_doc(
        "dock_list_berths", "Read terminal berth and crane inventory.", {}, {"berths": ("dict", "Berths and cranes.")}
    ),
    tool_doc(
        "dock_assign_berth",
        "Assign a berth when it is free on the arrival date.",
        {"vessel_id": _VESSEL, "berth": _BERTH},
        {"vessel_id": _VESSEL, "berth": _BERTH},
    ),
    tool_doc(
        "dock_allocate_crane",
        "Assign a crane that serves the vessel's berth.",
        {"vessel_id": _VESSEL, "crane": _CRANE},
        {"vessel_id": _VESSEL, "crane": _CRANE},
    ),
    tool_doc(
        "dock_list_containers",
        "Search cargo records by label.",
        {"keyword": _FILTER},
        {"containers": ("array", "Matching cargo.")},
        defaults={"keyword": ""},
    ),
    tool_doc("dock_check_customs", "Check cargo for an active customs hold.", {"container_id": _CARGO}, _HOLD),
    tool_doc(
        "dock_clear_customs",
        "Record a matching authorized customs release.",
        {"container_id": _CARGO, "release_code": ("string", "Customs release reference.")},
        _HOLD,
    ),
    tool_doc("dock_load_container", "Load cleared yard cargo onto the berthed vessel.", _TRANSFER, _MOVEMENT),
    tool_doc("dock_unload_container", "Return cleared onboard cargo to the yard.", _TRANSFER, _MOVEMENT),
    tool_doc(
        "dock_manifest",
        "Read the current onboard cargo of a vessel.",
        {"vessel_id": _VESSEL},
        {"vessel_id": _VESSEL, "cargo": ("array", "Onboard cargo.")},
    ),
    tool_doc(
        "dock_audit",
        "Read movement and historical planning records.",
        {"keyword": _FILTER},
        {"records": ("array", "Audit entries.")},
        defaults={"keyword": ""},
    ),
]
