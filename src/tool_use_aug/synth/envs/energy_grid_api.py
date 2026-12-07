"""Discrete training simulation for a microgrid dispatch ledger."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "operators": {"dispatcher": "slate-grid"},
    "stations": {
        "ST301": {
            "name": "Training Yard",
            "breaker_closed": False,
            "authorized": False,
            "ticket": "mock-permit",
            "stored": 12,
            "capacity": 30,
            "reserve": 4,
            "feeders": [6, 4],
            "feeder_limit": 8,
        }
    },
    "tariffs": {"morning": 12, "evening": 21},
    "dispatches": {},
    "next_dispatch_num": 501,
    "operator": None,
    "archive": [],
}


class EnergyGridAPI:
    """Maintain fictional simulation state for permits, storage, and load allocation."""

    def __init__(self) -> None:
        self._load_scenario({})

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.operators: dict[str, str] = state["operators"]
        self.stations: dict[str, dict[str, Any]] = state["stations"]
        self.tariffs: dict[str, int] = state["tariffs"]
        self.dispatches: dict[str, dict[str, Any]] = state["dispatches"]
        self.next_dispatch_num: int = state["next_dispatch_num"]
        self.operator: str | None = state["operator"]
        self.archive: list[dict[str, Any]] = state["archive"]
        if long_context:
            self.archive.extend(
                archive_record(
                    index,
                    ("load ledger", "storage review", "tariff bulletin"),
                    "Compare the simulated dispatch with the review sheet.",
                )
                for index in range(state.get("rich_context_records", 65))
            )

    def _station(self, station_id: str) -> dict[str, Any] | None:
        return self.stations.get(station_id) if self.operator is not None else None

    def power_login(self, operator: str, passcode: str) -> dict[str, Any]:
        """Authenticate a virtual-grid dispatcher.

        Args:
            operator: Training account name.
            passcode: Training account passcode.

        Returns:
            Operator name or a structured error.
        """
        if not passcode or self.operators.get(operator) != passcode:
            return {"error": "Simulator credentials were rejected."}
        self.operator = operator
        return {"operator": operator}

    def power_list_substations(self, keyword: str = "") -> dict[str, Any]:
        """Find fictional substations by name.

        Args:
            keyword: Case-insensitive name filter.

        Returns:
            Matching substation identifiers and names or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a simulator session first."}
        return {
            "stations": [
                {"station_id": key, "name": row["name"]}
                for key, row in sorted(self.stations.items())
                if keyword.casefold() in row["name"].casefold()
            ]
        }

    def power_tariff(self, period: str) -> dict[str, Any]:
        """Read the tariff for a training period.

        Args:
            period: Published period name from the scenario.

        Returns:
            Period and virtual tariff in integer credits or a structured error.
        """
        if self.operator is None or period not in self.tariffs:
            return {"error": "Open a simulator session and choose a published tariff period."}
        return {"period": period, "credits": self.tariffs[period]}

    def power_breaker_status(self, station_id: str) -> dict[str, Any]:
        """Read the simulated breaker and authorization status.

        Args:
            station_id: Substation identifier from search.

        Returns:
            Breaker and authorization flags or a structured error.
        """
        row = self._station(station_id)
        if row is None:
            return {"error": "Sign in and select a known substation."}
        return {"station_id": station_id, "closed": row["breaker_closed"], "authorized": row["authorized"]}

    def power_authorize(self, station_id: str, ticket: str) -> dict[str, Any]:
        """Validate a training permit at the simulator's safety interlock.

        Args:
            station_id: Simulated substation identifier.
            ticket: Instructor-issued simulation permit.

        Returns:
            Breaker and authorization flags or a structured error.
        """
        row = self._station(station_id)
        if row is None or not ticket or row["ticket"] != ticket:
            return {"error": "A valid simulation permit is required for this station."}
        row["authorized"] = True
        return self.power_breaker_status(station_id)

    def power_close_breaker(self, station_id: str) -> dict[str, Any]:
        """Close an open virtual breaker under a verified permit.

        Args:
            station_id: Simulated substation identifier.

        Returns:
            Updated breaker state or a structured error.
        """
        row = self._station(station_id)
        if row is None or not row["authorized"] or row["breaker_closed"]:
            return {"error": "A verified permit and an open simulated breaker are required."}
        row["breaker_closed"] = True
        return self.power_breaker_status(station_id)

    def power_open_breaker(self, station_id: str) -> dict[str, Any]:
        """Open a closed virtual breaker and retire its authorization.

        Args:
            station_id: Simulated substation identifier.

        Returns:
            Updated breaker state or a structured error.
        """
        row = self._station(station_id)
        if row is None or not row["breaker_closed"]:
            return {"error": "Choose a closed virtual breaker in an active session."}
        row.update(breaker_closed=False, authorized=False)
        return self.power_breaker_status(station_id)

    def power_battery_status(self, station_id: str) -> dict[str, Any]:
        """Read simulated storage capacity and reserve.

        Args:
            station_id: Simulated substation identifier.

        Returns:
            Stored units, capacity, and minimum reserve or a structured error.
        """
        row = self._station(station_id)
        if row is None:
            return {"error": "Sign in and select a known substation."}
        return {
            "station_id": station_id,
            "stored": row["stored"],
            "capacity": row["capacity"],
            "reserve": row["reserve"],
        }

    def _dispatch(self, station_id: str, units: int, *, charge: bool) -> dict[str, Any]:
        row = self._station(station_id)
        if row is None or not row["breaker_closed"]:
            return {"error": "Storage dispatch requires a closed simulated breaker."}
        stored = row["stored"] + (units if charge else -units)
        if units <= 0 or not row["reserve"] <= stored <= row["capacity"]:
            return {"error": "The requested dispatch must respect the simulator's reserve and capacity."}
        key = f"DISP{self.next_dispatch_num}"
        while key in self.dispatches:
            self.next_dispatch_num += 1
            key = f"DISP{self.next_dispatch_num}"
        self.next_dispatch_num += 1
        row["stored"] = stored
        entry = {
            "dispatch_id": key,
            "station_id": station_id,
            "units": units,
            "direction": "charge" if charge else "discharge",
            "stored": stored,
        }
        self.dispatches[key] = entry
        return dict(entry)

    def power_charge(self, station_id: str, units: int) -> dict[str, Any]:
        """Add virtual units to a permitted storage bank.

        Args:
            station_id: Simulated substation identifier.
            units: Positive whole training units.

        Returns:
            Dispatch reference and updated virtual storage or a structured error.
        """
        return self._dispatch(station_id, units, charge=True)

    def power_discharge(self, station_id: str, units: int) -> dict[str, Any]:
        """Withdraw virtual units without crossing the storage reserve.

        Args:
            station_id: Simulated substation identifier.
            units: Positive whole training units.

        Returns:
            Dispatch reference and updated virtual storage or a structured error.
        """
        return self._dispatch(station_id, units, charge=False)

    def power_balance_feeders(self, station_id: str, first: int, second: int) -> dict[str, Any]:
        """Redistribute a fixed virtual load within both feeder limits.

        Args:
            station_id: Simulated substation identifier.
            first: Whole training units on the first feeder.
            second: Whole training units on the second feeder.

        Returns:
            Updated feeder allocation or a structured error.
        """
        row = self._station(station_id)
        if row is None or not row["breaker_closed"]:
            return {"error": "Load redistribution requires a closed simulated breaker."}
        if not (0 <= first <= row["feeder_limit"] and 0 <= second <= row["feeder_limit"]):
            return {"error": "Both feeder loads must fit their individual limits."}
        if first + second != sum(row["feeders"]):
            return {"error": "The new loads must conserve the existing total."}
        row["feeders"] = [first, second]
        return {"station_id": station_id, "feeders": list(row["feeders"])}

    def power_audit(self, keyword: str = "") -> dict[str, Any]:
        """Read virtual dispatch telemetry and historical summaries.

        Args:
            keyword: Optional case-insensitive record filter.

        Returns:
            Matching telemetry records or a structured error.
        """
        if self.operator is None:
            return {"error": "Open a simulator session first."}
        records = [*self.dispatches.values(), *self.archive]
        return {"records": deepcopy([entry for entry in records if keyword.casefold() in str(entry).casefold()])}


_OPERATOR = ("string", "Training operator name.")
_STATION = ("string", "Substation identifier from search.")
_UNITS = ("integer", "Positive whole training units.")
_FILTER = ("string", "Case-insensitive filter. Empty returns all records.")
_BREAKER = {
    "station_id": _STATION,
    "closed": ("boolean", "Whether the virtual breaker is closed."),
    "authorized": ("boolean", "Whether the permit has checked out."),
}
_DISPATCH = {
    "station_id": _STATION,
    "dispatch_id": ("string", "New dispatch reference."),
    "units": _UNITS,
    "direction": ("string", "Charge or discharge."),
    "stored": ("integer", "Virtual units remaining in storage."),
}

FUNC_DOCS = [
    tool_doc(
        "power_login",
        "Authenticate for training-grid operations.",
        {"operator": _OPERATOR, "passcode": ("string", "Training account passcode.")},
        {"operator": _OPERATOR},
    ),
    tool_doc(
        "power_list_substations",
        "Find a fictional substation by name.",
        {"keyword": _FILTER},
        {"stations": ("array", "Matching substations.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "power_tariff",
        "Read the tariff for a published training period.",
        {"period": ("string", "Tariff period.")},
        {"period": ("string", "Tariff period."), "credits": ("integer", "Virtual credits per unit.")},
    ),
    tool_doc(
        "power_breaker_status", "Read virtual breaker and authorization status.", {"station_id": _STATION}, _BREAKER
    ),
    tool_doc(
        "power_authorize",
        "Validate the signed simulation permit before closing the breaker.",
        {"station_id": _STATION, "ticket": ("string", "Instructor-issued permit reference.")},
        _BREAKER,
    ),
    tool_doc(
        "power_close_breaker",
        "Close the virtual breaker after validating its permit.",
        {"station_id": _STATION},
        _BREAKER,
    ),
    tool_doc(
        "power_open_breaker", "Open a virtual breaker and retire its authorization.", {"station_id": _STATION}, _BREAKER
    ),
    tool_doc(
        "power_battery_status",
        "Inspect virtual storage and minimum reserve.",
        {"station_id": _STATION},
        {
            "station_id": _STATION,
            "stored": ("integer", "Stored units."),
            "capacity": ("integer", "Capacity."),
            "reserve": ("integer", "Minimum reserve."),
        },
    ),
    tool_doc(
        "power_charge",
        "Add units when a closed breaker and sufficient capacity allow it.",
        {"station_id": _STATION, "units": _UNITS},
        _DISPATCH,
    ),
    tool_doc(
        "power_discharge",
        "Withdraw units when a closed breaker and sufficient reserve allow it.",
        {"station_id": _STATION, "units": _UNITS},
        _DISPATCH,
    ),
    tool_doc(
        "power_balance_feeders",
        "Redistribute the current simulated load within both feeder limits.",
        {
            "station_id": _STATION,
            "first": ("integer", "Load on first feeder."),
            "second": ("integer", "Load on second feeder."),
        },
        {"station_id": _STATION, "feeders": ("array", "Updated feeder assignments.")},
    ),
    tool_doc(
        "power_audit",
        "Read virtual dispatch telemetry and archived summaries.",
        {"keyword": _FILTER},
        {"records": ("array", "Telemetry entries.")},
        defaults={"keyword": ""},
    ),
]
