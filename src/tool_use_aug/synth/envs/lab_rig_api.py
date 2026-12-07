"""A fictional instrument console for state-machine reasoning."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "rigs": {
        "R301": {
            "name": "Amber metrology console",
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
    "events": [],
    "next_run_num": 601,
}
_MODES = frozenset({"survey", "reference", "diagnostic"})


class LabRigAPI:
    """Enforce simulator-only power, calibration, and latch interlocks."""

    def __init__(self) -> None:
        self.rigs: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.next_run_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.rigs, self.events, self.next_run_num = state["rigs"], state["events"], state["next_run_num"]
        if long_context:
            for idx in range(state.get("rich_context_records", 70)):
                row = archive_record(
                    idx,
                    ("reader baseline", "optical reference", "sensor check", "fixture review"),
                    "Review the simulator event summary before updating the instrument register.",
                )
                self.events.append({"rig_id": f"ARCH-R{idx % 6}", "event": "archived_check", **row})

    def _record(self, rig_id: str, event: str) -> dict[str, Any]:
        self.events.append({"rig_id": rig_id, "event": event, "run_id": self.rigs[rig_id]["run_id"]})
        return {"rig_id": rig_id, **self.rigs[rig_id]}

    def rig_list(self) -> dict[str, Any]:
        """List instruments by name and their current mode.

        Returns:
            Result containing rigs, or a structured error.
        """
        return {
            "rigs": [
                {"rig_id": key, "name": row["name"], "mode": row["mode"]} for key, row in sorted(self.rigs.items())
            ]
        }

    def rig_inspect(self, rig_id: str) -> dict[str, Any]:
        """Read instrument status, coolant, and temperature telemetry.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, powered, locked, running, calibrated, coolant, temperature, mode, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        return {"rig_id": rig_id, **rig} if rig is not None else {"error": "Unknown rig."}

    def rig_power_on(self, rig_id: str) -> dict[str, Any]:
        """Power on a powered-off instrument.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, powered, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or rig["powered"]:
            return {"error": "Choose an instrument that is currently powered off."}
        rig["powered"] = True
        return self._record(rig_id, "power_on")

    def rig_power_off(self, rig_id: str) -> dict[str, Any]:
        """Power off an idle instrument and clear calibration and mode.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, powered, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"]:
            return {"error": "Stop the active run before powering off a powered instrument."}
        rig.update(powered=False, calibrated=False, mode="", locked=True)
        return self._record(rig_id, "power_off")

    def rig_unlock_latch(self, rig_id: str) -> dict[str, Any]:
        """Unlock the latch for calibration while the powered instrument is idle.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, locked, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"] or not rig["locked"]:
            return {"error": "Unlocking requires a powered, idle instrument with a locked latch."}
        rig["locked"] = False
        return self._record(rig_id, "unlock_latch")

    def rig_lock_latch(self, rig_id: str) -> dict[str, Any]:
        """Lock the latch on a powered, idle instrument.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, locked, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"] or rig["locked"]:
            return {"error": "Locking requires a powered, idle instrument with an open latch."}
        rig["locked"] = True
        return self._record(rig_id, "lock_latch")

    def rig_calibrate(self, rig_id: str) -> dict[str, Any]:
        """Calibrate a powered idle sensor with the latch open and nominal telemetry.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, calibrated, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"] or rig["locked"]:
            return {"error": "Power on, stop any run, and unlock the latch before calibration."}
        if rig["coolant"] != "ready" or rig["temperature"] != "nominal":
            return {"error": "Calibration is blocked until coolant is ready and temperature is nominal."}
        rig["calibrated"] = True
        return self._record(rig_id, "calibrate")

    def rig_set_mode(self, rig_id: str, mode: str) -> dict[str, Any]:
        """Select survey, reference, or diagnostic mode on an idle powered rig.

        Args:
            rig_id: Instrument ID from the rig list.
            mode: Run mode, survey, reference, or diagnostic.

        Returns:
            Result containing rig id, mode, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"] or mode not in _MODES:
            return {"error": "Choose a powered idle rig and a supported mode."}
        rig["mode"] = mode
        return self._record(rig_id, "set_mode")

    def rig_start(self, rig_id: str) -> dict[str, Any]:
        """Start one run once all configured rig interlocks pass.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, run id, running, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["powered"] or rig["running"]:
            return {"error": "Starting requires a powered idle rig."}
        if not rig["calibrated"] or not rig["locked"] or rig["mode"] not in _MODES:
            return {"error": "Calibrate the sensor, lock the latch, and select a mode before starting."}
        if rig["coolant"] != "ready" or rig["temperature"] != "nominal":
            return {"error": "The coolant and temperature interlocks block this run."}
        rig.update(running=True, run_id=f"RUN{self.next_run_num}")
        self.next_run_num += 1
        return self._record(rig_id, "start")

    def rig_stop(self, rig_id: str) -> dict[str, Any]:
        """Stop the current instrument run.

        Args:
            rig_id: Instrument ID from the rig list.

        Returns:
            Result containing rig id, run id, running, or a structured error.
        """
        rig = self.rigs.get(rig_id)
        if rig is None or not rig["running"]:
            return {"error": "There is no active run on this rig."}
        rig["running"] = False
        return self._record(rig_id, "stop")

    def rig_read_log(self, rig_id: str = "") -> dict[str, Any]:
        """Read the event log, optionally filtered to one rig ID.

        Args:
            rig_id: Optional instrument ID, or empty for the entire event log.

        Returns:
            Result containing events, or a structured error.
        """
        return {"events": [deepcopy(row) for row in self.events if not rig_id or row["rig_id"] == rig_id]}


FUNC_DOCS = [
    tool_doc("rig_list", "List instruments by name and their current mode.", {}, {"rigs": ("array", "Rigs.")}),
    tool_doc(
        "rig_inspect",
        "Read instrument status, coolant, and temperature telemetry.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {
            "rig_id": ("string", "Rig id."),
            "powered": ("boolean", "Powered."),
            "locked": ("boolean", "Locked."),
            "running": ("boolean", "Running."),
            "calibrated": ("boolean", "Calibrated."),
            "coolant": ("string", "Coolant."),
            "temperature": ("string", "Temperature."),
            "mode": ("string", "Mode."),
        },
    ),
    tool_doc(
        "rig_power_on",
        "Power on a powered-off instrument.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "powered": ("boolean", "Powered.")},
    ),
    tool_doc(
        "rig_power_off",
        "Power off an idle instrument and clear calibration and mode.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "powered": ("boolean", "Powered.")},
    ),
    tool_doc(
        "rig_unlock_latch",
        "Unlock the latch for calibration while the powered instrument is idle.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "locked": ("boolean", "Locked.")},
    ),
    tool_doc(
        "rig_lock_latch",
        "Lock the latch on a powered, idle instrument.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "locked": ("boolean", "Locked.")},
    ),
    tool_doc(
        "rig_calibrate",
        "Calibrate a powered idle sensor with the latch open and nominal telemetry.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "calibrated": ("boolean", "Calibrated.")},
    ),
    tool_doc(
        "rig_set_mode",
        "Select survey, reference, or diagnostic mode on an idle powered rig.",
        {
            "rig_id": ("string", "Instrument ID from the rig list."),
            "mode": ("string", "Run mode, survey, reference, or diagnostic."),
        },
        {"rig_id": ("string", "Rig id."), "mode": ("string", "Mode.")},
    ),
    tool_doc(
        "rig_start",
        "Start one run once all configured rig interlocks pass.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "run_id": ("string", "Run id."), "running": ("boolean", "Running.")},
    ),
    tool_doc(
        "rig_stop",
        "Stop the current instrument run.",
        {"rig_id": ("string", "Instrument ID from the rig list.")},
        {"rig_id": ("string", "Rig id."), "run_id": ("string", "Run id."), "running": ("boolean", "Running.")},
    ),
    tool_doc(
        "rig_read_log",
        "Read the event log, optionally filtered to one rig ID.",
        {"rig_id": ("string", "Optional instrument ID, or empty for the entire event log.")},
        {"events": ("array", "Events.")},
        defaults={"rig_id": ""},
    ),
]
