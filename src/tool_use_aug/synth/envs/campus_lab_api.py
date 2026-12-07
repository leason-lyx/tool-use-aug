"""A held-out campus maker-lab with training and reservation checks."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "members": {"BDG301": {"name": "Teal Workshop", "pin": "7653", "certifications": ["Paper Craft"]}},
    "equipment": {
        "EQ301": {
            "name": "Paper assembly bench",
            "certification": "Paper Craft",
            "location": "Annex",
            "slots": {"2028-01-12": ["09:00", "11:00"]},
        }
    },
    "materials": {"paper sleeves": 20},
    "reservations": {},
    "usage": [],
    "checkouts": [],
    "next_reservation_num": 301,
    "current_member": None,
}


class CampusLabAPI:
    """Manage equipment reservations and usage reports in a fictional maker-lab."""

    def __init__(self) -> None:
        self.members: dict[str, dict[str, Any]] = {}
        self.equipment: dict[str, dict[str, Any]] = {}
        self.materials: dict[str, int] = {}
        self.reservations: dict[str, dict[str, Any]] = {}
        self.usage: list[dict[str, Any]] = []
        self.checkouts: list[dict[str, Any]] = []
        self.next_reservation_num: int = 1
        self.current_member: str | None = None

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.members, self.equipment, self.materials = state["members"], state["equipment"], state["materials"]
        self.reservations, self.usage, self.checkouts = state["reservations"], state["usage"], state["checkouts"]
        self.next_reservation_num, self.current_member = state["next_reservation_num"], state["current_member"]
        if long_context:
            for idx in range(state.get("rich_context_records", 80)):
                row = archive_record(
                    idx,
                    ("photo stand", "binding press", "sorting table", "paper assembly bench"),
                    "Use the room inventory note to distinguish this station from duplicate benches.",
                )
                self.equipment.setdefault(
                    f"EQARCH{idx:04d}",
                    {
                        "name": row["title"],
                        "certification": "Studio Induction",
                        "location": row["reference"],
                        "details": row["note"],
                        "slots": {row["date"]: ["09:00", "14:00"]},
                    },
                )

    def _reservation(self, reservation_id: str) -> dict[str, Any] | None:
        item = self.reservations.get(reservation_id)
        if self.current_member is None or item is None or item["member"] != self.current_member:
            return None
        return item

    def _free(self, equipment_id: str, day: str) -> list[str]:
        occupied = {
            row["slot"]
            for row in self.reservations.values()
            if row["equipment_id"] == equipment_id and row["day"] == day and row["status"] == "reserved"
        }
        return sorted(set(self.equipment[equipment_id]["slots"].get(day, [])) - occupied)

    def lab_login(self, badge_id: str, pin: str) -> dict[str, Any]:
        """Authenticate a maker-lab member with a badge and PIN.

        Args:
            badge_id: Campus lab member badge identifier.
            pin: Exact badge PIN.

        Returns:
            Result containing badge id, or a structured error.
        """
        member = self.members.get(badge_id)
        if member is None or member["pin"] != pin:
            return {"error": "Invalid campus lab badge or PIN."}
        self.current_member = badge_id
        return {"badge_id": badge_id}

    def lab_verify_certification(self, certification: str) -> dict[str, Any]:
        """Verify whether the signed-in member holds a named safety certification.

        Args:
            certification: Exact name of the certification to verify.

        Returns:
            Result containing certification, verified, or a structured error.
        """
        if self.current_member is None:
            return {"error": "Badge login required to check certification."}
        current = self.members[self.current_member]["certifications"]
        return {"certification": certification, "verified": certification in current}

    def lab_search_equipment(self, keyword: str = "") -> dict[str, Any]:
        """Find equipment names, locations, and required certifications.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.

        Returns:
            Result containing equipment, or a structured error.
        """
        if self.current_member is None:
            return {"error": "Badge login required to search equipment."}
        return {
            "equipment": [
                {"equipment_id": key, **{k: v for k, v in row.items() if k != "slots"}}
                for key, row in sorted(self.equipment.items())
                if keyword.casefold() in row["name"].casefold()
            ]
        }

    def lab_availability(self, equipment_id: str, day: str) -> dict[str, Any]:
        """Read unreserved bench times for an equipment station on one date.

        Args:
            equipment_id: Equipment ID returned by search.
            day: Date in YYYY-MM-DD format.

        Returns:
            Result containing equipment id, day, slots, or a structured error.
        """
        if self.current_member is None or equipment_id not in self.equipment:
            return {"error": "An authenticated member and known equipment station are required."}
        return {"equipment_id": equipment_id, "day": day, "slots": self._free(equipment_id, day)}

    def lab_reserve(self, equipment_id: str, day: str, slot: str) -> dict[str, Any]:
        """Reserve a free bench slot for a certified member.

        Args:
            equipment_id: Equipment ID returned by search.
            day: Date in YYYY-MM-DD format.
            slot: Exact local start time in HH:MM format.

        Returns:
            Result containing reservation id, equipment id, day, slot, status, or a structured error.
        """
        if self.current_member is None or equipment_id not in self.equipment:
            return {"error": "Sign in and choose a known equipment station."}
        required = self.equipment[equipment_id]["certification"]
        if required not in self.members[self.current_member]["certifications"]:
            return {"error": f"Certification {required!r} is required for this bench."}
        if slot not in self._free(equipment_id, day):
            return {"error": "The requested bench time is occupied or unavailable."}
        key = f"LABRES{self.next_reservation_num}"
        while key in self.reservations:
            self.next_reservation_num += 1
            key = f"LABRES{self.next_reservation_num}"
        self.next_reservation_num += 1
        self.reservations[key] = {
            "member": self.current_member,
            "equipment_id": equipment_id,
            "day": day,
            "slot": slot,
            "status": "reserved",
        }
        return {"reservation_id": key, **self.reservations[key]}

    def lab_reschedule(self, reservation_id: str, day: str, slot: str) -> dict[str, Any]:
        """Move an active reservation to a free time on the same equipment.

        Args:
            reservation_id: Bench reservation ID from the booking or member list.
            day: Date in YYYY-MM-DD format.
            slot: Exact local start time in HH:MM format.

        Returns:
            Result containing reservation id, equipment id, day, slot, status, or a structured error.
        """
        item = self._reservation(reservation_id)
        if item is None or item["status"] != "reserved":
            return {"error": "Choose an active reservation belonging to the signed-in member."}
        if slot not in self._free(item["equipment_id"], day):
            return {"error": "The new slot is occupied or unavailable."}
        item.update(day=day, slot=slot)
        return {"reservation_id": reservation_id, **item}

    def lab_cancel(self, reservation_id: str) -> dict[str, Any]:
        """Cancel a reservation and release the booked bench time.

        Args:
            reservation_id: Bench reservation ID from the booking or member list.

        Returns:
            Result containing reservation id, status, or a structured error.
        """
        item = self._reservation(reservation_id)
        if item is None or item["status"] != "reserved":
            return {"error": "Only an active reservation of the signed-in member can be cancelled."}
        item["status"] = "cancelled"
        return {"reservation_id": reservation_id, **item}

    def lab_checkout_consumables(self, reservation_id: str, material: str, quantity: int) -> dict[str, Any]:
        """Deduct available consumables against an active reservation.

        Args:
            reservation_id: Bench reservation ID from the booking or member list.
            material: Name of the consumable to check out.
            quantity: Positive whole number of units.

        Returns:
            Result containing reservation id, material, quantity, remaining, or a structured error.
        """
        item = self._reservation(reservation_id)
        if item is None or item["status"] != "reserved":
            return {"error": "An active reservation is required for consumables."}
        if not 0 < quantity <= self.materials.get(material, 0):
            return {"error": "Choose a stocked material and a quantity within its supply."}
        self.materials[material] -= quantity
        record = {"reservation_id": reservation_id, "material": material, "quantity": quantity}
        self.checkouts.append(record)
        return {**record, "remaining": self.materials[material]}

    def lab_log_usage(self, reservation_id: str, report: str) -> dict[str, Any]:
        """Record a usage report against the signed-in member's reservation.

        Args:
            reservation_id: Bench reservation ID from the booking or member list.
            report: Exact usage report text.

        Returns:
            Result containing reservation id, report, or a structured error.
        """
        item = self._reservation(reservation_id)
        if item is None or item["status"] != "reserved" or not report.strip():
            return {"error": "Usage logging requires an active reservation and nonempty report."}
        row = {"reservation_id": reservation_id, "report": report}
        self.usage.append(row)
        return row.copy()

    def lab_list_reservations(self, include_cancelled: bool = False) -> dict[str, Any]:
        """List member reservations, optionally including cancelled records.

        Args:
            include_cancelled: Whether to include cancelled reservations.

        Returns:
            Result containing reservations, or a structured error.
        """
        if self.current_member is None:
            return {"error": "Badge login required to list reservations."}
        return {
            "reservations": [
                {"reservation_id": key, **deepcopy(row)}
                for key, row in sorted(self.reservations.items())
                if row["member"] == self.current_member and (include_cancelled or row["status"] == "reserved")
            ]
        }


FUNC_DOCS = [
    tool_doc(
        "lab_login",
        "Authenticate a maker-lab member with a badge and PIN.",
        {"badge_id": ("string", "Campus lab member badge identifier."), "pin": ("string", "Exact badge PIN.")},
        {"badge_id": ("string", "Badge id.")},
    ),
    tool_doc(
        "lab_verify_certification",
        "Verify whether the signed-in member holds a named safety certification.",
        {"certification": ("string", "Exact name of the certification to verify.")},
        {"certification": ("string", "Certification."), "verified": ("boolean", "Verified.")},
    ),
    tool_doc(
        "lab_search_equipment",
        "Find equipment names, locations, and required certifications.",
        {"keyword": ("string", "Case-insensitive substring filter, or empty for all.")},
        {"equipment": ("array", "Equipment.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "lab_availability",
        "Read unreserved bench times for an equipment station on one date.",
        {
            "equipment_id": ("string", "Equipment ID returned by search."),
            "day": ("string", "Date in YYYY-MM-DD format."),
        },
        {
            "equipment_id": ("string", "Equipment id."),
            "day": ("string", "Day."),
            "slots": ("array", "Available times or allocated slot count."),
        },
    ),
    tool_doc(
        "lab_reserve",
        "Reserve a free bench slot for a certified member.",
        {
            "equipment_id": ("string", "Equipment ID returned by search."),
            "day": ("string", "Date in YYYY-MM-DD format."),
            "slot": ("string", "Exact local start time in HH:MM format."),
        },
        {
            "reservation_id": ("string", "Reservation id."),
            "equipment_id": ("string", "Equipment id."),
            "day": ("string", "Day."),
            "slot": ("string", "Slot."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "lab_reschedule",
        "Move an active reservation to a free time on the same equipment.",
        {
            "reservation_id": ("string", "Bench reservation ID from the booking or member list."),
            "day": ("string", "Date in YYYY-MM-DD format."),
            "slot": ("string", "Exact local start time in HH:MM format."),
        },
        {
            "reservation_id": ("string", "Reservation id."),
            "equipment_id": ("string", "Equipment id."),
            "day": ("string", "Day."),
            "slot": ("string", "Slot."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "lab_cancel",
        "Cancel a reservation and release the booked bench time.",
        {"reservation_id": ("string", "Bench reservation ID from the booking or member list.")},
        {"reservation_id": ("string", "Reservation id."), "status": ("string", "Current lifecycle status.")},
    ),
    tool_doc(
        "lab_checkout_consumables",
        "Deduct available consumables against an active reservation.",
        {
            "reservation_id": ("string", "Bench reservation ID from the booking or member list."),
            "material": ("string", "Name of the consumable to check out."),
            "quantity": ("integer", "Positive whole number of units."),
        },
        {
            "reservation_id": ("string", "Reservation id."),
            "material": ("string", "Material."),
            "quantity": ("integer", "Quantity."),
            "remaining": ("integer", "Remaining."),
        },
    ),
    tool_doc(
        "lab_log_usage",
        "Record a usage report against the signed-in member's reservation.",
        {
            "reservation_id": ("string", "Bench reservation ID from the booking or member list."),
            "report": ("string", "Exact usage report text."),
        },
        {"reservation_id": ("string", "Reservation id."), "report": ("string", "Report.")},
    ),
    tool_doc(
        "lab_list_reservations",
        "List member reservations, optionally including cancelled records.",
        {"include_cancelled": ("boolean", "Whether to include cancelled reservations.")},
        {"reservations": ("array", "Reservations.")},
        defaults={"include_cancelled": False},
    ),
]
