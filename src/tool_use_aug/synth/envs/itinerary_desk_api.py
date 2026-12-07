"""A simulated desk for transport and lodging holds, bookings, and refunds."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "routes": {
        "RTE101": {
            "name": "Harbour shuttle",
            "day": "2028-01-08",
            "price": 36.0,
            "available": 5,
            "fee": 4.0,
            "refundable": True,
        }
    },
    "stays": {
        "STY101": {
            "name": "Quay guest room",
            "day": "2028-01-08",
            "price": 76.0,
            "available": 2,
            "fee": 8.0,
            "refundable": True,
        }
    },
    "holds": {},
    "bookings": {},
    "next_hold_num": 301,
    "next_booking_num": 601,
}
_POINTS_PER_DOLLAR = 2


class ItineraryDeskAPI:
    """Reserve virtual inventory and enforce confirmation and refund policies."""

    def __init__(self) -> None:
        self.routes: dict[str, dict[str, Any]] = {}
        self.stays: dict[str, dict[str, Any]] = {}
        self.holds: dict[str, dict[str, Any]] = {}
        self.bookings: dict[str, dict[str, Any]] = {}
        self.next_hold_num: int = 1
        self.next_booking_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.routes, self.stays, self.holds, self.bookings = (
            state["routes"],
            state["stays"],
            state["holds"],
            state["bookings"],
        )
        self.next_hold_num, self.next_booking_num = state["next_hold_num"], state["next_booking_num"]
        if long_context:
            for idx in range(state.get("rich_context_records", 73)):
                row = archive_record(
                    idx,
                    ("local shuttle", "river ferry", "station bus", "guest wing"),
                    "Review the service note before selecting a route or accommodation.",
                )
                option = {
                    "name": row["title"],
                    "day": row["date"],
                    "price": 36.0 + idx % 21,
                    "available": idx % 7,
                    "fee": 3.0,
                    "refundable": idx % 4 != 0,
                    "service_note": row["note"],
                    "operator": row["reviewer"],
                }
                self.routes.setdefault(f"RTEARCH{idx:04d}", option)
                self.stays.setdefault(f"STYARCH{idx:04d}", option | {"price": option["price"] + 40.0})

    def _inventory(self, kind: str) -> dict[str, dict[str, Any]]:
        return self.routes if kind == "route" else self.stays

    def _search(self, kind: str, keyword: str, day: str) -> list[dict[str, Any]]:
        return [
            {"option_id": key, **item}
            for key, item in sorted(self._inventory(kind).items())
            if (not day or item["day"] == day) and keyword.casefold() in item["name"].casefold()
        ]

    def _hold(self, kind: str, option_id: str, quantity: int) -> dict[str, Any]:
        item = self._inventory(kind).get(option_id)
        if item is None or not 0 < quantity <= item["available"]:
            return {"error": "Choose an existing option with enough seats or rooms available."}
        key = f"HLD{self.next_hold_num}"
        while key in self.holds:
            self.next_hold_num += 1
            key = f"HLD{self.next_hold_num}"
        self.next_hold_num += 1
        item["available"] -= quantity
        self.holds[key] = {"kind": kind, "option_id": option_id, "quantity": quantity, "status": "held"}
        return {"hold_id": key, **self.holds[key]}

    def trip_search_routes(self, keyword: str = "", day: str = "") -> dict[str, Any]:
        """Find transport options by name and optional service date.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.
            day: Date in YYYY-MM-DD format.

        Returns:
            Result containing routes, or a structured error.
        """
        return {"routes": self._search("route", keyword, day)}

    def trip_search_stays(self, keyword: str = "", day: str = "") -> dict[str, Any]:
        """Find lodging options by name and optional check-in date.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.
            day: Date in YYYY-MM-DD format.

        Returns:
            Result containing stays, or a structured error.
        """
        return {"stays": self._search("stay", keyword, day)}

    def trip_hold_seat(self, option_id: str, quantity: int) -> dict[str, Any]:
        """Place available seats on hold before confirmation.

        Args:
            option_id: Route or room option ID returned by search.
            quantity: Positive whole number of units.

        Returns:
            Result containing hold id, option id, quantity, status, or a structured error.
        """
        return self._hold("route", option_id, quantity)

    def trip_hold_room(self, option_id: str, quantity: int) -> dict[str, Any]:
        """Place available rooms on hold before confirmation.

        Args:
            option_id: Route or room option ID returned by search.
            quantity: Positive whole number of units.

        Returns:
            Result containing hold id, option id, quantity, status, or a structured error.
        """
        return self._hold("stay", option_id, quantity)

    def trip_quote(self, hold_id: str) -> dict[str, Any]:
        """Calculate an active hold's fare, fees, and loyalty points.

        Args:
            hold_id: Hold ID returned when the hold was placed.

        Returns:
            Result containing hold id, subtotal, fee, total, loyalty points, or a structured error.
        """
        hold = self.holds.get(hold_id)
        if hold is None or hold["status"] != "held":
            return {"error": "An active seat or room hold is required for a quote."}
        item = self._inventory(hold["kind"])[hold["option_id"]]
        subtotal = round(hold["quantity"] * item["price"], 2)
        fee = round(hold["quantity"] * item["fee"], 2)
        return {
            "hold_id": hold_id,
            "subtotal": subtotal,
            "fee": fee,
            "total": round(subtotal + fee, 2),
            "loyalty_points": int(subtotal * _POINTS_PER_DOLLAR),
        }

    def trip_release_hold(self, hold_id: str) -> dict[str, Any]:
        """Release unconfirmed capacity back to the same option.

        Args:
            hold_id: Hold ID returned when the hold was placed.

        Returns:
            Result containing hold id, status, or a structured error.
        """
        hold = self.holds.get(hold_id)
        if hold is None or hold["status"] != "held":
            return {"error": "Only an active unused hold can be released."}
        self._inventory(hold["kind"])[hold["option_id"]]["available"] += hold["quantity"]
        hold["status"] = "released"
        return {"hold_id": hold_id, **hold}

    def trip_confirm(self, hold_id: str, traveler: str) -> dict[str, Any]:
        """Confirm a held option for a named traveler.

        Args:
            hold_id: Hold ID returned when the hold was placed.
            traveler: Exact traveler name.

        Returns:
            Result containing booking id, option id, traveler, status, total, or a structured error.
        """
        quote = self.trip_quote(hold_id)
        if "error" in quote or not traveler.strip():
            return {"error": "A live hold and nonempty traveler name are required."}
        hold = self.holds[hold_id]
        key = f"TRIP{self.next_booking_num}"
        while key in self.bookings:
            self.next_booking_num += 1
            key = f"TRIP{self.next_booking_num}"
        self.next_booking_num += 1
        hold["status"] = "confirmed"
        self.bookings[key] = {
            "hold_id": hold_id,
            "kind": hold["kind"],
            "option_id": hold["option_id"],
            "quantity": hold["quantity"],
            "traveler": traveler,
            "status": "confirmed",
            "total": quote["total"],
            "fee": quote["fee"],
            "loyalty_points": quote["loyalty_points"],
        }
        return self._booking_details(key)

    def _booking_details(self, booking_id: str) -> dict[str, Any]:
        return {"booking_id": booking_id, **deepcopy(self.bookings[booking_id])}

    def trip_list_bookings(self, traveler: str = "") -> dict[str, Any]:
        """List bookings, optionally for one exact traveler name.

        Args:
            traveler: Exact traveler name, or empty for all bookings.

        Returns:
            Result containing bookings, or a structured error.
        """
        return {
            "bookings": [
                self._booking_details(key)
                for key, row in sorted(self.bookings.items())
                if not traveler or row["traveler"] == traveler
            ]
        }

    def trip_reschedule(self, booking_id: str, option_id: str) -> dict[str, Any]:
        """Move a confirmed booking to an available option of the same kind and price.

        Args:
            booking_id: Booking ID returned by confirmation or listing.
            option_id: Route or room option ID returned by search.

        Returns:
            Result containing booking id, option id, status, or a structured error.
        """
        record = self.bookings.get(booking_id)
        if record is None or record["status"] != "confirmed":
            return {"error": "Choose a confirmed booking to reschedule."}
        stock = self._inventory(record["kind"])
        previous, target = stock[record["option_id"]], stock.get(option_id)
        if target is None or record["option_id"] == option_id or target["available"] < record["quantity"]:
            return {"error": "Choose a different option of the same kind with sufficient availability."}
        if previous["price"] != target["price"] or previous["fee"] != target["fee"]:
            return {"error": "This desk supports exchanges only at the original fare and fee."}
        previous["available"] += record["quantity"]
        target["available"] -= record["quantity"]
        record["option_id"] = option_id
        return self._booking_details(booking_id)

    def trip_cancel(self, booking_id: str) -> dict[str, Any]:
        """Cancel a confirmed booking when its policy permits a fare refund.

        Args:
            booking_id: Booking ID returned by confirmation or listing.

        Returns:
            Result containing booking id, status, refund, or a structured error.
        """
        record = self.bookings.get(booking_id)
        if record is None or record["status"] != "confirmed":
            return {"error": "Only confirmed itinerary bookings can be cancelled."}
        option = self._inventory(record["kind"])[record["option_id"]]
        if not option["refundable"]:
            return {"error": "The selected option is non-refundable and cannot be cancelled here."}
        option["available"] += record["quantity"]
        record.update(status="cancelled", refund=round(record["total"] - record["fee"], 2), loyalty_points=0)
        return self._booking_details(booking_id)


FUNC_DOCS = [
    tool_doc(
        "trip_search_routes",
        "Find transport options by name and optional service date.",
        {
            "keyword": ("string", "Case-insensitive substring filter, or empty for all."),
            "day": ("string", "Date in YYYY-MM-DD format."),
        },
        {"routes": ("array", "Routes.")},
        defaults={"keyword": "", "day": ""},
    ),
    tool_doc(
        "trip_search_stays",
        "Find lodging options by name and optional check-in date.",
        {
            "keyword": ("string", "Case-insensitive substring filter, or empty for all."),
            "day": ("string", "Date in YYYY-MM-DD format."),
        },
        {"stays": ("array", "Stays.")},
        defaults={"keyword": "", "day": ""},
    ),
    tool_doc(
        "trip_hold_seat",
        "Place available seats on hold before confirmation.",
        {
            "option_id": ("string", "Route or room option ID returned by search."),
            "quantity": ("integer", "Positive whole number of units."),
        },
        {
            "hold_id": ("string", "Hold id."),
            "option_id": ("string", "Option id."),
            "quantity": ("integer", "Quantity."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "trip_hold_room",
        "Place available rooms on hold before confirmation.",
        {
            "option_id": ("string", "Route or room option ID returned by search."),
            "quantity": ("integer", "Positive whole number of units."),
        },
        {
            "hold_id": ("string", "Hold id."),
            "option_id": ("string", "Option id."),
            "quantity": ("integer", "Quantity."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "trip_quote",
        "Calculate an active hold's fare, fees, and loyalty points.",
        {"hold_id": ("string", "Hold ID returned when the hold was placed.")},
        {
            "hold_id": ("string", "Hold id."),
            "subtotal": ("float", "Subtotal."),
            "fee": ("float", "Fee."),
            "total": ("float", "Calculated total."),
            "loyalty_points": ("integer", "Loyalty points."),
        },
    ),
    tool_doc(
        "trip_release_hold",
        "Release unconfirmed capacity back to the same option.",
        {"hold_id": ("string", "Hold ID returned when the hold was placed.")},
        {"hold_id": ("string", "Hold id."), "status": ("string", "Current lifecycle status.")},
    ),
    tool_doc(
        "trip_confirm",
        "Confirm a held option for a named traveler.",
        {
            "hold_id": ("string", "Hold ID returned when the hold was placed."),
            "traveler": ("string", "Exact traveler name."),
        },
        {
            "booking_id": ("string", "Booking id."),
            "option_id": ("string", "Option id."),
            "traveler": ("string", "Traveler."),
            "status": ("string", "Current lifecycle status."),
            "total": ("float", "Calculated total."),
        },
    ),
    tool_doc(
        "trip_list_bookings",
        "List bookings, optionally for one exact traveler name.",
        {"traveler": ("string", "Exact traveler name, or empty for all bookings.")},
        {"bookings": ("array", "Bookings.")},
        defaults={"traveler": ""},
    ),
    tool_doc(
        "trip_reschedule",
        "Move a confirmed booking to an available option of the same kind and price.",
        {
            "booking_id": ("string", "Booking ID returned by confirmation or listing."),
            "option_id": ("string", "Route or room option ID returned by search."),
        },
        {
            "booking_id": ("string", "Booking id."),
            "option_id": ("string", "Option id."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "trip_cancel",
        "Cancel a confirmed booking when its policy permits a fare refund.",
        {"booking_id": ("string", "Booking ID returned by confirmation or listing.")},
        {
            "booking_id": ("string", "Booking id."),
            "status": ("string", "Current lifecycle status."),
            "refund": ("float", "Refund."),
        },
    ),
]
