"""A virtual box office with a seat state machine and date-aware promos."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "patrons": {"P301": "cedar-box"},
    "day": "2028-01-08",
    "shows": {
        "SHOW301": {
            "title": "Lantern quartet",
            "day": "2028-02-11",
            "venue": "Atrium",
            "price": 32.0,
            "seats": {"A1": "free", "A2": "free", "B1": "free"},
        }
    },
    "promos": {
        "FLOOR10": {"expires": "2028-02-28", "percent": 10.0},
        "EARLY15": {"expires": "2027-12-31", "percent": 15.0},
    },
    "holds": {},
    "orders": {},
    "current_patron": None,
    "next_hold_num": 901,
    "next_order_num": 801,
}


class BoxOfficeAPI:
    """Hold, price, sell, exchange, and release simulated tickets."""

    def __init__(self) -> None:
        self.patrons: dict[str, str] = {}
        self.day: str = ""
        self.shows: dict[str, dict[str, Any]] = {}
        self.promos: dict[str, dict[str, Any]] = {}
        self.holds: dict[str, dict[str, Any]] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.current_patron: str | None = None
        self.next_hold_num: int = 1
        self.next_order_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.patrons, self.day, self.shows, self.promos = (
            state["patrons"],
            state["day"],
            state["shows"],
            state["promos"],
        )
        self.holds, self.orders, self.current_patron = state["holds"], state["orders"], state["current_patron"]
        self.next_hold_num, self.next_order_num = state["next_hold_num"], state["next_order_num"]
        if long_context:
            for idx in range(state.get("rich_context_records", 68)):
                row = archive_record(
                    idx,
                    ("student matinee", "string recital", "gallery reading", "chamber concert"),
                    "Review the performance note and seating arrangement at the venue desk.",
                )
                self.shows.setdefault(
                    f"SHOWARCH{idx:04d}",
                    {
                        "title": row["title"],
                        "day": row["date"],
                        "venue": ("Atrium", "Studio", "Recital Room")[idx % 3],
                        "price": 18.0 + idx % 24,
                        "seats": {"A1": "sold", "A2": "free", "B1": "free"},
                        "programme": row["note"],
                    },
                )

    def _hold(self, hold_id: str) -> dict[str, Any] | None:
        hold = self.holds.get(hold_id)
        if (
            self.current_patron is None
            or hold is None
            or hold["patron"] != self.current_patron
            or hold["status"] != "held"
        ):
            return None
        return hold

    def _order(self, order_id: str) -> dict[str, Any] | None:
        order = self.orders.get(order_id)
        if self.current_patron is None or order is None or order["patron"] != self.current_patron:
            return None
        return order

    def box_login(self, patron_id: str, passcode: str) -> dict[str, Any]:
        """Authenticate a box office patron.

        Args:
            patron_id: Box office patron identifier.
            passcode: Exact simulator account passcode.

        Returns:
            Result containing patron id, or a structured error.
        """
        if patron_id not in self.patrons or self.patrons[patron_id] != passcode:
            return {"error": "Invalid box office credentials."}
        self.current_patron = patron_id
        return {"patron_id": patron_id}

    def box_search_shows(self, keyword: str = "", day: str = "") -> dict[str, Any]:
        """Find shows by title substring and optional exact performance date.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.
            day: Date in YYYY-MM-DD format.

        Returns:
            Result containing shows, or a structured error.
        """
        return {
            "shows": [
                {"show_id": key, **{k: v for k, v in show.items() if k != "seats"}}
                for key, show in sorted(self.shows.items())
                if (not day or show["day"] == day) and keyword.casefold() in show["title"].casefold()
            ]
        }

    def box_seat_map(self, show_id: str) -> dict[str, Any]:
        """Read the free, held, and sold seats for a show.

        Args:
            show_id: Show ID returned by search.

        Returns:
            Result containing show id, seats, or a structured error.
        """
        if show_id not in self.shows:
            return {"error": "Unknown performance for the seat map."}
        return {"show_id": show_id, "seats": dict(sorted(self.shows[show_id]["seats"].items()))}

    def box_hold_seats(self, show_id: str, seats: list[str]) -> dict[str, Any]:
        """Hold distinct available seats for the signed-in patron.

        Args:
            show_id: Show ID returned by search.
            seats: Distinct seat labels from the show seat map.

        Returns:
            Result containing hold id, show id, seats, status, or a structured error.
        """
        if self.current_patron is None or show_id not in self.shows or not seats or len(set(seats)) != len(seats):
            return {"error": "Sign in and choose distinct seats on a known show."}
        seat_map = self.shows[show_id]["seats"]
        if any(seat_map.get(seat) != "free" for seat in seats):
            return {"error": "Every requested seat must appear as free on the seat map."}
        key = f"BOXH{self.next_hold_num}"
        while key in self.holds:
            self.next_hold_num += 1
            key = f"BOXH{self.next_hold_num}"
        self.next_hold_num += 1
        for seat in seats:
            seat_map[seat] = "held"
        self.holds[key] = {"patron": self.current_patron, "show_id": show_id, "seats": sorted(seats), "status": "held"}
        return {"hold_id": key, **deepcopy(self.holds[key])}

    def box_release_hold(self, hold_id: str) -> dict[str, Any]:
        """Release the signed-in patron's active hold.

        Args:
            hold_id: Hold ID returned when the hold was placed.

        Returns:
            Result containing hold id, show id, seats, status, or a structured error.
        """
        hold = self._hold(hold_id)
        if hold is None:
            return {"error": "Choose an active hold belonging to the signed-in patron."}
        for seat in hold["seats"]:
            self.shows[hold["show_id"]]["seats"][seat] = "free"
        hold["status"] = "released"
        return {"hold_id": hold_id, **deepcopy(hold)}

    def box_validate_promo(self, code: str) -> dict[str, Any]:
        """Report whether a promo is active on the scenario date and its discount.

        Args:
            code: Promo code to check.

        Returns:
            Result containing code, active, expires, percent, or a structured error.
        """
        promo = self.promos.get(code)
        if promo is None:
            return {"error": "The promo code is unknown."}
        return {"code": code, "active": promo["expires"] >= self.day, **promo}

    def box_quote(self, hold_id: str, code: str = "") -> dict[str, Any]:
        """Calculate the total for held seats and an optional active promo.

        Args:
            hold_id: Hold ID returned when the hold was placed.
            code: Promo code, or empty when no promotion is requested.

        Returns:
            Result containing hold id, subtotal, discount, total, or a structured error.
        """
        hold = self._hold(hold_id)
        if hold is None:
            return {"error": "A live seat hold under this patron is required."}
        promo = self.box_validate_promo(code) if code else {"active": True, "percent": 0}
        if not promo.get("active"):
            return {"error": "Use an active promo code or omit the discount."}
        subtotal = round(self.shows[hold["show_id"]]["price"] * len(hold["seats"]), 2)
        discount = round(subtotal * promo["percent"] / 100, 2)
        return {"hold_id": hold_id, "subtotal": subtotal, "discount": discount, "total": round(subtotal - discount, 2)}

    def box_purchase(self, hold_id: str, code: str = "") -> dict[str, Any]:
        """Purchase held seats and apply an optional active discount.

        Args:
            hold_id: Hold ID returned when the hold was placed.
            code: Promo code, or empty when no promotion is requested.

        Returns:
            Result containing order id, show id, seats, total, status, or a structured error.
        """
        quote = self.box_quote(hold_id, code)
        if "error" in quote:
            return quote
        hold = self.holds[hold_id]
        key = f"TIX{self.next_order_num}"
        while key in self.orders:
            self.next_order_num += 1
            key = f"TIX{self.next_order_num}"
        self.next_order_num += 1
        hold["status"] = "purchased"
        for seat in hold["seats"]:
            self.shows[hold["show_id"]]["seats"][seat] = "sold"
        self.orders[key] = {
            "patron": self.current_patron,
            "show_id": hold["show_id"],
            "seats": list(hold["seats"]),
            "status": "paid",
            "total": quote["total"],
            "code": code,
        }
        return self.box_get_order(key)

    def box_get_order(self, order_id: str) -> dict[str, Any]:
        """Read an order belonging to the signed-in patron.

        Args:
            order_id: Ticket order ID returned by purchase or listing.

        Returns:
            Result containing order id, show id, seats, total, status, or a structured error.
        """
        item = self._order(order_id)
        return {"order_id": order_id, **deepcopy(item)} if item else {"error": "No accessible box office order."}

    def box_list_orders(self) -> dict[str, Any]:
        """List all orders for the signed-in patron.

        Returns:
            Result containing orders, or a structured error.
        """
        if self.current_patron is None:
            return {"error": "Box office authentication required."}
        return {
            "orders": [
                self.box_get_order(key)
                for key, order in sorted(self.orders.items())
                if order["patron"] == self.current_patron
            ]
        }

    def box_exchange_seat(self, order_id: str, old_seat: str, new_seat: str) -> dict[str, Any]:
        """Exchange an ordered seat for a free seat at the same show.

        Args:
            order_id: Ticket order ID returned by purchase or listing.
            old_seat: Label of the ordered seat to give up.
            new_seat: Label of the free replacement seat.

        Returns:
            Result containing order id, seats, status, or a structured error.
        """
        order = self._order(order_id)
        if order is None or order["status"] != "paid" or old_seat not in order["seats"]:
            return {"error": "Select a seat in an accessible paid order."}
        seat_map = self.shows[order["show_id"]]["seats"]
        if seat_map.get(new_seat) != "free":
            return {"error": "The replacement seat must be free on the same show."}
        seat_map[old_seat], seat_map[new_seat] = "free", "sold"
        order["seats"] = sorted(new_seat if seat == old_seat else seat for seat in order["seats"])
        return self.box_get_order(order_id)

    def box_cancel_order(self, order_id: str) -> dict[str, Any]:
        """Cancel a paid order before show day and release its seats.

        Args:
            order_id: Ticket order ID returned by purchase or listing.

        Returns:
            Result containing order id, status, refund, or a structured error.
        """
        order = self._order(order_id)
        if order is None or order["status"] != "paid":
            return {"error": "Only an accessible paid order can be cancelled."}
        show = self.shows[order["show_id"]]
        if show["day"] <= self.day:
            return {"error": "Cancellation is unavailable on or after the performance date."}
        for seat in order["seats"]:
            show["seats"][seat] = "free"
        order.update(status="cancelled", refund=order["total"])
        return self.box_get_order(order_id)


FUNC_DOCS = [
    tool_doc(
        "box_login",
        "Authenticate a box office patron.",
        {
            "patron_id": ("string", "Box office patron identifier."),
            "passcode": ("string", "Exact simulator account passcode."),
        },
        {"patron_id": ("string", "Patron id.")},
    ),
    tool_doc(
        "box_search_shows",
        "Find shows by title substring and optional exact performance date.",
        {
            "keyword": ("string", "Case-insensitive substring filter, or empty for all."),
            "day": ("string", "Date in YYYY-MM-DD format."),
        },
        {"shows": ("array", "Shows.")},
        defaults={"keyword": "", "day": ""},
    ),
    tool_doc(
        "box_seat_map",
        "Read the free, held, and sold seats for a show.",
        {"show_id": ("string", "Show ID returned by search.")},
        {"show_id": ("string", "Show id."), "seats": ("dict", "Seats.")},
    ),
    tool_doc(
        "box_hold_seats",
        "Hold distinct available seats for the signed-in patron.",
        {
            "show_id": ("string", "Show ID returned by search."),
            "seats": ("array", "Distinct seat labels from the show seat map."),
        },
        {
            "hold_id": ("string", "Hold id."),
            "show_id": ("string", "Show id."),
            "seats": ("array", "Seats."),
            "status": ("string", "Current lifecycle status."),
        },
        item_types={"seats": "string"},
    ),
    tool_doc(
        "box_release_hold",
        "Release the signed-in patron's active hold.",
        {"hold_id": ("string", "Hold ID returned when the hold was placed.")},
        {
            "hold_id": ("string", "Hold id."),
            "show_id": ("string", "Show id."),
            "seats": ("array", "Seats."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "box_validate_promo",
        "Report whether a promo is active on the scenario date and its discount.",
        {"code": ("string", "Promo code to check.")},
        {
            "code": ("string", "Code."),
            "active": ("boolean", "Whether the promo can be used on the scenario date."),
            "expires": ("string", "Expires."),
            "percent": ("float", "Percent."),
        },
    ),
    tool_doc(
        "box_quote",
        "Calculate the total for held seats and an optional active promo.",
        {
            "hold_id": ("string", "Hold ID returned when the hold was placed."),
            "code": ("string", "Promo code, or empty when no promotion is requested."),
        },
        {
            "hold_id": ("string", "Hold id."),
            "subtotal": ("float", "Subtotal."),
            "discount": ("float", "Discount."),
            "total": ("float", "Calculated total."),
        },
        defaults={"code": ""},
    ),
    tool_doc(
        "box_purchase",
        "Purchase held seats and apply an optional active discount.",
        {
            "hold_id": ("string", "Hold ID returned when the hold was placed."),
            "code": ("string", "Promo code, or empty when no promotion is requested."),
        },
        {
            "order_id": ("string", "Order id."),
            "show_id": ("string", "Show id."),
            "seats": ("array", "Seats."),
            "total": ("float", "Calculated total."),
            "status": ("string", "Current lifecycle status."),
        },
        defaults={"code": ""},
    ),
    tool_doc(
        "box_get_order",
        "Read an order belonging to the signed-in patron.",
        {"order_id": ("string", "Ticket order ID returned by purchase or listing.")},
        {
            "order_id": ("string", "Order id."),
            "show_id": ("string", "Show id."),
            "seats": ("array", "Seats."),
            "total": ("float", "Calculated total."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc("box_list_orders", "List all orders for the signed-in patron.", {}, {"orders": ("array", "Orders.")}),
    tool_doc(
        "box_exchange_seat",
        "Exchange an ordered seat for a free seat at the same show.",
        {
            "order_id": ("string", "Ticket order ID returned by purchase or listing."),
            "old_seat": ("string", "Label of the ordered seat to give up."),
            "new_seat": ("string", "Label of the free replacement seat."),
        },
        {
            "order_id": ("string", "Order id."),
            "seats": ("array", "Seats."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "box_cancel_order",
        "Cancel a paid order before show day and release its seats.",
        {"order_id": ("string", "Ticket order ID returned by purchase or listing.")},
        {
            "order_id": ("string", "Order id."),
            "status": ("string", "Current lifecycle status."),
            "refund": ("float", "Refund."),
        },
    ),
]
