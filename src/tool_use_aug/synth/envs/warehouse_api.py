"""Stateful inventory and dispatch tools for the held-out synthetic dev split."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc

_SKU = ("string", "SKU identifier returned by inventory search.")
_ZONE = ("string", "Exact warehouse zone name.")
_QTY = ("integer", "Positive whole number of units.")
_RESERVATION = ("string", "Reservation ID returned by stock reservation.")
_DISPATCH = ("string", "Dispatch ID returned by creation or listing.")
_STOCK_RESULT = {"stock": ("dict", "On-hand, reserved, and available quantities for this SKU and zone.")}
_DISPATCH_RESULT = {"dispatch": ("dict", "Dispatch record with ID, reservation, destination, and status.")}
DEFAULT_STATE: dict[str, Any] = {
    "accounts": {"operator": "iris-dock"},
    "zones": ["Bulk", "Staging", "Returns"],
    "inventory": {
        "WH801": {
            "name": "Folding pallet sleeve",
            "description": "Reusable loading sleeve for half pallets.",
            "on_hand": {"Bulk": 15, "Staging": 4},
            "reserved": {},
        },
    },
    "reservations": {},
    "dispatches": {},
    "next_reservation_num": 801,
    "next_dispatch_num": 801,
    "current_operator": None,
}

FUNC_DOCS = [
    tool_doc(
        "warehouse_login",
        "Authenticate a warehouse operator.",
        {"operator": ("string", "Operator ID."), "passcode": ("string", "Operator passcode.")},
        {"operator": ("string", "Signed-in operator.")},
    ),
    tool_doc(
        "warehouse_list_zones",
        "List all configured zones in the authenticated warehouse.",
        {},
        {"zones": ("array", "Warehouse zone names.")},
    ),
    tool_doc(
        "warehouse_search_skus",
        "Find SKUs by a name substring and optional stocking zone.",
        {"keyword": ("string", "Case-insensitive substring in the SKU name."), "zone": _ZONE},
        {"items": ("array", "SKU records and their inventory by zone.")},
        defaults={"keyword": "", "zone": ""},
    ),
    tool_doc(
        "warehouse_get_stock", "Read stock levels for one SKU in one zone.", {"sku": _SKU, "zone": _ZONE}, _STOCK_RESULT
    ),
    tool_doc(
        "warehouse_reserve_stock",
        "Reserve available units for a future dispatch.",
        {"sku": _SKU, "zone": _ZONE, "quantity": _QTY},
        {"reservation": ("dict", "Reservation including its ID, SKU, zone, and quantity.")},
    ),
    tool_doc(
        "warehouse_transfer_stock",
        "Move unreserved stock between two different zones.",
        {"sku": _SKU, "from_zone": _ZONE, "to_zone": _ZONE, "quantity": _QTY},
        {"source": ("dict", "Updated source stock."), "destination": ("dict", "Updated destination stock.")},
    ),
    tool_doc(
        "warehouse_receive_stock",
        "Receive new units of an existing SKU into a zone.",
        {"sku": _SKU, "zone": _ZONE, "quantity": _QTY},
        _STOCK_RESULT,
    ),
    tool_doc(
        "warehouse_create_dispatch",
        "Create a pending dispatch for an unused reservation.",
        {
            "reservation_id": _RESERVATION,
            "label": ("string", "Exact dispatch label."),
            "destination": ("string", "Exact delivery destination."),
        },
        _DISPATCH_RESULT,
    ),
    tool_doc(
        "warehouse_get_dispatch",
        "Read one dispatch and its current status.",
        {"dispatch_id": _DISPATCH},
        _DISPATCH_RESULT,
    ),
    tool_doc(
        "warehouse_ship_dispatch",
        "Ship a pending dispatch and deduct its reserved stock.",
        {"dispatch_id": _DISPATCH},
        _DISPATCH_RESULT,
    ),
    tool_doc(
        "warehouse_cancel_dispatch",
        "Cancel a pending dispatch and release its reserved stock.",
        {"dispatch_id": _DISPATCH},
        _DISPATCH_RESULT,
    ),
    tool_doc(
        "warehouse_list_dispatches",
        "List dispatches with an optional exact label filter.",
        {"label": ("string", "Exact dispatch label, or empty to list all.")},
        {"dispatches": ("array", "Dispatch records, including IDs and statuses.")},
        defaults={"label": ""},
    ),
]


class WarehouseAPI:
    """Track stock, reservations, and the lifecycle of simulated dispatches."""

    def __init__(self) -> None:
        self.accounts: dict[str, str] = {}
        self.zones: list[str] = []
        self.inventory: dict[str, dict[str, Any]] = {}
        self.reservations: dict[str, dict[str, Any]] = {}
        self.dispatches: dict[str, dict[str, Any]] = {}
        self.next_reservation_num: int = 1
        self.next_dispatch_num: int = 1
        self.current_operator: str | None = None

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        state = deepcopy(DEFAULT_STATE | scenario)
        self.accounts = state["accounts"]
        self.zones = state["zones"]
        self.inventory = state["inventory"]
        self.reservations = state["reservations"]
        self.dispatches = state["dispatches"]
        self.next_reservation_num = state["next_reservation_num"]
        self.next_dispatch_num = state["next_dispatch_num"]
        self.current_operator = state["current_operator"]
        if long_context:
            groups = ("crate dividers", "packing tubes", "mesh inserts", "cushion rolls", "corner guards")
            materials = ("coated fibre", "recycled polythene", "moulded pulp", "unbleached paper")
            finishes = ("distribution", "inspection", "returns", "cold storage")
            for idx in range(1, state.get("rich_context_records", 80) + 1):
                group = groups[idx % len(groups)]
                material = materials[(idx // len(groups)) % len(materials)]
                purpose = finishes[idx % len(finishes)]
                self.inventory.setdefault(
                    f"WHLC{idx:03d}",
                    {
                        "name": f"Surplus {group} batch {idx:03d}",
                        "description": f"{material.title()} {group} from the {purpose} programme. "
                        f"Cases of {4 + idx % 8} have a paper inspection slip and must be kept under cover.",
                        "on_hand": {zone: 3 + (idx * (number + 1)) % 26 for number, zone in enumerate(self.zones)},
                        "reserved": {},
                    },
                )

    def _stock(self, sku: str, zone: str) -> dict[str, Any]:
        item = self.inventory[sku]
        on_hand = item["on_hand"].get(zone, 0)
        reserved = item["reserved"].get(zone, 0)
        return {"sku": sku, "zone": zone, "on_hand": on_hand, "reserved": reserved, "available": on_hand - reserved}

    def _valid_stock(self, sku: str, zone: str) -> bool:
        return self.current_operator is not None and sku in self.inventory and zone in self.zones

    def _finish_dispatch(self, dispatch_id: str, ship: bool) -> dict[str, Any]:
        dispatch = self.dispatches.get(dispatch_id)
        if self.current_operator is None or dispatch is None or dispatch["status"] != "pending":
            return {"error": "A signed-in operator and pending dispatch are required."}
        reservation = self.reservations[dispatch["reservation_id"]]
        sku, zone, quantity = reservation["sku"], reservation["zone"], reservation["quantity"]
        item = self.inventory[sku]
        item["reserved"][zone] -= quantity
        if ship:
            item["on_hand"][zone] -= quantity
        status = "shipped" if ship else "cancelled"
        dispatch["status"] = status
        reservation["status"] = status
        return self.warehouse_get_dispatch(dispatch_id)

    def warehouse_login(self, operator: str, passcode: str) -> dict[str, Any]:
        """Authenticate one warehouse operator.

        Args:
            operator: Operator identifier.
            passcode: Operator's exact passcode.

        Returns:
            Signed-in operator or an authentication error.
        """
        if operator not in self.accounts or self.accounts[operator] != passcode:
            return {"error": "Invalid warehouse credentials."}
        self.current_operator = operator
        return {"operator": operator}

    def warehouse_list_zones(self) -> dict[str, Any]:
        """List configured warehouse zones.

        Returns:
            Configured zone names or an authentication error.
        """
        if self.current_operator is None:
            return {"error": "Warehouse authentication required."}
        return {"zones": sorted(self.zones)}

    def warehouse_search_skus(self, keyword: str = "", zone: str = "") -> dict[str, Any]:
        """Search the warehouse catalogue.

        Args:
            keyword: Case-insensitive substring of the item name.
            zone: Optional stocking zone, even if its stock is exhausted.

        Returns:
            Matched SKU records or an access or zone error.
        """
        if self.current_operator is None or (zone and zone not in self.zones):
            return {"error": "Unknown zone or warehouse authentication required."}
        return {
            "items": [
                {"sku": sku, **deepcopy(item)}
                for sku, item in sorted(self.inventory.items())
                if keyword.casefold() in item["name"].casefold() and (not zone or zone in item["on_hand"])
            ]
        }

    def warehouse_get_stock(self, sku: str, zone: str) -> dict[str, Any]:
        """Read stock quantities in one location.

        Args:
            sku: SKU identifier.
            zone: Warehouse zone.

        Returns:
            On-hand, reserved and available quantities or a validation error.
        """
        if not self._valid_stock(sku, zone):
            return {"error": "Unknown SKU or zone, or warehouse authentication required."}
        return {"stock": self._stock(sku, zone)}

    def warehouse_reserve_stock(self, sku: str, zone: str, quantity: int) -> dict[str, Any]:
        """Reserve part of the available stock for dispatch.

        Args:
            sku: SKU identifier.
            zone: Zone to reserve stock in.
            quantity: Positive number of units.

        Returns:
            Created reservation or a stock or validation error.
        """
        if not self._valid_stock(sku, zone) or quantity <= 0:
            return {"error": "Valid stock coordinates, quantity, and authentication are required."}
        if self._stock(sku, zone)["available"] < quantity:
            return {"error": "Insufficient available stock."}
        reservation_id = f"RES{self.next_reservation_num}"
        while reservation_id in self.reservations:
            self.next_reservation_num += 1
            reservation_id = f"RES{self.next_reservation_num}"
        self.next_reservation_num += 1
        stock = self.inventory[sku]["reserved"]
        stock[zone] = stock.get(zone, 0) + quantity
        reservation = {"sku": sku, "zone": zone, "quantity": quantity, "status": "reserved"}
        self.reservations[reservation_id] = reservation
        return {"reservation": {"reservation_id": reservation_id, **reservation}}

    def warehouse_transfer_stock(self, sku: str, from_zone: str, to_zone: str, quantity: int) -> dict[str, Any]:
        """Transfer unreserved stock without changing total inventory.

        Args:
            sku: SKU identifier.
            from_zone: Source zone.
            to_zone: Distinct destination zone.
            quantity: Positive number of units.

        Returns:
            Both updated zone balances or a stock or validation error.
        """
        if not self._valid_stock(sku, from_zone) or to_zone not in self.zones or from_zone == to_zone or quantity <= 0:
            return {"error": "Valid distinct stock zones, quantity, and authentication are required."}
        if self._stock(sku, from_zone)["available"] < quantity:
            return {"error": "Insufficient available stock for transfer."}
        stock = self.inventory[sku]["on_hand"]
        stock[from_zone] -= quantity
        stock[to_zone] = stock.get(to_zone, 0) + quantity
        return {"source": self._stock(sku, from_zone), "destination": self._stock(sku, to_zone)}

    def warehouse_receive_stock(self, sku: str, zone: str, quantity: int) -> dict[str, Any]:
        """Add received units to a configured zone.

        Args:
            sku: Existing SKU identifier.
            zone: Receiving zone.
            quantity: Positive number of units received.

        Returns:
            Updated stock or a validation error.
        """
        if not self._valid_stock(sku, zone) or quantity <= 0:
            return {"error": "Valid stock coordinates, quantity, and authentication are required."}
        stock = self.inventory[sku]["on_hand"]
        stock[zone] = stock.get(zone, 0) + quantity
        return {"stock": self._stock(sku, zone)}

    def warehouse_create_dispatch(self, reservation_id: str, label: str, destination: str) -> dict[str, Any]:
        """Create a pending dispatch using an unused reservation.

        Args:
            reservation_id: ID of a reservation available for dispatch.
            label: Exact label used for tracking.
            destination: Exact delivery destination.

        Returns:
            Created dispatch or a validation error.
        """
        reservation = self.reservations.get(reservation_id)
        if self.current_operator is None or reservation is None or reservation["status"] != "reserved":
            return {"error": "An unused reservation and authentication are required."}
        if not label.strip() or not destination.strip():
            return {"error": "Dispatch label and delivery destination are required."}
        dispatch_id = f"DSP{self.next_dispatch_num}"
        while dispatch_id in self.dispatches:
            self.next_dispatch_num += 1
            dispatch_id = f"DSP{self.next_dispatch_num}"
        self.next_dispatch_num += 1
        self.dispatches[dispatch_id] = {
            "reservation_id": reservation_id,
            "label": label,
            "destination": destination,
            "status": "pending",
        }
        reservation["status"] = "pending"
        return self.warehouse_get_dispatch(dispatch_id)

    def warehouse_get_dispatch(self, dispatch_id: str) -> dict[str, Any]:
        """Read a shipment record.

        Args:
            dispatch_id: Dispatch identifier.

        Returns:
            Dispatch details or an access error.
        """
        dispatch = self.dispatches.get(dispatch_id)
        if self.current_operator is None or dispatch is None:
            return {"error": "Unknown dispatch or warehouse authentication required."}
        return {"dispatch": {"dispatch_id": dispatch_id, **dispatch}}

    def warehouse_ship_dispatch(self, dispatch_id: str) -> dict[str, Any]:
        """Consume the reserved units and mark a dispatch shipped.

        Args:
            dispatch_id: Pending dispatch identifier.

        Returns:
            Updated dispatch or a status error.
        """
        return self._finish_dispatch(dispatch_id, ship=True)

    def warehouse_cancel_dispatch(self, dispatch_id: str) -> dict[str, Any]:
        """Release the reserved units and cancel a pending dispatch.

        Args:
            dispatch_id: Pending dispatch identifier.

        Returns:
            Updated dispatch or a status error.
        """
        return self._finish_dispatch(dispatch_id, ship=False)

    def warehouse_list_dispatches(self, label: str = "") -> dict[str, Any]:
        """List dispatches by exact label.

        Args:
            label: Exact label to match, or empty for all dispatches.

        Returns:
            Matching dispatch records or an authentication error.
        """
        if self.current_operator is None:
            return {"error": "Warehouse authentication required."}
        return {
            "dispatches": [
                {"dispatch_id": key, **value}
                for key, value in sorted(self.dispatches.items())
                if not label or label == value["label"]
            ]
        }
