"""Held-out LibraryAPI environment for synthetic multi-turn tool-use training."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import library_archive

DEFAULT_STATE: dict[str, Any] = {
    "members": {
        "MEM101": {"name": "Elena Park", "pin": "4821", "max_loans": 3, "late_fee": 0.0},
        "MEM102": {"name": "Marcus Cole", "pin": "7390", "max_loans": 3, "late_fee": 4.5},
    },
    "catalog": {
        "BK001": {
            "title": "Distributed Systems Handbook",
            "author": "Nora Lin",
            "genre": "Technology",
            "copies_available": 2,
            "total_copies": 2,
        },
        "BK002": {
            "title": "Urban Architecture Today",
            "author": "David Ortiz",
            "genre": "Design",
            "copies_available": 1,
            "total_copies": 1,
        },
    },
    "loans": [],
    "holds": [],
    "current_member": None,
}

_API_PREFIX = (
    "This tool belongs to LibraryAPI, which manages a public library catalog, "
    "member authentication, book borrowing, renewals, holds, and late fees. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "library_login",
        "description": f"{_API_PREFIX}Authenticate a library member with their member ID and PIN.",
        "parameters": {
            "type": "dict",
            "properties": {
                "member_id": {"type": "string", "description": "Unique library member ID (e.g., 'MEM101')."},
                "pin": {"type": "string", "description": "Four-digit member PIN."},
            },
            "required": ["member_id", "pin"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Whether authentication succeeded."},
                "member_name": {"type": "string", "description": "Authenticated member name."},
            },
        },
    },
    {
        "name": "library_logout",
        "description": f"{_API_PREFIX}Log out the currently authenticated library member.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {"logged_out": {"type": "boolean", "description": "Whether logout succeeded."}},
        },
    },
    {
        "name": "library_get_login_status",
        "description": f"{_API_PREFIX}Return whether a library member is currently logged in and their member ID.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Whether a member is logged in."},
                "member_id": {"type": "string", "description": "Logged-in member ID or null."},
            },
        },
    },
    {
        "name": "search_catalog",
        "description": f"{_API_PREFIX}Search the library catalog by optional keyword, genre, and availability filter.",
        "parameters": {
            "type": "dict",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Case-insensitive substring to match against book title or author.",
                    "default": "",
                },
                "genre": {
                    "type": "string",
                    "description": "Exact genre filter (case-insensitive), or empty for all genres.",
                    "default": "",
                },
                "available_only": {
                    "type": "boolean",
                    "description": "If True, return only books with at least one available copy.",
                    "default": False,
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"books": {"type": "array", "description": "Matching catalog records."}},
        },
    },
    {
        "name": "get_book_details",
        "description": f"{_API_PREFIX}Retrieve complete catalog details for a specific book ID.",
        "parameters": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "Unique book identifier (e.g., 'BK001')."},
            },
            "required": ["book_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"book_id": {"type": "string", "description": "Book identifier and metadata."}},
        },
    },
    {
        "name": "borrow_book",
        "description": f"{_API_PREFIX}Borrow one copy of a book for the authenticated member.",
        "parameters": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "ID of the book to borrow."},
            },
            "required": ["book_id"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "status": {"type": "string", "description": "Loan confirmation message."},
                "due_days": {"type": "integer", "description": "Initial loan duration in days."},
            },
        },
    },
    {
        "name": "return_book",
        "description": f"{_API_PREFIX}Return a currently borrowed book for the authenticated member.",
        "parameters": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "ID of the borrowed book to return."},
            },
            "required": ["book_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Return confirmation message."}},
        },
    },
    {
        "name": "renew_loan",
        "description": f"{_API_PREFIX}Extend the due period of an active loan by 14 days if no one holds the book.",
        "parameters": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "ID of the borrowed book to renew."},
            },
            "required": ["book_id"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "Renewed book ID."},
                "due_days": {"type": "integer", "description": "Updated remaining due days."},
            },
        },
    },
    {
        "name": "place_hold",
        "description": f"{_API_PREFIX}Place a reservation hold on a book that currently has zero copies available.",
        "parameters": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "ID of the unavailable book to place on hold."},
            },
            "required": ["book_id"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "book_id": {"type": "string", "description": "Book ID placed on hold."},
                "queue_position": {"type": "integer", "description": "1-based position in the hold queue."},
            },
        },
    },
    {
        "name": "list_my_loans",
        "description": f"{_API_PREFIX}List all active loans, holds, and unpaid late fee for the authenticated member.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "loans": {"type": "array", "description": "Active loans for the member."},
                "holds": {"type": "array", "description": "Active holds for the member."},
                "late_fee": {"type": "float", "description": "Remaining unpaid late fee."},
            },
        },
    },
    {
        "name": "pay_late_fee",
        "description": f"{_API_PREFIX}Pay part or all of the authenticated member's outstanding late fee.",
        "parameters": {
            "type": "dict",
            "properties": {
                "amount": {"type": "float", "description": "Payment amount in dollars (must be positive)."},
            },
            "required": ["amount"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "paid": {"type": "float", "description": "Amount applied."},
                "remaining_fee": {"type": "float", "description": "Remaining unpaid late fee."},
            },
        },
    },
]


class LibraryAPI:
    """Stateful library management simulator compatible with BFCL multi-turn evaluation."""

    def __init__(self) -> None:
        self.members: dict[str, dict[str, Any]] = {}
        self.catalog: dict[str, dict[str, Any]] = {}
        self.loans: list[dict[str, Any]] = []
        self.holds: list[dict[str, Any]] = []
        self.current_member: str | None = None
        self._api_description = _API_PREFIX

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load initial scenario state and optionally inject long-context distractor books.

        Args:
            scenario: Initial state override dictionary.
            long_context: Whether to inject additional catalog entries for long-context runs.
        """
        defaults = deepcopy(DEFAULT_STATE)
        self.members = deepcopy(scenario.get("members", defaults["members"]))
        self.catalog = deepcopy(scenario.get("catalog", defaults["catalog"]))
        self.loans = deepcopy(scenario.get("loans", defaults["loans"]))
        self.holds = deepcopy(scenario.get("holds", defaults["holds"]))
        self.current_member = scenario.get("current_member", defaults["current_member"])
        if long_context and (count := scenario.get("rich_context_records", 0)):
            self.catalog.update(library_archive(count))
        elif long_context:
            genres = ("Archive", "Botany", "Cartography", "Folklore", "Geology", "Linguistics")
            for idx in range(1, 49):
                book_id = f"BKLC{idx:03d}"
                if book_id in self.catalog:
                    continue
                self.catalog[book_id] = {
                    "title": f"Archival Monograph Series Vol. {idx}",
                    "author": f"Curator Author {idx}",
                    "genre": genres[idx % len(genres)],
                    "copies_available": 1 if idx % 3 else 0,
                    "total_copies": 2,
                }

    def library_login(self, member_id: str, pin: str) -> dict[str, Any]:
        """Authenticate a library member."""
        member = self.members.get(member_id)
        if member is None or str(member.get("pin")) != str(pin):
            return {"error": "Invalid member ID or PIN."}
        self.current_member = member_id
        return {"logged_in": True, "member_name": member["name"]}

    def library_logout(self) -> dict[str, Any]:
        """Log out the current library member."""
        if self.current_member is None:
            return {"error": "No library member is currently logged in."}
        self.current_member = None
        return {"logged_out": True}

    def library_get_login_status(self) -> dict[str, Any]:
        """Return current authentication state."""
        return {"logged_in": self.current_member is not None, "member_id": self.current_member}

    def search_catalog(self, keyword: str = "", genre: str = "", available_only: bool = False) -> dict[str, Any]:
        """Search books in the catalog."""
        kw = keyword.strip().lower()
        genre_norm = genre.strip().lower()
        matches: list[dict[str, Any]] = []
        for book_id in sorted(self.catalog):
            book = self.catalog[book_id]
            if kw and kw not in book["title"].lower() and kw not in book["author"].lower():
                continue
            if genre_norm and book["genre"].lower() != genre_norm:
                continue
            if available_only and book["copies_available"] <= 0:
                continue
            matches.append({"book_id": book_id, **book})
        return {"books": matches}

    def get_book_details(self, book_id: str) -> dict[str, Any]:
        """Return metadata for a book ID."""
        book = self.catalog.get(book_id)
        if book is None:
            return {"error": f"Book '{book_id}' not found in catalog."}
        return {"book_id": book_id, **book}

    def borrow_book(self, book_id: str) -> dict[str, Any]:
        """Borrow a book for the authenticated member."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        member = self.members[self.current_member]
        if float(member.get("late_fee", 0.0)) > 10.0:
            return {"error": "Borrowing blocked because unpaid late fee exceeds $10.00."}
        book = self.catalog.get(book_id)
        if book is None:
            return {"error": f"Book '{book_id}' not found in catalog."}
        active_member_loans = [loan for loan in self.loans if loan["member_id"] == self.current_member]
        if any(loan["book_id"] == book_id for loan in active_member_loans):
            return {"error": f"Member already has an active loan for '{book_id}'."}
        if len(active_member_loans) >= int(member.get("max_loans", 3)):
            return {"error": "Maximum active loan limit reached."}
        if book["copies_available"] <= 0:
            return {"error": f"No available copies of '{book_id}'. Consider placing a hold."}
        book["copies_available"] -= 1
        self.loans.append({"member_id": self.current_member, "book_id": book_id, "due_days": 14, "renewals": 0})
        return {"status": f"Borrowed '{book['title']}' ({book_id}).", "due_days": 14}

    def return_book(self, book_id: str) -> dict[str, Any]:
        """Return a borrowed book."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        for index, loan in enumerate(self.loans):
            if loan["member_id"] == self.current_member and loan["book_id"] == book_id:
                self.loans.pop(index)
                self.catalog[book_id]["copies_available"] += 1
                return {"status": f"Returned book '{book_id}'."}
        return {"error": f"No active loan found for book '{book_id}' under current member."}

    def renew_loan(self, book_id: str) -> dict[str, Any]:
        """Renew an active loan by 14 days."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        for loan in self.loans:
            if loan["member_id"] == self.current_member and loan["book_id"] == book_id:
                if any(hold["book_id"] == book_id for hold in self.holds):
                    return {"error": f"Book '{book_id}' cannot be renewed because another member placed a hold."}
                if loan["renewals"] >= 2:
                    return {"error": f"Maximum renewal count reached for '{book_id}'."}
                loan["due_days"] += 14
                loan["renewals"] += 1
                return {"book_id": book_id, "due_days": loan["due_days"]}
        return {"error": f"No active loan found for book '{book_id}' under current member."}

    def place_hold(self, book_id: str) -> dict[str, Any]:
        """Place a hold on an unavailable book."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        book = self.catalog.get(book_id)
        if book is None:
            return {"error": f"Book '{book_id}' not found in catalog."}
        if book["copies_available"] > 0:
            return {"error": f"Book '{book_id}' is currently available; borrow it directly instead."}
        if any(hold["member_id"] == self.current_member and hold["book_id"] == book_id for hold in self.holds):
            return {"error": f"Member already holds a reservation for '{book_id}'."}
        self.holds.append({"member_id": self.current_member, "book_id": book_id})
        position = sum(1 for hold in self.holds if hold["book_id"] == book_id)
        return {"book_id": book_id, "queue_position": position}

    def list_my_loans(self) -> dict[str, Any]:
        """Return loans, holds, and late fee for the authenticated member."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        member = self.members[self.current_member]
        return {
            "loans": [loan for loan in self.loans if loan["member_id"] == self.current_member],
            "holds": [hold for hold in self.holds if hold["member_id"] == self.current_member],
            "late_fee": round(float(member.get("late_fee", 0.0)), 2),
        }

    def pay_late_fee(self, amount: float) -> dict[str, Any]:
        """Apply a payment toward the authenticated member's late fee."""
        if self.current_member is None:
            return {"error": "Authentication required. Please log in first."}
        if amount <= 0:
            return {"error": "Payment amount must be positive."}
        member = self.members[self.current_member]
        current_fee = round(float(member.get("late_fee", 0.0)), 2)
        if current_fee <= 0:
            return {"error": "Member has no unpaid late fee."}
        applied = round(min(float(amount), current_fee), 2)
        remaining = round(current_fee - applied, 2)
        member["late_fee"] = remaining
        return {"paid": applied, "remaining_fee": remaining}
