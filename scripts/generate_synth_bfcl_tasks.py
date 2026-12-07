"""Generate the local held-out BFCL v4 multi-turn train and dev datasets."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.registry import DEV_ENV_NAMES, TRAIN_ENV_NAMES, V1_ENV_NAMES

_LOGGER = logging.getLogger(__name__)
_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "synth_bfcl"
_LIBRARY = "LibraryAPI"
_VAULT = "NoteVaultAPI"
_CALENDAR = "CalendarAPI"
_SHOP = "OrderHubAPI"
_HOME = "SmartHomeAPI"
_CLINIC = "ClinicAPI"

_BASE = "multi_turn_base"
_MISS_FUNC = "multi_turn_miss_func"
_MISS_PARAM = "multi_turn_miss_param"
_LONG = "multi_turn_long_context"
_COUNTS = {
    "train": {_BASE: 50, _MISS_FUNC: 40, _MISS_PARAM: 40, _LONG: 30},
    "dev": {_BASE: 16, _MISS_FUNC: 12, _MISS_PARAM: 12, _LONG: 8},
}


@dataclass(frozen=True)
class _Turn:
    prompt: str | None
    calls: tuple[str, ...]


@dataclass(frozen=True)
class _Case:
    environments: tuple[str, ...]
    turns: tuple[_Turn, ...]


_Suite = dict[str, list[_Case]]


def _turn(prompt: str, *calls: str) -> _Turn:
    return _Turn(prompt, calls)


def _withhold(prompt: str, call: str) -> tuple[_Turn, _Turn]:
    # BFCL supplies the user message when it reveals the withheld tool.
    return _turn(prompt), _Turn(None, (call,))


def _case(environments: str | tuple[str, ...], *turns: _Turn) -> _Case:
    return _Case((environments,) if isinstance(environments, str) else environments, turns)


def _book(title: str, author: str, genre: str, available: int, total: int) -> dict[str, Any]:
    return {
        "title": title,
        "author": author,
        "genre": genre,
        "copies_available": available,
        "total_copies": total,
    }


def _loan(member: str, book: str, days: int) -> dict[str, Any]:
    return {"member_id": member, "book_id": book, "due_days": days, "renewals": 0}


def _note(content: str, *tags: str, archived: bool = False) -> dict[str, Any]:
    return {"content": content, "tags": list(tags), "archived": archived}


def _folder(
    notes: dict[str, Any] | None = None,
    folders: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {"notes": notes or {}, "folders": folders or {}}


def _event(
    title: str,
    date: str,
    start: int,
    end: int,
    room: str,
    *attendees: str,
) -> dict[str, Any]:
    return {
        "title": title,
        "date": date,
        "start_hour": start,
        "end_hour": end,
        "room_name": room,
        "attendees": sorted(attendees),
        "reminder_minutes": 15,
        "status": "scheduled",
    }


def _product(name: str, category: str, price: float, stock: int) -> dict[str, Any]:
    return {"name": name, "category": category, "price": price, "stock": stock}


def _processing_order(sku: str, price: float, address: str) -> dict[str, Any]:
    return {
        "account_id": "BUY42",
        "items": {sku: 1},
        "promo_code": None,
        "subtotal": price,
        "discount": 0.0,
        "total": price,
        "shipping_address": address,
        "status": "processing",
    }


def _initial_config() -> dict[str, dict[str, Any]]:
    # Each case starts independently from this state, including the same next-ID counters.
    return {
        _LIBRARY: {
            "members": {
                "CARD44": {"name": "Nadia Vale", "pin": "0572", "max_loans": 5, "late_fee": 0.0},
                "CARD63": {"name": "Ellis Moon", "pin": "6864", "max_loans": 4, "late_fee": 18.5},
                "CARD82": {"name": "Inez Shaw", "pin": "3916", "max_loans": 4, "late_fee": 2.75},
            },
            "catalog": {
                "BK241": _book("Listening to Estuaries", "Caro Vale", "Ecology", 2, 3),
                "BK242": _book("Winter Estuary Field Notes", "Caro Vale", "Ecology", 0, 1),
                "BK243": _book("Bind a Field Journal", "Nico Sato", "Book Arts", 1, 2),
                "BK244": _book("Pocket Estuary Atlas", "Jo Kin", "Cartography", 1, 1),
                "BK245": _book("Margins and Thread", "Nico Sato", "Book Arts", 0, 1),
                "BK246": _book("Tide Routes of Bell Inlet", "Ula Bell", "Cartography", 2, 3),
                "BK247": _book("The Lantern Index", "Maia Wren", "Folklore", 1, 1),
            },
            "loans": [
                _loan("CARD44", "BK241", 6),
                _loan("CARD44", "BK243", 9),
                _loan("CARD63", "BK242", 11),
                _loan("CARD63", "BK246", 4),
                _loan("CARD82", "BK245", 8),
            ],
        },
        _VAULT: {
            "root_name": "field-vault",
            "notes": {
                "intake.md": _note("Box 4 is waiting for a label.", "incoming"),
                "dispatch.md": _note("Collect the blue tote from the pier.", "outgoing"),
            },
            "folders": {
                "fieldwork": _folder(
                    {"jetty.md": _note("Gate opens at dawn.\nTide gauge is on the north post.", "site")},
                    {
                        "tidelines": _folder(
                            {
                                "tide-east.md": _note("Marker A: 1.2 m\nFlag: orange", "reading"),
                                "tide-west.md": _note("Marker A: 1.6 m\nFlag: orange", "reading"),
                                "tide-old.md": _note("Marker A: 1.1 m", "reading", archived=True),
                            }
                        )
                    },
                ),
                "studio": _folder(
                    {
                        "proof.md": _note("Spine: linen\nCover: ochre", "draft"),
                        "proof-final.md": _note("Spine: linen\nCover: rust", "review"),
                    },
                    {"plates": _folder()},
                ),
                "handoff": _folder({"routes.md": _note("East van: pier\nWest van: annex", "driver")}),
            },
        },
        _CALENDAR: {
            "accounts": {"remy@wharf.example": "reed-82", "sol@wharf.example": "flint-74"},
            "rooms": ["Loft", "Kiln", "Lookout"],
            "events": {
                "EVT470": _event("Crate Inspection", "2027-01-19", 9, 10, "Loft", "remy@wharf.example"),
                "EVT471": _event("Print Proof", "2027-01-19", 13, 14, "Loft", "sol@wharf.example"),
                "EVT472": _event("Map Review", "2027-01-20", 11, 12, "Lookout", "remy@wharf.example"),
                "EVT473": _event("Clay Pickup", "2027-01-20", 15, 16, "Kiln", "sol@wharf.example"),
            },
            "next_event_num": 480,
        },
        _SHOP: {
            "accounts": {
                "BUY42": {"password": "twill-39", "balance": 320.0},
                "BUY73": {"password": "flax-51", "balance": 180.0},
            },
            "products": {
                "SKU210": _product("Slipcase Cutting Mat", "Bookbinding", 32.0, 8),
                "SKU211": _product("Waxed Linen Thread", "Bookbinding", 9.0, 15),
                "SKU212": _product("Brass Map Clips", "Fieldwork", 12.5, 10),
                "SKU213": _product("Waterproof Map Sleeve", "Fieldwork", 24.0, 6),
                "SKU214": _product("Linen Sample Cards", "Stationery", 14.0, 9),
                "SKU215": _product("Pocket Tide Compass", "Fieldwork", 68.0, 3),
                "SKU216": _product("Wide Linen Tape", "Bookbinding", 16.0, 7),
            },
            "promo_codes": {
                "BIND15": {"discount_rate": 0.15, "min_subtotal": 30.0},
                "FIELD8": {"discount_rate": 0.08, "min_subtotal": 20.0},
            },
            "orders": {
                "ORD740": _processing_order("SKU210", 32.0, "17 Sedge Walk, Bell Inlet"),
                "ORD741": _processing_order("SKU213", 24.0, "8 Pilot Row, Bell Inlet"),
            },
            "next_order_num": 750,
        },
        _HOME: {
            "homes": {"HUB27": "5186"},
            "rooms": ["Sunroom", "Landing", "GuestRoom", "UtilityWing"],
            "devices": {
                "LGT27": {"room": "Sunroom", "kind": "light", "power": False, "brightness": 40},
                "LGT28": {"room": "Sunroom", "kind": "light", "power": False, "brightness": 30},
                "LGT29": {"room": "GuestRoom", "kind": "light", "power": True, "brightness": 50},
                "THM27": {
                    "room": "GuestRoom",
                    "kind": "thermostat",
                    "power": True,
                    "target_celsius": 22,
                    "mode": "auto",
                },
                "PLG27": {"room": "UtilityWing", "kind": "plug", "power": True},
                "LCK27": {"room": "Landing", "kind": "lock", "locked": False},
            },
            "scenes": {
                "porch_evening": [
                    {"device_id": "LCK27", "action": "lock", "value": True},
                    {"device_id": "LGT27", "action": "brightness", "value": 25},
                ],
                "guest_arrival": [
                    {"device_id": "LGT29", "action": "brightness", "value": 65},
                    {"device_id": "THM27", "action": "target_celsius", "value": 21},
                ],
            },
        },
        _CLINIC: {
            "patients": {
                "PT47": {"name": "Rowan Hill", "birth_year": 1988},
                "PT52": {"name": "Imani Lake", "birth_year": 1979},
            },
            "doctors": {
                "DR71": {
                    "name": "Dr. Amara Dune",
                    "specialty": "Dermatology",
                    "schedule": {"2027-02-08": ["09:00", "14:30"], "2027-02-11": ["10:30", "13:00"]},
                },
                "DR72": {
                    "name": "Dr. Kai Moss",
                    "specialty": "Audiology",
                    "schedule": {"2026-11-13": ["08:30", "16:00"], "2027-02-10": ["11:00", "13:30"]},
                },
                "DR73": {
                    "name": "Dr. Tessa Holt",
                    "specialty": "Dermatology",
                    "schedule": {"2027-02-08": ["10:00", "15:00"]},
                },
            },
            "appointments": {
                "APT610": {
                    "patient_id": "PT47",
                    "doctor_id": "DR71",
                    "date": "2027-02-08",
                    "slot": "11:30",
                    "reason": "Skin follow-up",
                    "status": "booked",
                },
                "APT611": {
                    "patient_id": "PT47",
                    "doctor_id": "DR72",
                    "date": "2027-02-10",
                    "slot": "09:00",
                    "reason": "Hearing review",
                    "status": "booked",
                },
            },
            "lab_results": [
                {"patient_id": "PT47", "test_type": "Ferritin", "date": "2026-10-12", "summary": "Final report"},
                {"patient_id": "PT47", "test_type": "CBC", "date": "2026-10-13", "summary": "Final report"},
                {"patient_id": "PT52", "test_type": "CBC", "date": "2026-10-15", "summary": "Final report"},
            ],
            "prescriptions": {
                "RX620": {
                    "patient_id": "PT47",
                    "medication": "Saline nasal spray",
                    "refills_remaining": 2,
                    "refill_requests": [],
                },
                "RX621": {
                    "patient_id": "PT47",
                    "medication": "Lubricating eye drops",
                    "refills_remaining": 2,
                    "refill_requests": [],
                },
            },
            "next_appointment_num": 630,
        },
    }


def _library_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _LIBRARY,
                _turn(
                    "I'm on Nadia's card, CARD44. Please sign in with PIN 0572.",
                    "library_login(member_id='CARD44', pin='0572')",
                ),
                _turn(
                    "Pull up everything I have checked out or on hold, including the fee balance.", "list_my_loans()"
                ),
                _turn("I still need Bind a Field Journal. Extend loan BK243 once.", "renew_loan(book_id='BK243')"),
                _turn("I'm finished at the kiosk. Sign me out.", "library_logout()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Open the library session for Ellis, card CARD63 and PIN 6864.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn("Put exactly $9 toward my overdue fees.", "pay_late_fee(amount=9.0)"),
                _turn("Now check out BK244, Pocket Estuary Atlas, on that card.", "borrow_book(book_id='BK244')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Search titles and author names for 'Sato' in Book Arts, including titles that are checked out.",
                    "search_catalog(keyword='Sato', genre='Book Arts', available_only=False)",
                ),
                _turn(
                    "I'm using my own library account today. Log in as CARD44 with PIN 0572.",
                    "library_login(member_id='CARD44', pin='0572')",
                ),
                _turn("Go ahead with the hold on BK245.", "place_hold(book_id='BK245')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Start a library session with CARD82 and PIN 3916.", "library_login(member_id='CARD82', pin='3916')"
                ),
                _turn(
                    "Take BK245 off my loans by returning it. The workshop's finished with that copy.",
                    "return_book(book_id='BK245')",
                ),
                _turn(
                    "Show me the full catalog record for BK245 now, including its available copies.",
                    "get_book_details(book_id='BK245')",
                ),
                _turn("Pay the $2.75 fee on my card before I leave.", "pay_late_fee(amount=2.75)"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "At this desk, first tell me whether a library card session is already open.",
                    "library_get_login_status()",
                ),
                _turn("Sign into my card CARD44 with 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn(
                    "Return my copy of BK241 and then search the Ecology catalog for available books matching 'estuar' in the title or author.",
                    "return_book(book_id='BK241')",
                    "search_catalog(keyword='estuar', genre='Ecology', available_only=True)",
                ),
                _turn(
                    "I need a map rather than an ecology text. Check out BK246 instead.", "borrow_book(book_id='BK246')"
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Use library number CARD63 and PIN 6864 to sign in for the equipment table.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn(
                    "Please return Winter Estuary Field Notes, BK242, on that account.", "return_book(book_id='BK242')"
                ),
                _turn(
                    "Sign out, then sign in for CARD82 using PIN 3916. The next reader is at the desk now.",
                    "library_logout()",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Lend the copy of BK242 we just returned to the current reader.", "borrow_book(book_id='BK242')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "I need the Folklore shelf. Search it without a keyword and show titles with a copy available.",
                    "search_catalog(genre='Folklore', available_only=True)",
                ),
                _turn(
                    "Use CARD82 with PIN 3916 to open my account for a checkout.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Borrow the available Folklore title you found.", "borrow_book(book_id='BK247')"),
                _turn(
                    "I'll need it for the next session too. Renew that new loan once.", "renew_loan(book_id='BK247')"
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "My library credentials are CARD82 and 3916. Open my account.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Reserve BK242 for me while it's out, please.", "place_hold(book_id='BK242')"),
                _turn("Can I see my current loans, hold queue entries and fee balance together?", "list_my_loans()"),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _LIBRARY,
                _turn(
                    "Library card CARD44, PIN 0572. Start my session.", "library_login(member_id='CARD44', pin='0572')"
                ),
                *_withhold(
                    "Keep BK243 with me for one more loan period. Please renew that loan once.",
                    "renew_loan(book_id='BK243')",
                ),
                _turn("Show my active loans, holds and fees so I can check the due days.", "list_my_loans()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign in with CARD82 and PIN 3916. I'm at the return desk.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                *_withhold(
                    "I've handed over Margins and Thread, BK245. Record its return on my card.",
                    "return_book(book_id='BK245')",
                ),
                _turn(
                    "Now show the full record for BK245, including whether the returned copy is available.",
                    "get_book_details(book_id='BK245')",
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Look up the full record for the atlas BK244 while I'm getting my card out.",
                    "get_book_details(book_id='BK244')",
                ),
                _turn("Sign me into CARD44, PIN 0572.", "library_login(member_id='CARD44', pin='0572')"),
                *_withhold("I'll take the atlas home. Check out BK244 on this card.", "borrow_book(book_id='BK244')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Member number CARD63 and PIN 6864 for the library kiosk, please.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                *_withhold(
                    "Use exactly $12.50 for a payment against my overdue library balance.", "pay_late_fee(amount=12.5)"
                ),
                _turn(
                    "That should free up the card for another loan. Check out BK247.", "borrow_book(book_id='BK247')"
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Please sign into the library as CARD44 using 0572.",
                    "library_login(member_id='CARD44', pin='0572')",
                ),
                *_withhold("Put me on the hold list for the unavailable BK242.", "place_hold(book_id='BK242')"),
                _turn("Show my loans, holds and fees before I copy down the queue information.", "list_my_loans()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Open my card CARD63 with PIN 6864. I'm sorting through yesterday's returns.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn("Return BK246. I dropped it in the box before coming in.", "return_book(book_id='BK246')"),
                *_withhold(
                    "Pull up my remaining loans, holds, and fee balance as an account summary.", "list_my_loans()"
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign the reading-room member in with number CARD82 and code 3916.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Take $1.25 off the late fee by making a payment for that amount.", "pay_late_fee(amount=1.25)"),
                *_withhold("End the library session completely. The counter is closing.", "library_logout()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign in for the cartography table with card CARD44 and PIN 0572.",
                    "library_login(member_id='CARD44', pin='0572')",
                ),
                *_withhold(
                    "In Cartography, search for 'Tide Routes' in titles or authors. Only show books with a copy available.",
                    "search_catalog(keyword='Tide Routes', genre='Cartography', available_only=True)",
                ),
                _turn("Please borrow the title that matched.", "borrow_book(book_id='BK246')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Bring up the catalog entry for BK241 with all its details.", "get_book_details(book_id='BK241')"
                ),
                *_withhold(
                    "Open Inez's library account. The card is CARD82 and the PIN is 3916.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Check out that copy of BK241 for Inez.", "borrow_book(book_id='BK241')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Use CARD63 and 6864 to log in to my library account.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn(
                    "Pay $10 toward the overdue fees and renew BK242 once, in that order.",
                    "pay_late_fee(amount=10.0)",
                    "renew_loan(book_id='BK242')",
                ),
                *_withhold(
                    "Could you pull the complete catalog entry for BK242? I'm writing down the exact title and author.",
                    "get_book_details(book_id='BK242')",
                ),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _LIBRARY,
                _turn(
                    "Before I sign in, is the library kiosk still logged into an account?", "library_get_login_status()"
                ),
                _turn("Please log in with card CARD44."),
                _turn("The PIN for it is 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn("Put BK242 on hold for that account.", "place_hold(book_id='BK242')"),
            ),
            _case(
                _LIBRARY,
                _turn("Use my library card CARD44 with PIN 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn("Show my active library loans, holds and fines.", "list_my_loans()"),
                _turn("Return one of the two active loans for me."),
                _turn("The return is BK241, Listening to Estuaries.", "return_book(book_id='BK241')"),
            ),
            _case(
                _LIBRARY,
                _turn("Library login for CARD44, PIN 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn("Renew one of my existing checkouts once. It's for the reading group."),
                _turn("The one they need is BK243.", "renew_loan(book_id='BK243')"),
            ),
            _case(
                _LIBRARY,
                _turn("Open my library account CARD63 with PIN 6864.", "library_login(member_id='CARD63', pin='6864')"),
                _turn("I'd like to make a partial payment on the fine."),
                _turn("I can put $8.75 toward it today.", "pay_late_fee(amount=8.75)"),
                _turn("Now check out the atlas BK244.", "borrow_book(book_id='BK244')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Search for 'Sato' in title or author among Book Arts titles, regardless of availability.",
                    "search_catalog(keyword='Sato', genre='Book Arts')",
                ),
                _turn("I'm borrowing on library card CARD82. Could you log in?"),
                _turn("Use 3916 for the PIN.", "library_login(member_id='CARD82', pin='3916')"),
                _turn("Renew my current loan of BK245.", "renew_loan(book_id='BK245')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign into the library for the map table using CARD82, PIN 3916.",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn(
                    "List every Cartography title with an available copy.",
                    "search_catalog(genre='Cartography', available_only=True)",
                ),
                _turn("Check out one of those maps for me."),
                _turn("Let's go with Tide Routes of Bell Inlet, BK246.", "borrow_book(book_id='BK246')"),
            ),
            _case(
                _LIBRARY,
                _turn("Log into CARD44 at the library with PIN 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn("I'd like a hold on one of the books that are completely checked out."),
                _turn("The hold is for Margins and Thread, BK245.", "place_hold(book_id='BK245')"),
                _turn("Close my session at the library kiosk.", "library_logout()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign in with CARD82, code 3916, at the library.", "library_login(member_id='CARD82', pin='3916')"
                ),
                _turn("Show the loans, holds and late fee on the card before I pay anything.", "list_my_loans()"),
                _turn("Pay part of that fee with my change."),
                _turn("Use $1.60 for the payment.", "pay_late_fee(amount=1.6)"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Use library card CARD63 and PIN 6864 for the return desk.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn("It's one of my two loans I'm dropping off today. Mark that one returned."),
                _turn("The book I returned is Winter Estuary Field Notes, BK242.", "return_book(book_id='BK242')"),
                _turn(
                    "Read me its updated catalog record, including the copy count.", "get_book_details(book_id='BK242')"
                ),
            ),
            _case(
                _LIBRARY,
                _turn("Sign in as CARD44 using the PIN 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn("Put a hold on an unavailable title for our book-club swap."),
                _turn(
                    "The club picked Winter Estuary Field Notes, BK242. Reserve that one.",
                    "place_hold(book_id='BK242')",
                ),
                _turn("Show the loans, reservations and unpaid fees on my card now.", "list_my_loans()"),
            ),
        ],
        _LONG: [
            _case(
                _LIBRARY,
                _turn(
                    "Find available Ecology books whose title or author contains 'Estuar'.",
                    "search_catalog(keyword='Estuar', genre='Ecology', available_only=True)",
                ),
                _turn(
                    "Please sign in as CARD82 using 3916, then borrow the one available Ecology book from those results.",
                    "library_login(member_id='CARD82', pin='3916')",
                    "borrow_book(book_id='BK241')",
                ),
                _turn("Extend that new checkout for a second loan period.", "renew_loan(book_id='BK241')"),
            ),
            _case(
                _LIBRARY,
                _turn("Open library card CARD44 with code 0572.", "library_login(member_id='CARD44', pin='0572')"),
                _turn(
                    "Search Cartography for 'Bell Inlet' in the title or author, even if no copies are free.",
                    "search_catalog(keyword='Bell Inlet', genre='Cartography')",
                ),
                _turn("Check out the matching Bell Inlet title, please.", "borrow_book(book_id='BK246')"),
                _turn("List my loans, holds and fees for the trip paperwork.", "list_my_loans()"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Find Book Arts books by searching for 'Nico Sato' in the title or author. Show unavailable titles too.",
                    "search_catalog(keyword='Nico Sato', genre='Book Arts', available_only=False)",
                ),
                _turn(
                    "The one with no copies is the binding I'm after. Log in with CARD63 and 6864.",
                    "library_login(member_id='CARD63', pin='6864')",
                ),
                _turn("Queue a hold for the unavailable Sato title from that search.", "place_hold(book_id='BK245')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Search within Cartography titles and authors for 'Estuary', limited to books in stock.",
                    "search_catalog(keyword='Estuary', genre='Cartography', available_only=True)",
                ),
                _turn(
                    "Use card CARD44, PIN 0572. Borrow the available atlas from that search after signing in.",
                    "library_login(member_id='CARD44', pin='0572')",
                    "borrow_book(book_id='BK244')",
                ),
                _turn(
                    "Please get the full catalog details for the atlas now, including remaining stock.",
                    "get_book_details(book_id='BK244')",
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Open the library account for CARD63 with PIN 6864, then return BK242.",
                    "library_login(member_id='CARD63', pin='6864')",
                    "return_book(book_id='BK242')",
                ),
                _turn(
                    "Search Ecology titles and authors for 'Winter Estuary', showing only available books.",
                    "search_catalog(keyword='Winter Estuary', genre='Ecology', available_only=True)",
                ),
                _turn(
                    "Switch the library session to CARD82. Sign out of the old card first, then use PIN 3916 for the new one.",
                    "library_logout()",
                    "library_login(member_id='CARD82', pin='3916')",
                ),
                _turn("Borrow the book from the availability search for this member.", "borrow_book(book_id='BK242')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Only show Book Arts results containing 'Journal' in title or author, and only books that can be borrowed.",
                    "search_catalog(keyword='Journal', genre='Book Arts', available_only=True)",
                ),
                _turn(
                    "I'd like that match. Log in with my library card CARD82 and PIN 3916, then borrow it.",
                    "library_login(member_id='CARD82', pin='3916')",
                    "borrow_book(book_id='BK243')",
                ),
                _turn(
                    "I picked up the wrong edition. Return the book I just checked out.", "return_book(book_id='BK243')"
                ),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "For the folklore exhibit, search available titles or authors for 'Lantern', within Folklore only.",
                    "search_catalog(keyword='Lantern', genre='Folklore', available_only=True)",
                ),
                _turn(
                    "Open CARD63 with PIN 6864 and pay $11 toward the overdue balance.",
                    "library_login(member_id='CARD63', pin='6864')",
                    "pay_late_fee(amount=11.0)",
                ),
                _turn("Use that card to borrow the title we found for the exhibit.", "borrow_book(book_id='BK247')"),
            ),
            _case(
                _LIBRARY,
                _turn(
                    "Sign in on card CARD44 with PIN 0572 and return Listening to Estuaries, BK241.",
                    "library_login(member_id='CARD44', pin='0572')",
                    "return_book(book_id='BK241')",
                ),
                _turn(
                    "Search just the Ecology genre for 'Caro Vale' by title or author. Include checked-out titles.",
                    "search_catalog(keyword='Caro Vale', genre='Ecology', available_only=False)",
                ),
                _turn(
                    "Put the matching Caro Vale title with zero available copies on hold.",
                    "place_hold(book_id='BK242')",
                ),
            ),
        ],
    }


def _vault_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _VAULT,
                _turn(
                    "Start in the vault's fieldwork folder. Open its tidelines subfolder next.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                ),
                _turn(
                    "Show a line-by-line diff from tide-east.md to tide-west.md.",
                    "vault_compare_notes(note_a='tide-east.md', note_b='tide-west.md')",
                ),
                _turn(
                    "Add the tag 'paired' to tide-west.md. Leave me in tidelines.",
                    "vault_tag_note(note_name='tide-west.md', tag='paired')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "I need a fresh top-level folder called 'transcripts'. Create it without leaving the vault root.",
                    "vault_create_folder(folder_name='transcripts')",
                ),
                _turn(
                    "Move intake.md from the root into transcripts.",
                    "vault_move_note(note_name='intake.md', target_folder='transcripts')",
                ),
                _turn(
                    "Go into transcripts and add this exact line to intake.md: 'Label printed on tan stock.'",
                    "vault_enter_folder(folder_name='transcripts')",
                    "vault_append_note(note_name='intake.md', text='Label printed on tan stock.')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Go into studio from the root, please. I have a second colorway to record.",
                    "vault_enter_folder(folder_name='studio')",
                ),
                _turn(
                    "Create swatch.md with the text 'Edge: plum' and no tags.",
                    "vault_create_note(note_name='swatch.md', content='Edge: plum')",
                ),
                _turn(
                    "Put swatch.md in the existing plates subfolder. Stay in studio after moving it.",
                    "vault_move_note(note_name='swatch.md', target_folder='plates')",
                ),
                _turn(
                    "Enter plates and list its immediate contents, leaving archived notes out.",
                    "vault_enter_folder(folder_name='plates')",
                    "vault_list_items(include_archived=False)",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Enter handoff in the vault, then read routes.md to me with its tags.",
                    "vault_enter_folder(folder_name='handoff')",
                    "vault_read_note(note_name='routes.md')",
                ),
                _turn(
                    "After those routes, add one line to routes.md: 'South van: courtyard'.",
                    "vault_append_note(note_name='routes.md', text='South van: courtyard')",
                ),
                _turn(
                    "Move routes.md up to the vault root and go up to the root yourself.",
                    "vault_move_note(note_name='routes.md', target_folder='..')",
                    "vault_enter_folder(folder_name='..')",
                ),
            ),
            _case(
                _VAULT,
                _turn("Move from the vault root into fieldwork.", "vault_enter_folder(folder_name='fieldwork')"),
                _turn(
                    "In jetty.md, find all the lines containing 'gauge'.",
                    "vault_search_note(note_name='jetty.md', keyword='gauge')",
                ),
                _turn(
                    "Tag jetty.md 'inspection' and append the exact line 'Spare gauge stored at the annex.'",
                    "vault_tag_note(note_name='jetty.md', tag='inspection')",
                    "vault_append_note(note_name='jetty.md', text='Spare gauge stored at the annex.')",
                ),
                _turn("Go up one level to the root when you're done.", "vault_enter_folder(folder_name='..')"),
            ),
            _case(
                _VAULT,
                _turn(
                    "Create a root-level note called rack.md. Its first line is 'Bay 7 cleared.' and its only tag is 'fixtures'.",
                    "vault_create_note(note_name='rack.md', content='Bay 7 cleared.', tags=['fixtures'])",
                ),
                _turn(
                    "On second thought, file rack.md under studio.",
                    "vault_move_note(note_name='rack.md', target_folder='studio')",
                ),
                _turn(
                    "Enter studio and add the tag 'ready' to rack.md while you're there.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_tag_note(note_name='rack.md', tag='ready')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Open fieldwork and then tidelines in the vault.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                ),
                _turn(
                    "List the immediate contents here, including archived notes.",
                    "vault_list_items(include_archived=True)",
                ),
                _turn(
                    "Bring tide-old.md up one level to fieldwork, then go up to fieldwork.",
                    "vault_move_note(note_name='tide-old.md', target_folder='..')",
                    "vault_enter_folder(folder_name='..')",
                ),
                _turn(
                    "Read tide-old.md with its tags now that it's in this folder.",
                    "vault_read_note(note_name='tide-old.md')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Find note and folder names containing 'proof', recursively below the vault root.",
                    "vault_find_items(keyword='proof')",
                ),
                _turn(
                    "Enter studio and put the tag 'press-ready' on proof-final.md.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_tag_note(note_name='proof-final.md', tag='press-ready')",
                ),
                _turn(
                    "Now move proof-final.md down into plates, then go into plates for me.",
                    "vault_move_note(note_name='proof-final.md', target_folder='plates')",
                    "vault_enter_folder(folder_name='plates')",
                ),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _VAULT,
                _turn("Open the studio folder inside the vault.", "vault_enter_folder(folder_name='studio')"),
                *_withhold(
                    "File proof-final.md in the plates subfolder without changing my current folder.",
                    "vault_move_note(note_name='proof-final.md', target_folder='plates')",
                ),
                _turn(
                    "Enter plates now and read proof-final.md with its tags.",
                    "vault_enter_folder(folder_name='plates')",
                    "vault_read_note(note_name='proof-final.md')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Read intake.md at the vault root and include its tags.", "vault_read_note(note_name='intake.md')"
                ),
                *_withhold(
                    "Append a line to intake.md exactly as follows: 'Inventory sticker is on the short side.'",
                    "vault_append_note(note_name='intake.md', text='Inventory sticker is on the short side.')",
                ),
                _turn("Add the tag 'boxed' to that note.", "vault_tag_note(note_name='intake.md', tag='boxed')"),
            ),
            _case(
                _VAULT,
                _turn("Take me into fieldwork in the vault.", "vault_enter_folder(folder_name='fieldwork')"),
                *_withhold(
                    "Create a direct subfolder here called 'retired'.", "vault_create_folder(folder_name='retired')"
                ),
                _turn(
                    "Please move jetty.md into that new subfolder and keep my current position in fieldwork.",
                    "vault_move_note(note_name='jetty.md', target_folder='retired')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Search recursively for names containing 'routes' from the vault root.",
                    "vault_find_items(keyword='routes')",
                ),
                *_withhold("Open the handoff folder from here.", "vault_enter_folder(folder_name='handoff')"),
                _turn("Put the tag 'van-crew' on routes.md.", "vault_tag_note(note_name='routes.md', tag='van-crew')"),
            ),
            _case(
                _VAULT,
                _turn(
                    "Open studio so I can lay out the linocut checklist.", "vault_enter_folder(folder_name='studio')"
                ),
                *_withhold(
                    "Make a note here called linocut.md. The exact text is 'Roller cleaned.' and the only tag is 'print'.",
                    "vault_create_note(note_name='linocut.md', content='Roller cleaned.', tags=['print'])",
                ),
                _turn(
                    "Add a second line to linocut.md: 'Ink tray drying.'",
                    "vault_append_note(note_name='linocut.md', text='Ink tray drying.')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Go into fieldwork and then into tidelines.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                ),
                *_withhold(
                    "Show me a line-by-line diff from tide-west.md to tide-east.md, in that order.",
                    "vault_compare_notes(note_a='tide-west.md', note_b='tide-east.md')",
                ),
                _turn(
                    "Add the tag 'checked' to tide-east.md after that comparison.",
                    "vault_tag_note(note_name='tide-east.md', tag='checked')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Open handoff and add 'North van: ferry' as a new line in routes.md.",
                    "vault_enter_folder(folder_name='handoff')",
                    "vault_append_note(note_name='routes.md', text='North van: ferry')",
                ),
                *_withhold(
                    "Find the lines containing 'van' in routes.md.",
                    "vault_search_note(note_name='routes.md', keyword='van')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Move into fieldwork and from there into tidelines.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                ),
                *_withhold(
                    "Put the tag 'baseline' on tide-old.md.", "vault_tag_note(note_name='tide-old.md', tag='baseline')"
                ),
                _turn("Read the contents and tags of tide-old.md now.", "vault_read_note(note_name='tide-old.md')"),
            ),
            _case(
                _VAULT,
                _turn(
                    "Create a root note named sail.md with exactly 'Mend corner.' and tag it 'repair' when you create it.",
                    "vault_create_note(note_name='sail.md', content='Mend corner.', tags=['repair'])",
                ),
                _turn(
                    "Move sail.md into handoff. Keep me at the root.",
                    "vault_move_note(note_name='sail.md', target_folder='handoff')",
                ),
                *_withhold(
                    "Search recursively below here for note and folder names containing 'sail'.",
                    "vault_find_items(keyword='sail')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Enter studio, then create a subfolder called 'inks' under it.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_create_folder(folder_name='inks')",
                ),
                *_withhold(
                    "List this folder's immediate contents, including archived notes if there are any.",
                    "vault_list_items(include_archived=True)",
                ),
                _turn(
                    "Open inks and create an untagged note called mixing.md that says exactly 'Indigo batch pending.'",
                    "vault_enter_folder(folder_name='inks')",
                    "vault_create_note(note_name='mixing.md', content='Indigo batch pending.')",
                ),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _VAULT,
                _turn(
                    "At the vault root, list the immediate notes and subfolders. Leave out archived notes.",
                    "vault_list_items()",
                ),
                _turn("File intake.md in one of those subfolders."),
                _turn(
                    "Use the handoff folder, and stay here at the root after the move.",
                    "vault_move_note(note_name='intake.md', target_folder='handoff')",
                ),
                _turn(
                    "Go into handoff now to read intake.md with its tags.",
                    "vault_enter_folder(folder_name='handoff')",
                    "vault_read_note(note_name='intake.md')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Take me to studio and show the notes and folders immediately inside it, excluding archives.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_list_items()",
                ),
                _turn("Add a 'needs-color' tag to one of those proofs."),
                _turn(
                    "The draft proof.md is the one for that tag.",
                    "vault_tag_note(note_name='proof.md', tag='needs-color')",
                ),
            ),
            _case(
                _VAULT,
                _turn("Open the handoff folder.", "vault_enter_folder(folder_name='handoff')"),
                _turn("Append my dispatch correction to routes.md."),
                _turn(
                    "The line to append is exactly 'East van now leaves from the slipway.'",
                    "vault_append_note(note_name='routes.md', text='East van now leaves from the slipway.')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Enter fieldwork and then open tidelines.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                ),
                _turn("Move one of the tide notes up to fieldwork and stay in tidelines."),
                _turn("Move tide-east.md up.", "vault_move_note(note_name='tide-east.md', target_folder='..')"),
                _turn(
                    "Go up to fieldwork and read tide-east.md including tags.",
                    "vault_enter_folder(folder_name='..')",
                    "vault_read_note(note_name='tide-east.md')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Go to studio, then create a blank, untagged note named pigment.md.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_create_note(note_name='pigment.md')",
                ),
                _turn("Add the status tag I want for the pigment note."),
                _turn(
                    "Use 'waiting-sample' on pigment.md.",
                    "vault_tag_note(note_name='pigment.md', tag='waiting-sample')",
                ),
            ),
            _case(
                _VAULT,
                _turn("Show the current folder path before we start filing.", "vault_current_path()"),
                _turn("Create a direct subfolder for the incoming crates."),
                _turn("Call it 'crate-register'.", "vault_create_folder(folder_name='crate-register')"),
                _turn(
                    "Move dispatch.md into crate-register but leave the vault at the root.",
                    "vault_move_note(note_name='dispatch.md', target_folder='crate-register')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Open handoff and append 'East van now loaded.' to routes.md.",
                    "vault_enter_folder(folder_name='handoff')",
                    "vault_append_note(note_name='routes.md', text='East van now loaded.')",
                ),
                _turn("Go up to the vault root before the next filing job.", "vault_enter_folder(folder_name='..')"),
                _turn("I'd like you to open the folder I'm filing into next."),
                _turn(
                    "The destination for this job is the root's studio folder. Open that.",
                    "vault_enter_folder(folder_name='studio')",
                ),
                _turn(
                    "Put the tag 'to-print' on proof-final.md.",
                    "vault_tag_note(note_name='proof-final.md', tag='to-print')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Please open fieldwork, and read jetty.md with its tags.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_read_note(note_name='jetty.md')",
                ),
                _turn("Add a tag to jetty.md so the crew can find it later."),
                _turn("The tag should be 'access-check'.", "vault_tag_note(note_name='jetty.md', tag='access-check')"),
                _turn(
                    "Move jetty.md up to the root for the crew, but stay in fieldwork yourself.",
                    "vault_move_note(note_name='jetty.md', target_folder='..')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Enter studio and append the line 'Proof pulled on cotton.' to proof.md.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_append_note(note_name='proof.md', text='Proof pulled on cotton.')",
                ),
                _turn("Search that note for the word I need on the invoice."),
                _turn(
                    "The search word is 'cotton'. Give me every line containing it.",
                    "vault_search_note(note_name='proof.md', keyword='cotton')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Create an untagged root note named boxes.md with the text 'Three cartons on the dolly.'",
                    "vault_create_note(note_name='boxes.md', content='Three cartons on the dolly.')",
                ),
                _turn("Move boxes.md into its destination folder. Stay at the root afterward."),
                _turn(
                    "Use fieldwork as the destination.",
                    "vault_move_note(note_name='boxes.md', target_folder='fieldwork')",
                ),
            ),
        ],
        _LONG: [
            _case(
                _VAULT,
                _turn(
                    "From this vault root, recursively find note and folder names containing 'tide'.",
                    "vault_find_items(keyword='tide')",
                ),
                _turn(
                    "Open fieldwork, then tidelines. List its direct contents including archived notes.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                    "vault_list_items(include_archived=True)",
                ),
                _turn(
                    "In the archived tide-old.md, append 'Original staff gauge retained.' as a new line.",
                    "vault_append_note(note_name='tide-old.md', text='Original staff gauge retained.')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Search the entire vault recursively for names containing 'proof'.",
                    "vault_find_items(keyword='proof')",
                ),
                _turn(
                    "Enter the studio folder and show the line-by-line diff from proof.md to proof-final.md.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_compare_notes(note_a='proof.md', note_b='proof-final.md')",
                ),
                _turn(
                    "Take proof-final.md to the root, then go back to the root as well.",
                    "vault_move_note(note_name='proof-final.md', target_folder='..')",
                    "vault_enter_folder(folder_name='..')",
                ),
            ),
            _case(
                _VAULT,
                _turn("Find names containing 'jetty' anywhere under the root.", "vault_find_items(keyword='jetty')"),
                _turn(
                    "Enter fieldwork and show the lines containing 'Gate' in jetty.md.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_search_note(note_name='jetty.md', keyword='Gate')",
                ),
                _turn(
                    "Add 'Gate key is with the survey lead.' to jetty.md as a separate line.",
                    "vault_append_note(note_name='jetty.md', text='Gate key is with the survey lead.')",
                ),
                _turn(
                    "Read all the lines with 'Gate' in jetty.md again.",
                    "vault_search_note(note_name='jetty.md', keyword='Gate')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Run a recursive name search for 'routes' from the vault root.",
                    "vault_find_items(keyword='routes')",
                ),
                _turn(
                    "Go into handoff and append 'Shore crew: south slip.' to routes.md as a new line.",
                    "vault_enter_folder(folder_name='handoff')",
                    "vault_append_note(note_name='routes.md', text='Shore crew: south slip.')",
                ),
                _turn(
                    "Go up to the root and search all its descendants for item names containing 'retro_log_039'.",
                    "vault_enter_folder(folder_name='..')",
                    "vault_find_items(keyword='retro_log_039')",
                ),
                _turn(
                    "Enter historical_logs and find the line containing 'Reference code' inside retro_log_039.md.",
                    "vault_enter_folder(folder_name='historical_logs')",
                    "vault_search_note(note_name='retro_log_039.md', keyword='Reference code')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Find all item names containing 'dispatch' below the root, recursively.",
                    "vault_find_items(keyword='dispatch')",
                ),
                _turn(
                    "Move the root's dispatch.md into handoff and enter handoff.",
                    "vault_move_note(note_name='dispatch.md', target_folder='handoff')",
                    "vault_enter_folder(folder_name='handoff')",
                ),
                _turn(
                    "Attach 'pier-run' to dispatch.md and list the immediate contents of this folder, excluding archived notes.",
                    "vault_tag_note(note_name='dispatch.md', tag='pier-run')",
                    "vault_list_items()",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "From the root, recursively locate item names that contain 'retro_log_014'.",
                    "vault_find_items(keyword='retro_log_014')",
                ),
                _turn(
                    "Go into historical_logs and read retro_log_014.md with its tags.",
                    "vault_enter_folder(folder_name='historical_logs')",
                    "vault_read_note(note_name='retro_log_014.md')",
                ),
                _turn(
                    "Put the tag 'cited' on retro_log_014.md and return one level to the root.",
                    "vault_tag_note(note_name='retro_log_014.md', tag='cited')",
                    "vault_enter_folder(folder_name='..')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Open fieldwork, then tidelines. List the notes and subfolders right here, omitting archived notes.",
                    "vault_enter_folder(folder_name='fieldwork')",
                    "vault_enter_folder(folder_name='tidelines')",
                    "vault_list_items()",
                ),
                _turn(
                    "Move tide-west.md up to fieldwork, then move up one level yourself.",
                    "vault_move_note(note_name='tide-west.md', target_folder='..')",
                    "vault_enter_folder(folder_name='..')",
                ),
                _turn(
                    "Go up to the vault root and do a recursive name search for 'tide-west'.",
                    "vault_enter_folder(folder_name='..')",
                    "vault_find_items(keyword='tide-west')",
                ),
            ),
            _case(
                _VAULT,
                _turn(
                    "Find every note or folder name containing 'plates' from the root, recursively.",
                    "vault_find_items(keyword='plates')",
                ),
                _turn(
                    "Enter studio and then open plates. Make a note named copper.md saying precisely 'Plate 2 degreased.' with tag 'etching'.",
                    "vault_enter_folder(folder_name='studio')",
                    "vault_enter_folder(folder_name='plates')",
                    "vault_create_note(note_name='copper.md', content='Plate 2 degreased.', tags=['etching'])",
                ),
                _turn(
                    "Go up to studio, then to the root. Recursively search item names from the root for 'copper'.",
                    "vault_enter_folder(folder_name='..')",
                    "vault_enter_folder(folder_name='..')",
                    "vault_find_items(keyword='copper')",
                ),
            ),
        ],
    }


def _calendar_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _CALENDAR,
                _turn(
                    "Sign in to the room calendar for remy@wharf.example with code reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Check whether the Loft is free 10:00–11:00 on January 19, 2027.",
                    "check_room_availability(room_name='Loft', date='2027-01-19', start_hour=10, end_hour=11)",
                ),
                _turn(
                    "Book that Loft hour under the title 'Folio Sorting'. No other guests for now.",
                    "create_calendar_event(title='Folio Sorting', date='2027-01-19', start_hour=10, end_hour=11, room_name='Loft')",
                ),
                _turn(
                    "Invite sol@wharf.example to the event we just made.",
                    "add_event_attendee(event_id='EVT480', attendee_email='sol@wharf.example')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Use sol@wharf.example and passcode flint-74 to open the calendar.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Move Print Proof, EVT471, to 2027-01-21 from 16:00 to 18:00. Keep the room.",
                    "reschedule_calendar_event(event_id='EVT471', new_date='2027-01-21', new_start_hour=16, new_end_hour=18)",
                ),
                _turn(
                    "Make that proof's reminder go off 45 minutes ahead.",
                    "set_event_reminder(event_id='EVT471', minutes_before=45)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn("Who, if anyone, is signed in to the room calendar?", "calendar_get_login_status()"),
                _turn(
                    "Sign in as remy@wharf.example with reed-82 and list the scheduled events on January 20, 2027.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                    "list_calendar_events(date='2027-01-20')",
                ),
                _turn("The map review is off. Cancel EVT472.", "cancel_calendar_event(event_id='EVT472')"),
                _turn(
                    "Check whether Lookout is free that same date from 11:00 to 12:00 now.",
                    "check_room_availability(room_name='Lookout', date='2027-01-20', start_hour=11, end_hour=12)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the calendar under sol@wharf.example with flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Create a virtual event called 'Press Check' on 2027-01-22 from 14:00 to 15:00. The only extra attendee is ink@wharf.example.",
                    "create_calendar_event(title='Press Check', date='2027-01-22', start_hour=14, end_hour=15, attendees=['ink@wharf.example'])",
                ),
                _turn(
                    "The press team needs that time back. Cancel the virtual event you just created.",
                    "cancel_calendar_event(event_id='EVT480')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "For the packing crew, sign into the schedule as remy@wharf.example. The passcode is reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Get the complete event details for EVT470, especially the existing guest list.",
                    "get_calendar_event(event_id='EVT470')",
                ),
                _turn(
                    "Add freight@wharf.example to EVT470 and set its reminder to 60 minutes before the start.",
                    "add_event_attendee(event_id='EVT470', attendee_email='freight@wharf.example')",
                    "set_event_reminder(event_id='EVT470', minutes_before=60)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Before logging in, check the Kiln room for conflicts on 2027-01-20 from 15:00 to 16:00.",
                    "check_room_availability(room_name='Kiln', date='2027-01-20', start_hour=15, end_hour=16)",
                ),
                _turn(
                    "Sign in with sol@wharf.example and flint-74. Move the blocking event, Clay Pickup EVT473, to 17:00–18:00 that day.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                    "reschedule_calendar_event(event_id='EVT473', new_date='2027-01-20', new_start_hour=17, new_end_hour=18)",
                ),
                _turn(
                    "Use the cleared 15:00–16:00 Kiln slot for 'Glaze Trials'. No additional guests.",
                    "create_calendar_event(title='Glaze Trials', date='2027-01-20', start_hour=15, end_hour=16, room_name='Kiln')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Log into the shared calendar as remy@wharf.example using reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Hold Lookout on January 22, 2027 from 08:00 to 10:00 for 'Slipway Survey'. Invite tide@wharf.example.",
                    "create_calendar_event(title='Slipway Survey', date='2027-01-22', start_hour=8, end_hour=10, room_name='Lookout', attendees=['tide@wharf.example'])",
                ),
                _turn(
                    "The tide crew can only make 09:00 to 11:00. Shift the event you made to those hours on the same date.",
                    "reschedule_calendar_event(event_id='EVT480', new_date='2027-01-22', new_start_hour=9, new_end_hour=11)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign in for the assembly schedule with sol@wharf.example and passcode flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Remove Clay Pickup EVT473 from the schedule by cancelling it.",
                    "cancel_calendar_event(event_id='EVT473')",
                ),
                _turn(
                    "Invite courier@wharf.example to the Print Proof event EVT471 instead.",
                    "add_event_attendee(event_id='EVT471', attendee_email='courier@wharf.example')",
                ),
                _turn(
                    "Give me the details for EVT471 so I can forward the revised invitation.",
                    "get_calendar_event(event_id='EVT471')",
                ),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _CALENDAR,
                _turn(
                    "Log into the booking calendar with remy@wharf.example and reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                *_withhold(
                    "Set a reminder 35 minutes before Crate Inspection, EVT470.",
                    "set_event_reminder(event_id='EVT470', minutes_before=35)",
                ),
                _turn(
                    "Read the full details of EVT470 with its new reminder.", "get_calendar_event(event_id='EVT470')"
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the calendar with sol@wharf.example and flint-74 for the press run.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                *_withhold(
                    "Book 'Paper Weigh-in' on 2027-01-21 from 07:00 to 08:00 in the Loft, with no guests besides me.",
                    "create_calendar_event(title='Paper Weigh-in', date='2027-01-21', start_hour=7, end_hour=8, room_name='Loft')",
                ),
                _turn(
                    "Add press@wharf.example to the booking you just made.",
                    "add_event_attendee(event_id='EVT480', attendee_email='press@wharf.example')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign into the calendar as remy@wharf.example. The code is reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                *_withhold(
                    "The maps aren't ready. Move Map Review EVT472 to January 21, 2027, 14:00–15:00, without changing the room.",
                    "reschedule_calendar_event(event_id='EVT472', new_date='2027-01-21', new_start_hour=14, new_end_hour=15)",
                ),
                _turn("Now list what's scheduled on January 21, 2027.", "list_calendar_events(date='2027-01-21')"),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Use sol@wharf.example with flint-74 to start my calendar session.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn("Get the current details of Clay Pickup, EVT473.", "get_calendar_event(event_id='EVT473')"),
                *_withhold(
                    "Please cancel Clay Pickup EVT473. The clay is staying here.",
                    "cancel_calendar_event(event_id='EVT473')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the room calendar with remy@wharf.example, reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                *_withhold(
                    "Invite dean@wharf.example to Crate Inspection EVT470.",
                    "add_event_attendee(event_id='EVT470', attendee_email='dean@wharf.example')",
                ),
                _turn(
                    "Set the same inspection's alert for 25 minutes before it begins.",
                    "set_event_reminder(event_id='EVT470', minutes_before=25)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Use remy@wharf.example and reed-82 for my calendar login.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn("Cancel the 09:00 Crate Inspection, EVT470.", "cancel_calendar_event(event_id='EVT470')"),
                *_withhold(
                    "Check whether the Loft is available on 2027-01-19 from 09:00 to 10:00 now.",
                    "check_room_availability(room_name='Loft', date='2027-01-19', start_hour=9, end_hour=10)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the calendar with account sol@wharf.example and code flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Set a 90-minute lead on the Print Proof reminder for EVT471.",
                    "set_event_reminder(event_id='EVT471', minutes_before=90)",
                ),
                *_withhold(
                    "Show the scheduled entries for 2027-01-19 only.", "list_calendar_events(date='2027-01-19')"
                ),
            ),
            _case(
                _CALENDAR,
                _turn("Could you check if a calendar session is already signed in?", "calendar_get_login_status()"),
                *_withhold(
                    "Sign into the calendar for remy@wharf.example. The passcode is reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Please set Map Review EVT472 to remind me 50 minutes early.",
                    "set_event_reminder(event_id='EVT472', minutes_before=50)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Use sol@wharf.example, flint-74, on the meeting calendar.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Create 'Courier Handoff' in Lookout on 2027-01-21 from 10:00 to 11:00, with no extra attendees.",
                    "create_calendar_event(title='Courier Handoff', date='2027-01-21', start_hour=10, end_hour=11, room_name='Lookout')",
                ),
                *_withhold(
                    "Read me the full event details for that new handoff booking.",
                    "get_calendar_event(event_id='EVT480')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign into the calendar with sol@wharf.example and passcode flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Create 'Foam Cutting' as a virtual meeting on January 23, 2027, 12:00 to 13:00. No guests beyond my account.",
                    "create_calendar_event(title='Foam Cutting', date='2027-01-23', start_hour=12, end_hour=13)",
                ),
                *_withhold(
                    "Move the meeting you just created to 2027-01-24 at 08:00–09:00.",
                    "reschedule_calendar_event(event_id='EVT480', new_date='2027-01-24', new_start_hour=8, new_end_hour=9)",
                ),
                _turn(
                    "Set its reminder to 10 minutes ahead.", "set_event_reminder(event_id='EVT480', minutes_before=10)"
                ),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _CALENDAR,
                _turn(
                    "Sign into the calendar with remy@wharf.example and reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn("Change the reminder lead time on the Crate Inspection, EVT470."),
                _turn(
                    "Set it for 75 minutes before the inspection starts.",
                    "set_event_reminder(event_id='EVT470', minutes_before=75)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Use sol@wharf.example and flint-74 to log into the calendar.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn("List meetings still scheduled on January 19, 2027.", "list_calendar_events(date='2027-01-19')"),
                _turn("Cancel one of those two bookings."),
                _turn("Cancel Print Proof, EVT471.", "cancel_calendar_event(event_id='EVT471')"),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "For the layout session, sign in with sol@wharf.example and passcode flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn("Reserve Lookout on 2027-01-23 under the title 'Layout Table'. No other attendees."),
                _turn(
                    "Use the 10:00 to 12:00 slot that day.",
                    "create_calendar_event(title='Layout Table', date='2027-01-23', start_hour=10, end_hour=12, room_name='Lookout')",
                ),
                _turn(
                    "Set a 40-minute reminder on that booking.",
                    "set_event_reminder(event_id='EVT480', minutes_before=40)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn("Is anyone signed in on the meeting calendar right now?", "calendar_get_login_status()"),
                _turn("Sign in to the shared calendar as remy@wharf.example."),
                _turn(
                    "The passcode for this session is reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Invite dock@wharf.example to the Crate Inspection EVT470.",
                    "add_event_attendee(event_id='EVT470', attendee_email='dock@wharf.example')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Log into the calendar with remy@wharf.example, code reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn("Move the Map Review EVT472 to January 21, 2027, in the same room. We'll need to pick a time."),
                _turn(
                    "Take 08:00–10:00 on January 21.",
                    "reschedule_calendar_event(event_id='EVT472', new_date='2027-01-21', new_start_hour=8, new_end_hour=10)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the room calendar for sol@wharf.example using flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Create a virtual meeting called 'Dispatch Check' from 09:00 to 10:00. The only guest besides me should be dispatch@wharf.example."
                ),
                _turn(
                    "Put it on 2027-01-26.",
                    "create_calendar_event(title='Dispatch Check', date='2027-01-26', start_hour=9, end_hour=10, attendees=['dispatch@wharf.example'])",
                ),
                _turn("Pull up all the details of the new meeting.", "get_calendar_event(event_id='EVT480')"),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign into my calendar as remy@wharf.example with reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn("Add the new site contact to Crate Inspection EVT470."),
                _turn(
                    "Use this email for the invite: yard@wharf.example.",
                    "add_event_attendee(event_id='EVT470', attendee_email='yard@wharf.example')",
                ),
                _turn(
                    "For the same inspection, set a 20-minute reminder.",
                    "set_event_reminder(event_id='EVT470', minutes_before=20)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Log into the calendar with sol@wharf.example and flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn("Please show the events scheduled on 2027-01-20.", "list_calendar_events(date='2027-01-20')"),
                _turn("Give one of those events a one-hour reminder."),
                _turn(
                    "Put the hour-ahead reminder on Clay Pickup EVT473.",
                    "set_event_reminder(event_id='EVT473', minutes_before=60)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the booking calendar with account remy@wharf.example and code reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Set up a no-guest session in the Kiln room on January 22, 2027 from 16:00 to 17:00. I still need to give you its title."
                ),
                _turn(
                    "Use the exact title 'Clay Sample Labels'.",
                    "create_calendar_event(title='Clay Sample Labels', date='2027-01-22', start_hour=16, end_hour=17, room_name='Kiln')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Authenticate my calendar account sol@wharf.example with flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Move one of the Loft bookings on January 19 to January 22, 2027, from 10:00 to 11:00. Keep it in the Loft."
                ),
                _turn(
                    "Move the Crate Inspection, EVT470.",
                    "reschedule_calendar_event(event_id='EVT470', new_date='2027-01-22', new_start_hour=10, new_end_hour=11)",
                ),
            ),
        ],
        _LONG: [
            _case(
                _CALENDAR,
                _turn(
                    "Use sol@wharf.example with passcode flint-74 for the calendar.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Filter the room calendar to bookings scheduled on January 19, 2027.",
                    "list_calendar_events(date='2027-01-19')",
                ),
                _turn(
                    "The afternoon booking on that day is the one to cancel.",
                    "cancel_calendar_event(event_id='EVT471')",
                ),
                _turn(
                    "Check whether that opened the Loft from 13:00 to 14:00 on January 19, 2027.",
                    "check_room_availability(room_name='Loft', date='2027-01-19', start_hour=13, end_hour=14)",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign in with remy@wharf.example and reed-82. I'm reconciling the archived room entries.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "Pull just the scheduled calendar entries on January 1, 2025.",
                    "list_calendar_events(date='2025-01-01')",
                ),
                _turn(
                    "Cancel the standing briefing on that date as a duplicate archive entry.",
                    "cancel_calendar_event(event_id='EVTLC001')",
                ),
                _turn(
                    "List the scheduled entries for that same date once more.",
                    "list_calendar_events(date='2025-01-01')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "I need the Loft's availability from 09:00 to 10:00 on 2027-01-19. Show the conflicting IDs if it's occupied.",
                    "check_room_availability(room_name='Loft', date='2027-01-19', start_hour=9, end_hour=10)",
                ),
                _turn(
                    "Sign into the calendar with remy@wharf.example and reed-82, then move the conflicting entry to 2027-01-22 from 09:00 to 10:00 in the same room.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                    "reschedule_calendar_event(event_id='EVT470', new_date='2027-01-22', new_start_hour=9, new_end_hour=10)",
                ),
                _turn(
                    "List all scheduled meetings on January 22, 2027 now.", "list_calendar_events(date='2027-01-22')"
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Open the shared calendar with remy@wharf.example, passcode reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn("Filter the schedule down to January 20, 2027.", "list_calendar_events(date='2027-01-20')"),
                _turn(
                    "Move that day's Lookout meeting to January 21, 2027, at 14:00–16:00 in the same room.",
                    "reschedule_calendar_event(event_id='EVT472', new_date='2027-01-21', new_start_hour=14, new_end_hour=16)",
                ),
                _turn(
                    "Invite maps@wharf.example to the moved meeting.",
                    "add_event_attendee(event_id='EVT472', attendee_email='maps@wharf.example')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Log in to the bookings calendar as sol@wharf.example with flint-74.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                ),
                _turn(
                    "Check Lookout for availability on 2027-01-20 from 10:00 to 11:00.",
                    "check_room_availability(room_name='Lookout', date='2027-01-20', start_hour=10, end_hour=11)",
                ),
                _turn(
                    "Use exactly that slot for 'Scale Drawing Check' and invite jo@wharf.example.",
                    "create_calendar_event(title='Scale Drawing Check', date='2027-01-20', start_hour=10, end_hour=11, room_name='Lookout', attendees=['jo@wharf.example'])",
                ),
                _turn(
                    "Show the full updated schedule for January 20, 2027.",
                    "list_calendar_events(date='2027-01-20')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Show any Kiln calendar conflicts on January 1, 2025, from 09:00 to 10:00. I'm cleaning the archive.",
                    "check_room_availability(room_name='Kiln', date='2025-01-01', start_hour=9, end_hour=10)",
                ),
                _turn(
                    "Sign in with sol@wharf.example and flint-74, and retrieve the complete details of the conflicting entry.",
                    "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                    "get_calendar_event(event_id='EVTLC001')",
                ),
                _turn(
                    "That stale room hold can be cancelled. Cancel the conflicting event.",
                    "cancel_calendar_event(event_id='EVTLC001')",
                ),
            ),
            _case(
                _CALENDAR,
                _turn(
                    "Sign in to the event calendar as remy@wharf.example with reed-82.",
                    "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                ),
                _turn(
                    "List the entries for 2027-01-21 only, to see what's already on the schedule.",
                    "list_calendar_events(date='2027-01-21')",
                ),
                _turn(
                    "Put 'Volunteer Brief' on that date from 18:00 to 19:00 in Kiln. Invite intro@wharf.example.",
                    "create_calendar_event(title='Volunteer Brief', date='2027-01-21', start_hour=18, end_hour=19, room_name='Kiln', attendees=['intro@wharf.example'])",
                ),
                _turn(
                    "Make the new brief's alert ring 30 minutes ahead.",
                    "set_event_reminder(event_id='EVT480', minutes_before=30)",
                ),
            ),
        ],
    }


def _shop_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _SHOP,
                _turn(
                    "Sign into the supplies shop with BUY42 and twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn(
                    "Add one cutting mat, SKU210, to the cart and apply BIND15.",
                    "add_to_cart(sku='SKU210')",
                    "apply_promo_code(code='BIND15')",
                ),
                _turn("Show the whole cart with its discount and final total.", "view_cart()"),
                _turn(
                    "Check out to 27 Lantern Quay, Bell Inlet.",
                    "place_order(shipping_address='27 Lantern Quay, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Give me price, category and remaining stock for the map sleeve SKU213.",
                    "get_product_info(sku='SKU213')",
                ),
                _turn(
                    "Sign into the store as BUY73 using flax-51 and add two SKU213 sleeves to the cart.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU213', quantity=2)",
                ),
                _turn(
                    "I found one in storage. Remove SKU213 completely, then put one back in the cart.",
                    "remove_from_cart(sku='SKU213')",
                    "add_to_cart(sku='SKU213')",
                ),
                _turn(
                    "Place the order to 4 Buoy Court, Bell Inlet.",
                    "place_order(shipping_address='4 Buoy Court, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open the store account BUY42 with password twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn(
                    "Get the order details and status of ORD740. I need to see what's in the shipment.",
                    "get_order_status(order_id='ORD740')",
                ),
                _turn("Cancel ORD740 and refund it to the store wallet.", "cancel_order(order_id='ORD740')"),
                _turn("Now put one roll of linen tape SKU216 in the cart.", "add_to_cart(sku='SKU216')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Find Fieldwork products priced at $25 or less whose name contains 'Map'.",
                    "search_products(keyword='Map', category='Fieldwork', max_price=25.0)",
                ),
                _turn(
                    "Log into BUY73 with flax-51, then add one map sleeve SKU213 and one pack of clips SKU212.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU213')",
                    "add_to_cart(sku='SKU212')",
                ),
                _turn(
                    "Apply FIELD8 and show the updated cart with the discount and total.",
                    "apply_promo_code(code='FIELD8')",
                    "view_cart()",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Shop for the bindery using account BUY42 with password twill-39. Sign in now.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn(
                    "Put four units of SKU211 in the cart. That's the waxed linen thread.",
                    "add_to_cart(sku='SKU211', quantity=4)",
                ),
                _turn(
                    "Send the cart to 9 Quill Yard, Bell Inlet. Go ahead and place the order.",
                    "place_order(shipping_address='9 Quill Yard, Bell Inlet')",
                ),
                _turn(
                    "The shipment is a duplicate. Cancel the order we just placed.", "cancel_order(order_id='ORD750')"
                ),
            ),
            _case(
                _SHOP,
                _turn("Can you check whether the supplies store is already signed in?", "shop_get_login_status()"),
                _turn(
                    "Sign in to BUY73 with flax-51 and start a cart with two units of SKU214 for the sampler box.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU214', quantity=2)",
                ),
                _turn(
                    "Add three SKU216 to the same cart, then remove the SKU214 line entirely.",
                    "add_to_cart(sku='SKU216', quantity=3)",
                    "remove_from_cart(sku='SKU214')",
                ),
                _turn("Show the line items, discounts and totals for the revised cart.", "view_cart()"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign into the shop as BUY73 using flax-51. I need an orientation aid for the inlet trip.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                ),
                _turn(
                    "Add one Pocket Tide Compass, SKU215, and apply FIELD8.",
                    "add_to_cart(sku='SKU215')",
                    "apply_promo_code(code='FIELD8')",
                ),
                _turn(
                    "Checkout address: 33 Wren Slip, Bell Inlet. Place the order there.",
                    "place_order(shipping_address='33 Wren Slip, Bell Inlet')",
                ),
                _turn(
                    "Give me the order details and processing status of that purchase.",
                    "get_order_status(order_id='ORD750')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open store account BUY42. My password is twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn(
                    "Cancel the map sleeve shipment ORD741. I can pick up supplies in person.",
                    "cancel_order(order_id='ORD741')",
                ),
                _turn(
                    "Pull the complete record for SKU213 so I see the shelf count after the cancellation.",
                    "get_product_info(sku='SKU213')",
                ),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _SHOP,
                _turn(
                    "Log into BUY42 with twill-39 and put two SKU212 packs in the cart.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU212', quantity=2)",
                ),
                *_withhold("Apply promo FIELD8 to this cart.", "apply_promo_code(code='FIELD8')"),
                _turn("Show the cart items, discount and total with that promo on it.", "view_cart()"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign into BUY73 with flax-51 and put one SKU210 in the cart.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU210')",
                ),
                *_withhold(
                    "Place the order. Deliver it to 61 Mooring Lane, Bell Inlet.",
                    "place_order(shipping_address='61 Mooring Lane, Bell Inlet')",
                ),
                _turn(
                    "Pull up the new order's status and shipping details for me.", "get_order_status(order_id='ORD750')"
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open the store account BUY42 with twill-39.", "shop_login(account_id='BUY42', password='twill-39')"
                ),
                *_withhold("Cancel the processing order ORD740 and refund it.", "cancel_order(order_id='ORD740')"),
                _turn("Show the complete status record for ORD740.", "get_order_status(order_id='ORD740')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open my store account BUY73 with password flax-51.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                ),
                *_withhold("Add three packs of SKU214 to the shopping cart.", "add_to_cart(sku='SKU214', quantity=3)"),
                _turn("I checked the cupboard. Remove the entire SKU214 line again.", "remove_from_cart(sku='SKU214')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign in to BUY42, twill-39, and add two rolls of SKU216 plus one SKU211.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU216', quantity=2)",
                    "add_to_cart(sku='SKU211')",
                ),
                *_withhold(
                    "Drop the SKU211 line completely. Keep the linen tape in the cart.",
                    "remove_from_cart(sku='SKU211')",
                ),
                _turn("Use coupon BIND15 on the tape.", "apply_promo_code(code='BIND15')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign into the craft store using BUY42 and twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn(
                    "Put two of SKU213 in the cart and apply FIELD8.",
                    "add_to_cart(sku='SKU213', quantity=2)",
                    "apply_promo_code(code='FIELD8')",
                ),
                *_withhold("Show my cart with every line item, subtotal, discount and payable total.", "view_cart()"),
            ),
            _case(
                _SHOP,
                _turn("Could you check whether I'm already logged into the shop?", "shop_get_login_status()"),
                *_withhold(
                    "Log into my shop account BUY73. The password is flax-51.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                ),
                _turn("Put a single SKU215 compass in the cart.", "add_to_cart(sku='SKU215')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign in with BUY73 and flax-51 at the supplies store.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                ),
                *_withhold(
                    "Search Bookbinding for products containing 'Linen' in their name at $10 or less.",
                    "search_products(keyword='Linen', category='Bookbinding', max_price=10.0)",
                ),
                _turn("Put five of the one match in the cart.", "add_to_cart(sku='SKU211', quantity=5)"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open BUY42 using the password twill-39, then add one map sleeve SKU213 to my order cart.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU213')",
                ),
                _turn(
                    "Place the order at 92 Kelp Alley, Bell Inlet.",
                    "place_order(shipping_address='92 Kelp Alley, Bell Inlet')",
                ),
                *_withhold(
                    "Look up the order we just made. Show the full record with its status.",
                    "get_order_status(order_id='ORD750')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Use BUY42 and twill-39 to log into the shop.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn("Cancel ORD741 before it goes out.", "cancel_order(order_id='ORD741')"),
                *_withhold(
                    "Pull the complete product record for SKU213 so I can verify the new stock level.",
                    "get_product_info(sku='SKU213')",
                ),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _SHOP,
                _turn(
                    "Sign into the shop with BUY42 and twill-39 and put two SKU212 packs in the cart.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU212', quantity=2)",
                ),
                _turn("I'm ready to place the order for the clips."),
                _turn(
                    "Ship the order to 16 Spindle Mews, Bell Inlet.",
                    "place_order(shipping_address='16 Spindle Mews, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Open the store account BUY42 using password twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn("Cancel one of my two processing orders."),
                _turn("Cancel ORD741, the order with the map sleeve.", "cancel_order(order_id='ORD741')"),
                _turn(
                    "Show me the remaining order ORD740, with details and status.",
                    "get_order_status(order_id='ORD740')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Log in as BUY73 with flax-51 and put one SKU210 and two SKU212 in the cart.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU210')",
                    "add_to_cart(sku='SKU212', quantity=2)",
                ),
                _turn("Use the discount code I have for this basket."),
                _turn("Use BIND15 for this one.", "apply_promo_code(code='BIND15')"),
                _turn("Show the cart and its discounted total now.", "view_cart()"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Search Fieldwork for product names containing 'Map', up to $25 inclusive.",
                    "search_products(keyword='Map', category='Fieldwork', max_price=25.0)",
                ),
                _turn("Sign into the store with account BUY73."),
                _turn("My password is flax-51.", "shop_login(account_id='BUY73', password='flax-51')"),
                _turn("Put one SKU212 into the cart.", "add_to_cart(sku='SKU212')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign in to BUY42 with twill-39. Start a cart with one SKU210 and one SKU216.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU210')",
                    "add_to_cart(sku='SKU216')",
                ),
                _turn("Remove one of those two lines from the cart completely."),
                _turn("Take out SKU210, the cutting mat.", "remove_from_cart(sku='SKU210')"),
            ),
            _case(
                _SHOP,
                _turn("Store login: BUY73, flax-51.", "shop_login(account_id='BUY73', password='flax-51')"),
                _turn(
                    "Find Bookbinding products with 'Linen' in their name, without a price cap.",
                    "search_products(keyword='Linen', category='Bookbinding')",
                ),
                _turn("Add one of those linen product options to the cart."),
                _turn("I only want one roll of Wide Linen Tape, SKU216.", "add_to_cart(sku='SKU216')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Use BUY42 and twill-39 for the store, then add one compass SKU215.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU215')",
                ),
                _turn("Apply FIELD8 for this delivery.", "apply_promo_code(code='FIELD8')"),
                _turn("Send it out. Please complete checkout."),
                _turn(
                    "The delivery address is 45 Chart Way, Bell Inlet. Use it for the checkout.",
                    "place_order(shipping_address='45 Chart Way, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn("Show the full product record for SKU214, the sample cards.", "get_product_info(sku='SKU214')"),
                _turn("Log into the store for me with password flax-51. I need to give you the account number."),
                _turn("The account number is BUY73.", "shop_login(account_id='BUY73', password='flax-51')"),
                _turn("Add two packs of those sample cards to the cart.", "add_to_cart(sku='SKU214', quantity=2)"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Log into the bindery's store account BUY42 using twill-39.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                ),
                _turn("Put the paper tool I need in the basket, quantity two."),
                _turn("I meant two of the slipcase cutting mat SKU210.", "add_to_cart(sku='SKU210', quantity=2)"),
                _turn("Apply BIND15 to the mat order, but leave it in the basket.", "apply_promo_code(code='BIND15')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Sign in with BUY42 and twill-39 and add one cutting mat SKU210 to the cart.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU210')",
                ),
                _turn(
                    "Check it out to 22 Wax Court, Bell Inlet.",
                    "place_order(shipping_address='22 Wax Court, Bell Inlet')",
                ),
                _turn("Cancel one of my cutting mat orders."),
                _turn("Cancel the one I just placed for Wax Court.", "cancel_order(order_id='ORD750')"),
            ),
        ],
        _LONG: [
            _case(
                _SHOP,
                _turn(
                    "Search the Stationery category for products whose name contains 'Linen' and cost no more than $15.",
                    "search_products(keyword='Linen', category='Stationery', max_price=15.0)",
                ),
                _turn(
                    "Sign in to BUY73 with flax-51 and add three packs of the matching sample cards.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU214', quantity=3)",
                ),
                _turn("Show my cart and total. I'll use them for the expense request.", "view_cart()"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Find Fieldwork products with 'Map' in the name up to $25.",
                    "search_products(keyword='Map', category='Fieldwork', max_price=25.0)",
                ),
                _turn(
                    "Open BUY42 using twill-39. Add two of the cheaper matching SKU and one of the more expensive one.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU212', quantity=2)",
                    "add_to_cart(sku='SKU213')",
                ),
                _turn(
                    "Use FIELD8 on that basket and ship it to 5 Shingle Place, Bell Inlet.",
                    "apply_promo_code(code='FIELD8')",
                    "place_order(shipping_address='5 Shingle Place, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "List Bookbinding products named with 'Linen' at $16 or less.",
                    "search_products(keyword='Linen', category='Bookbinding', max_price=16.0)",
                ),
                _turn(
                    "Log into BUY73 with flax-51 and add two of each of those matching products.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKU211', quantity=2)",
                    "add_to_cart(sku='SKU216', quantity=2)",
                ),
                _turn(
                    "Keep only the tape. Take the thread line out completely, then apply BIND15.",
                    "remove_from_cart(sku='SKU211')",
                    "apply_promo_code(code='BIND15')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Search Stationery for 'Surplus Item #5' in the product name, at no more than $22.",
                    "search_products(keyword='Surplus Item #5', category='Stationery', max_price=22.0)",
                ),
                _turn(
                    "Sign into BUY73 with flax-51 and add one unit of the matching surplus item to the cart.",
                    "shop_login(account_id='BUY73', password='flax-51')",
                    "add_to_cart(sku='SKULC005')",
                ),
                _turn(
                    "Check out to 13 Spool Green, Bell Inlet.",
                    "place_order(shipping_address='13 Spool Green, Bell Inlet')",
                ),
                _turn("Show the full order record for that shipment.", "get_order_status(order_id='ORD750')"),
            ),
            _case(
                _SHOP,
                _turn(
                    "Log in with BUY42 and twill-39, then cancel ORD741.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "cancel_order(order_id='ORD741')",
                ),
                _turn(
                    "Find Fieldwork products containing 'Sleeve' in the name at $30 or less.",
                    "search_products(keyword='Sleeve', category='Fieldwork', max_price=30.0)",
                ),
                _turn(
                    "Add one of that match and reorder it to 3 Tern Close, Bell Inlet.",
                    "add_to_cart(sku='SKU213')",
                    "place_order(shipping_address='3 Tern Close, Bell Inlet')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Find products in Fieldwork costing up to $70 with 'Compass' anywhere in the name.",
                    "search_products(keyword='Compass', category='Fieldwork', max_price=70.0)",
                ),
                _turn(
                    "Log into BUY42 with twill-39 and add one of the matched compass to my cart.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKU215')",
                ),
                _turn(
                    "Place the order to 15 Capstan Walk, Bell Inlet.",
                    "place_order(shipping_address='15 Capstan Walk, Bell Inlet')",
                ),
                _turn(
                    "Give me price, category and stock for the compass SKU215 after the purchase.",
                    "get_product_info(sku='SKU215')",
                ),
            ),
            _case(
                _SHOP,
                _turn(
                    "Search the surplus catalog for product names containing 'Surplus Item #12'. Filter to Hardware and cap it at $35.",
                    "search_products(keyword='Surplus Item #12', category='Hardware', max_price=35.0)",
                ),
                _turn(
                    "Use BUY42 and twill-39 to sign in and add two of that result.",
                    "shop_login(account_id='BUY42', password='twill-39')",
                    "add_to_cart(sku='SKULC012', quantity=2)",
                ),
                _turn("Show my cart and its full totals before I clear out the test purchase.", "view_cart()"),
                _turn("Take the surplus item line out of my cart now.", "remove_from_cart(sku='SKULC012')"),
            ),
        ],
    }


def _train_cross_cases() -> list[_Case]:
    return [
        _case(
            (_LIBRARY, _VAULT),
            _turn(
                "Use CARD82 and PIN 3916 at the library, then check out BK244 for the map table.",
                "library_login(member_id='CARD82', pin='3916')",
                "borrow_book(book_id='BK244')",
            ),
            _turn(
                "In the note vault, open fieldwork. Make an untagged note called atlas-loan.md saying exactly 'Borrowed BK244 for the map table.'",
                "vault_enter_folder(folder_name='fieldwork')",
                "vault_create_note(note_name='atlas-loan.md', content='Borrowed BK244 for the map table.')",
            ),
            _turn(
                "Renew that library loan once, then append exactly 'Loan renewed once.' to atlas-loan.md.",
                "renew_loan(book_id='BK244')",
                "vault_append_note(note_name='atlas-loan.md', text='Loan renewed once.')",
            ),
        ),
        _case(
            (_LIBRARY, _VAULT),
            _turn(
                "Sign in on library card CARD44 with PIN 0572 and place a hold on BK245.",
                "library_login(member_id='CARD44', pin='0572')",
                "place_hold(book_id='BK245')",
            ),
            _turn(
                "At the vault root, create reading-queue.md with the single tag 'library'. Write 'BK245 queue position: ' followed by the number from that hold confirmation and a period.",
                "vault_create_note(note_name='reading-queue.md', content='BK245 queue position: 1.', tags=['library'])",
            ),
            _turn(
                "Move reading-queue.md into studio and open studio so the list is in front of me.",
                "vault_move_note(note_name='reading-queue.md', target_folder='studio')",
                "vault_enter_folder(folder_name='studio')",
            ),
            _turn("Sign me out of the library kiosk.", "library_logout()"),
        ),
        _case(
            (_LIBRARY, _VAULT),
            _turn(
                "Start a library session as CARD63 with 6864. Return Winter Estuary Field Notes, BK242.",
                "library_login(member_id='CARD63', pin='6864')",
                "return_book(book_id='BK242')",
            ),
            _turn(
                "Open handoff in the vault and make returns.md with tag 'carryover' and exact text 'BK242 returned to circulation.'",
                "vault_enter_folder(folder_name='handoff')",
                "vault_create_note(note_name='returns.md', content='BK242 returned to circulation.', tags=['carryover'])",
            ),
            _turn(
                "For the next reader, sign out and sign into the library as CARD82 with PIN 3916, then check out the copy we returned.",
                "library_logout()",
                "library_login(member_id='CARD82', pin='3916')",
                "borrow_book(book_id='BK242')",
            ),
            _turn(
                "Add the line 'BK242 collected on CARD82.' to returns.md.",
                "vault_append_note(note_name='returns.md', text='BK242 collected on CARD82.')",
            ),
        ),
        _case(
            (_CALENDAR, _VAULT),
            _turn(
                "Sign into the calendar as remy@wharf.example with reed-82. Book 'Frame Count' in Lookout from 10:00 to 11:00 on 2027-01-21, with no other attendees.",
                "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                "create_calendar_event(title='Frame Count', date='2027-01-21', start_hour=10, end_hour=11, room_name='Lookout')",
            ),
            _turn(
                "Open studio in the vault. Create frame-count.md with tag 'schedule' and one line starting 'Frame Count booking: ' followed by the event ID and a period.",
                "vault_enter_folder(folder_name='studio')",
                "vault_create_note(note_name='frame-count.md', content='Frame Count booking: EVT480.', tags=['schedule'])",
            ),
            _turn(
                "Set a 25-minute reminder for that event and add the line 'Reminder: 25 minutes.' to frame-count.md.",
                "set_event_reminder(event_id='EVT480', minutes_before=25)",
                "vault_append_note(note_name='frame-count.md', text='Reminder: 25 minutes.')",
            ),
        ),
        _case(
            (_CALENDAR, _VAULT),
            _turn(
                "Sign into the calendar as sol@wharf.example with code flint-74. Cancel Clay Pickup EVT473.",
                "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                "cancel_calendar_event(event_id='EVT473')",
            ),
            _turn(
                "Enter handoff in the vault and append 'Clay pickup cancelled.' to routes.md.",
                "vault_enter_folder(folder_name='handoff')",
                "vault_append_note(note_name='routes.md', text='Clay pickup cancelled.')",
            ),
            _turn(
                "The kiln slot can go to the glaze team. Create 'Glaze Test' on 2027-01-20 in Kiln from 15:00 to 16:00. Invite glaze@wharf.example.",
                "create_calendar_event(title='Glaze Test', date='2027-01-20', start_hour=15, end_hour=16, room_name='Kiln', attendees=['glaze@wharf.example'])",
            ),
            _turn(
                "Add 'Glaze Test is using the released kiln slot.' as a new line in routes.md.",
                "vault_append_note(note_name='routes.md', text='Glaze Test is using the released kiln slot.')",
            ),
        ),
        _case(
            (_CALENDAR, _VAULT),
            _turn(
                "Enter fieldwork in the vault and show me just the lines containing 'Gate' from jetty.md.",
                "vault_enter_folder(folder_name='fieldwork')",
                "vault_search_note(note_name='jetty.md', keyword='Gate')",
            ),
            _turn(
                "Log into the calendar with remy@wharf.example and reed-82. Check Lookout from 08:00 to 09:00 on 2027-01-20.",
                "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                "check_room_availability(room_name='Lookout', date='2027-01-20', start_hour=8, end_hour=9)",
            ),
            _turn(
                "Book that room and slot as 'Jetty Access Brief'. Invite gate@wharf.example.",
                "create_calendar_event(title='Jetty Access Brief', date='2027-01-20', start_hour=8, end_hour=9, room_name='Lookout', attendees=['gate@wharf.example'])",
            ),
            _turn(
                "In jetty.md append the exact line 'Access brief at 08:00 in Lookout.'",
                "vault_append_note(note_name='jetty.md', text='Access brief at 08:00 in Lookout.')",
            ),
        ),
        _case(
            (_SHOP, _CALENDAR),
            _turn(
                "Use BUY73 and flax-51 at the supplies store. Add one SKU210 cutting mat and check it out to 74 Selvedge Row, Bell Inlet.",
                "shop_login(account_id='BUY73', password='flax-51')",
                "add_to_cart(sku='SKU210')",
                "place_order(shipping_address='74 Selvedge Row, Bell Inlet')",
            ),
            _turn(
                "Sign into the calendar with sol@wharf.example and flint-74. Make a virtual event on 2027-01-25, 11:00 to 12:00, with no extra attendees. Title it 'Check shipment ' followed by the new order ID.",
                "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                "create_calendar_event(title='Check shipment ORD750', date='2027-01-25', start_hour=11, end_hour=12)",
            ),
            _turn(
                "The mat is available locally. Cancel the order and the calendar event we just made.",
                "cancel_order(order_id='ORD750')",
                "cancel_calendar_event(event_id='EVT480')",
            ),
        ),
        _case(
            (_SHOP, _CALENDAR),
            _turn(
                "In the shop, use account BUY42 with twill-39. Check the full order record for ORD740.",
                "shop_login(account_id='BUY42', password='twill-39')",
                "get_order_status(order_id='ORD740')",
            ),
            _turn("Cancel ORD740. The mat reorder can go with the next batch.", "cancel_order(order_id='ORD740')"),
            _turn(
                "Open the calendar using remy@wharf.example and reed-82. Schedule 'Mat Reorder' as a virtual appointment on 2027-01-27 from 09:00 to 10:00 with no added guests.",
                "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                "create_calendar_event(title='Mat Reorder', date='2027-01-27', start_hour=9, end_hour=10)",
            ),
            _turn(
                "Use a 120-minute reminder on that reorder appointment.",
                "set_event_reminder(event_id='EVT480', minutes_before=120)",
            ),
        ),
        _case(
            (_SHOP, _CALENDAR),
            _turn(
                "Sign into the calendar with sol@wharf.example and flint-74. Add bindery@wharf.example to Print Proof EVT471.",
                "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                "add_event_attendee(event_id='EVT471', attendee_email='bindery@wharf.example')",
            ),
            _turn(
                "For that proof, get two units of the waxed thread SKU211. Use BUY73 and flax-51 to log into the shop and add them to the cart.",
                "shop_login(account_id='BUY73', password='flax-51')",
                "add_to_cart(sku='SKU211', quantity=2)",
            ),
            _turn(
                "Ship the cart to 11 Planer Court, Bell Inlet and move Print Proof to 2027-01-24, 13:00–14:00, in the same room.",
                "place_order(shipping_address='11 Planer Court, Bell Inlet')",
                "reschedule_calendar_event(event_id='EVT471', new_date='2027-01-24', new_start_hour=13, new_end_hour=14)",
            ),
        ),
        _case(
            (_LIBRARY, _CALENDAR),
            _turn(
                "At the library, sign in with CARD82 and 3916. Borrow BK247 for the lantern exhibit.",
                "library_login(member_id='CARD82', pin='3916')",
                "borrow_book(book_id='BK247')",
            ),
            _turn(
                "Log into the calendar with remy@wharf.example and reed-82, then book 'Lantern Reading' at Lookout on 2027-01-24, 10:00 to 11:00. Invite curator@wharf.example.",
                "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                "create_calendar_event(title='Lantern Reading', date='2027-01-24', start_hour=10, end_hour=11, room_name='Lookout', attendees=['curator@wharf.example'])",
            ),
            _turn(
                "Extend the lantern book loan once and move the booking we made to 2027-01-25 from 10:00 to 11:00.",
                "renew_loan(book_id='BK247')",
                "reschedule_calendar_event(event_id='EVT480', new_date='2027-01-25', new_start_hour=10, new_end_hour=11)",
            ),
        ),
        _case(
            (_LIBRARY, _CALENDAR),
            _turn(
                "Look up the complete catalog entry for BK244. I need the title for my calendar.",
                "get_book_details(book_id='BK244')",
            ),
            _turn(
                "Sign into the calendar as sol@wharf.example with flint-74. Make a virtual event on January 23, 2027, 15:00–16:00. Use the exact book title for the event and add no guests.",
                "calendar_login(user_email='sol@wharf.example', passcode='flint-74')",
                "create_calendar_event(title='Pocket Estuary Atlas', date='2027-01-23', start_hour=15, end_hour=16)",
            ),
            _turn(
                "Now log in at the library with CARD44 and PIN 0572 and borrow the atlas we looked up.",
                "library_login(member_id='CARD44', pin='0572')",
                "borrow_book(book_id='BK244')",
            ),
            _turn(
                "Invite chart@wharf.example to the virtual event.",
                "add_event_attendee(event_id='EVT480', attendee_email='chart@wharf.example')",
            ),
        ),
        _case(
            (_LIBRARY, _CALENDAR),
            _turn(
                "Log in at the library with CARD63 and 6864 and return BK246.",
                "library_login(member_id='CARD63', pin='6864')",
                "return_book(book_id='BK246')",
            ),
            _turn(
                "Log into the calendar as remy@wharf.example with reed-82. Cancel the associated Map Review, EVT472.",
                "calendar_login(user_email='remy@wharf.example', passcode='reed-82')",
                "cancel_calendar_event(event_id='EVT472')",
            ),
            _turn(
                "Check whether cancelling the review freed Lookout for 11:00 to 12:00 on 2027-01-20.",
                "check_room_availability(room_name='Lookout', date='2027-01-20', start_hour=11, end_hour=12)",
            ),
            _turn(
                "Book the cleared slot as 'Map Returns'. Add no attendees besides me.",
                "create_calendar_event(title='Map Returns', date='2027-01-20', start_hour=11, end_hour=12, room_name='Lookout')",
            ),
        ),
        _case(
            (_SHOP, _VAULT),
            _turn(
                "Sign in at the shop with BUY42 and twill-39. Add one SKU213 and apply FIELD8.",
                "shop_login(account_id='BUY42', password='twill-39')",
                "add_to_cart(sku='SKU213')",
                "apply_promo_code(code='FIELD8')",
            ),
            _turn(
                "Place the order to 68 Silt Avenue, Bell Inlet.",
                "place_order(shipping_address='68 Silt Avenue, Bell Inlet')",
            ),
            _turn(
                "In the vault, enter handoff and create sleeve-delivery.md with tag 'shipment'. Its text should be 'Map sleeve order: ' followed by the new order number and a period.",
                "vault_enter_folder(folder_name='handoff')",
                "vault_create_note(note_name='sleeve-delivery.md', content='Map sleeve order: ORD750.', tags=['shipment'])",
            ),
        ),
        _case(
            (_SHOP, _VAULT),
            _turn("Look up price, category and stock for SKU216.", "get_product_info(sku='SKU216')"),
            _turn(
                "Put the item in my notes. In the vault's studio folder create tape.md with no tags. Use 'Linen tape unit price: $' followed by the price with two decimal places and a final period.",
                "vault_enter_folder(folder_name='studio')",
                "vault_create_note(note_name='tape.md', content='Linen tape unit price: $16.00.', tags=[])",
            ),
            _turn(
                "Open store account BUY73 with flax-51 and add two units of the tape SKU216 to the cart.",
                "shop_login(account_id='BUY73', password='flax-51')",
                "add_to_cart(sku='SKU216', quantity=2)",
            ),
            _turn(
                "Append 'Two rolls in cart.' to tape.md in the vault.",
                "vault_append_note(note_name='tape.md', text='Two rolls in cart.')",
            ),
        ),
        _case(
            (_SHOP, _VAULT),
            _turn(
                "Open BUY42 in the store with twill-39 and cancel the sleeve order ORD741.",
                "shop_login(account_id='BUY42', password='twill-39')",
                "cancel_order(order_id='ORD741')",
            ),
            _turn(
                "Add the exact line 'ORD741 cancelled before dispatch.' to dispatch.md at the vault root.",
                "vault_append_note(note_name='dispatch.md', text='ORD741 cancelled before dispatch.')",
            ),
            _turn(
                "File dispatch.md in handoff, open handoff and tag dispatch.md 'reconciled'.",
                "vault_move_note(note_name='dispatch.md', target_folder='handoff')",
                "vault_enter_folder(folder_name='handoff')",
                "vault_tag_note(note_name='dispatch.md', tag='reconciled')",
            ),
        ),
        _case(
            (_LIBRARY, _SHOP),
            _turn(
                "Library login CARD44, PIN 0572. Put Margins and Thread BK245 on hold.",
                "library_login(member_id='CARD44', pin='0572')",
                "place_hold(book_id='BK245')",
            ),
            _turn(
                "While the book is out, I can stock the binding bench. Sign into the shop as BUY42 with twill-39 and add four units of SKU211.",
                "shop_login(account_id='BUY42', password='twill-39')",
                "add_to_cart(sku='SKU211', quantity=4)",
            ),
            _turn(
                "Apply BIND15 and check out to 25 Stitch Lane, Bell Inlet. Sign me out of the library too.",
                "apply_promo_code(code='BIND15')",
                "place_order(shipping_address='25 Stitch Lane, Bell Inlet')",
                "library_logout()",
            ),
        ),
        _case(
            (_LIBRARY, _SHOP),
            _turn(
                "Use CARD82 and PIN 3916 at the library and check out BK246.",
                "library_login(member_id='CARD82', pin='3916')",
                "borrow_book(book_id='BK246')",
            ),
            _turn(
                "Use BUY73 and flax-51 at the shop and add the waterproof sleeve SKU213 to the cart, one unit.",
                "shop_login(account_id='BUY73', password='flax-51')",
                "add_to_cart(sku='SKU213')",
            ),
            _turn(
                "I borrowed a sleeve from a friend. Remove SKU213 from the cart and renew the book we checked out once.",
                "remove_from_cart(sku='SKU213')",
                "renew_loan(book_id='BK246')",
            ),
        ),
        _case(
            (_LIBRARY, _SHOP),
            _turn(
                "Sign in at the store as BUY42 with twill-39 and add a single SKU210. Ship it to 7 Folio Lane, Bell Inlet.",
                "shop_login(account_id='BUY42', password='twill-39')",
                "add_to_cart(sku='SKU210')",
                "place_order(shipping_address='7 Folio Lane, Bell Inlet')",
            ),
            _turn(
                "At the library, sign in with CARD44 and 0572 and renew the journal-binding book BK243 once. I need it until the mat comes.",
                "library_login(member_id='CARD44', pin='0572')",
                "renew_loan(book_id='BK243')",
            ),
            _turn(
                "Pull the full status and details of the order we made, and sign me out of the library.",
                "get_order_status(order_id='ORD750')",
                "library_logout()",
            ),
        ),
    ]


def _home_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _HOME,
                _turn(
                    "Connect to the home hub HUB27 with PIN 5186 for the evening setup.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                ),
                _turn("Turn on the sunroom light LGT27.", "set_device_power(device_id='LGT27', power_on=True)"),
                _turn(
                    "Set that light to 45 percent brightness for reading.",
                    "set_light_brightness(device_id='LGT27', brightness=45)",
                ),
                _turn("Read back its complete current device state.", "get_device_state(device_id='LGT27')"),
            ),
            _case(
                _HOME,
                _turn(
                    "Authenticate the home hub using HUB27 and 5186.", "hub_authenticate(home_id='HUB27', pin='5186')"
                ),
                _turn("Run the saved porch_evening scene.", "activate_scene(scene_name='porch_evening')"),
                _turn(
                    "Turn off the LGT27 light again. Leave the rest of the scene in place.",
                    "set_device_power(device_id='LGT27', power_on=False)",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Start a session on home hub HUB27 with code 5186. List all devices in GuestRoom.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='GuestRoom')",
                ),
                _turn(
                    "Set the room's thermostat to 19 degrees Celsius in cool mode.",
                    "set_thermostat_temp(device_id='THM27', target_celsius=19, mode='cool')",
                ),
                _turn(
                    "Switch that thermostat off while the windows are open.",
                    "set_device_power(device_id='THM27', power_on=False)",
                ),
            ),
            _case(
                _HOME,
                _turn("Tell me if there's an authenticated home hub session.", "hub_get_auth_status()"),
                _turn(
                    "Sign in with home ID HUB27 and PIN 5186 and show every configured room.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_home_rooms()",
                ),
                _turn("Lock the landing door LCK27 for the night.", "set_door_lock(device_id='LCK27', locked=True)"),
            ),
            _case(
                _HOME,
                _turn(
                    "Use HUB27 with PIN 5186 for guest preparation.", "hub_authenticate(home_id='HUB27', pin='5186')"
                ),
                _turn("Run the guest_arrival scene now.", "activate_scene(scene_name='guest_arrival')"),
                _turn(
                    "For the child who's already asleep, dim LGT29 to 15 percent.",
                    "set_light_brightness(device_id='LGT29', brightness=15)",
                ),
                _turn(
                    "Set THM27 to 23 degrees Celsius in heat mode.",
                    "set_thermostat_temp(device_id='THM27', target_celsius=23, mode='heat')",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Open home hub HUB27 with PIN 5186 and show the current state of the utility plug PLG27.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "get_device_state(device_id='PLG27')",
                ),
                _turn(
                    "Power off PLG27 while I swap the desk fan.", "set_device_power(device_id='PLG27', power_on=False)"
                ),
                _turn(
                    "The fan is plugged in. Turn PLG27 back on and read its current device state after that.",
                    "set_device_power(device_id='PLG27', power_on=True)",
                    "get_device_state(device_id='PLG27')",
                ),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _HOME,
                _turn(
                    "Use home code 5186 to authenticate HUB27, then turn on LGT28.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "set_device_power(device_id='LGT28', power_on=True)",
                ),
                *_withhold(
                    "Set sunroom light LGT28 to 70 percent brightness.",
                    "set_light_brightness(device_id='LGT28', brightness=70)",
                ),
                _turn("Get the complete current device state of LGT28.", "get_device_state(device_id='LGT28')"),
            ),
            _case(
                _HOME,
                _turn("Authenticate home hub HUB27 using PIN 5186.", "hub_authenticate(home_id='HUB27', pin='5186')"),
                *_withhold(
                    "Set thermostat THM27 to heat at 24 degrees Celsius.",
                    "set_thermostat_temp(device_id='THM27', target_celsius=24, mode='heat')",
                ),
                _turn("Show the complete state of THM27 after that adjustment.", "get_device_state(device_id='THM27')"),
            ),
            _case(
                _HOME,
                _turn("Log into the home hub as HUB27 with PIN 5186.", "hub_authenticate(home_id='HUB27', pin='5186')"),
                *_withhold(
                    "Run the saved guest_arrival scene so the guest room is ready.",
                    "activate_scene(scene_name='guest_arrival')",
                ),
                _turn(
                    "Make LGT29 a little brighter than the scene setting. Use 80 percent.",
                    "set_light_brightness(device_id='LGT29', brightness=80)",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Open the house hub HUB27 with PIN 5186. List the devices in Landing.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='Landing')",
                ),
                *_withhold("Lock the landing door device LCK27.", "set_door_lock(device_id='LCK27', locked=True)"),
                _turn("Read the full current state of that lock.", "get_device_state(device_id='LCK27')"),
            ),
            _case(
                _HOME,
                _turn("Start my session on HUB27 with the code 5186.", "hub_authenticate(home_id='HUB27', pin='5186')"),
                *_withhold(
                    "Turn on the light LGT27 in the sunroom.", "set_device_power(device_id='LGT27', power_on=True)"
                ),
                _turn(
                    "Take it down to 22 percent for the film screening.",
                    "set_light_brightness(device_id='LGT27', brightness=22)",
                ),
            ),
            _case(
                _HOME,
                _turn("Check whether the hub is already authenticated.", "hub_get_auth_status()"),
                *_withhold(
                    "Connect to the home hub numbered HUB27 with the PIN 5186.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                ),
                _turn("Switch off the utility plug PLG27.", "set_device_power(device_id='PLG27', power_on=False)"),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _HOME,
                _turn("Check whether a home hub session is active.", "hub_get_auth_status()"),
                _turn("Please authenticate home HUB27."),
                _turn("Enter 5186 for the PIN.", "hub_authenticate(home_id='HUB27', pin='5186')"),
                _turn("Run the porch_evening scene.", "activate_scene(scene_name='porch_evening')"),
            ),
            _case(
                _HOME,
                _turn(
                    "Use home ID HUB27 and PIN 5186, then turn on LGT28.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "set_device_power(device_id='LGT28', power_on=True)",
                ),
                _turn("I need a different brightness for LGT28."),
                _turn("Use 58 percent for that light.", "set_light_brightness(device_id='LGT28', brightness=58)"),
            ),
            _case(
                _HOME,
                _turn(
                    "Sign in to HUB27 with 5186 and list all the devices in Sunroom.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='Sunroom')",
                ),
                _turn("Turn on one of the two sunroom lights."),
                _turn("Switch on LGT27.", "set_device_power(device_id='LGT27', power_on=True)"),
                _turn("Set its brightness to 36 percent.", "set_light_brightness(device_id='LGT27', brightness=36)"),
            ),
            _case(
                _HOME,
                _turn(
                    "Open a session on the house hub HUB27 using 5186.", "hub_authenticate(home_id='HUB27', pin='5186')"
                ),
                _turn("Set guest thermostat THM27 to a new target in heat mode."),
                _turn(
                    "Make the target 25 degrees Celsius.",
                    "set_thermostat_temp(device_id='THM27', target_celsius=25, mode='heat')",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Authenticate HUB27 with 5186 and read the plug PLG27's current state.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "get_device_state(device_id='PLG27')",
                ),
                _turn("Run one of the saved scenes for me."),
                _turn("Run guest_arrival. My guests just texted.", "activate_scene(scene_name='guest_arrival')"),
                _turn("Set their light LGT29 to 75 percent.", "set_light_brightness(device_id='LGT29', brightness=75)"),
            ),
            _case(
                _HOME,
                _turn(
                    "Connect to the hub with ID HUB27 and code 5186, then turn both LGT27 and LGT28 on.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "set_device_power(device_id='LGT27', power_on=True)",
                    "set_device_power(device_id='LGT28', power_on=True)",
                ),
                _turn("Dim one of those lights to 20 percent; I need one at its current setting."),
                _turn("Dim LGT28.", "set_light_brightness(device_id='LGT28', brightness=20)"),
            ),
        ],
        _LONG: [
            _case(
                _HOME,
                _turn(
                    "Log into HUB27 using PIN 5186 and list all devices in UtilityWing, including their IDs.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='UtilityWing')",
                ),
                _turn("Turn off the PLG27 plug in that list.", "set_device_power(device_id='PLG27', power_on=False)"),
                _turn(
                    "Read the full state of PLG27 to confirm the fan socket is off.",
                    "get_device_state(device_id='PLG27')",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Authenticate house hub HUB27 with 5186 and list its configured rooms.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_home_rooms()",
                ),
                _turn("Show the full device list only for GuestRoom.", "list_room_devices(room_name='GuestRoom')"),
                _turn(
                    "Run guest_arrival, then set that room's thermostat to 20 Celsius in auto mode.",
                    "activate_scene(scene_name='guest_arrival')",
                    "set_thermostat_temp(device_id='THM27', target_celsius=20, mode='auto')",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Sign into HUB27 with the PIN 5186 and show the devices in UtilityWing.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='UtilityWing')",
                ),
                _turn(
                    "Power on plug SENLC014 from that room list.",
                    "set_device_power(device_id='SENLC014', power_on=True)",
                ),
                _turn(
                    "Switch off SENLC015 next to it and then read the full states of both plugs.",
                    "set_device_power(device_id='SENLC015', power_on=False)",
                    "get_device_state(device_id='SENLC014')",
                    "get_device_state(device_id='SENLC015')",
                ),
            ),
            _case(
                _HOME,
                _turn(
                    "Open HUB27 using 5186 and list devices in Sunroom only.",
                    "hub_authenticate(home_id='HUB27', pin='5186')",
                    "list_room_devices(room_name='Sunroom')",
                ),
                _turn(
                    "Turn on both lights returned for that room.",
                    "set_device_power(device_id='LGT27', power_on=True)",
                    "set_device_power(device_id='LGT28', power_on=True)",
                ),
                _turn(
                    "Set the higher-numbered light in that pair to 62 percent.",
                    "set_light_brightness(device_id='LGT28', brightness=62)",
                ),
                _turn("List Sunroom devices again with their settings.", "list_room_devices(room_name='Sunroom')"),
            ),
        ],
    }


def _clinic_cases() -> _Suite:
    return {
        _BASE: [
            _case(
                _CLINIC,
                _turn(
                    "Sign me into the clinic as PT47. My birth year is 1988.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                _turn("Show the open schedule for Dr. Dune, doctor DR71.", "get_doctor_schedule(doctor_id='DR71')"),
                _turn(
                    "Book DR71 on 2027-02-08 at 09:00. Put 'Rash follow-up' in the reason field.",
                    "book_appointment(doctor_id='DR71', date='2027-02-08', slot='09:00', reason='Rash follow-up')",
                ),
                _turn(
                    "Move the visit you just booked to February 11, 2027 at 10:30.",
                    "reschedule_appointment(appointment_id='APT630', new_date='2027-02-11', new_slot='10:30')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Open my patient portal using PT47 and birth year 1988.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                _turn("Show only the Ferritin lab results in my record.", "get_lab_results(test_type='Ferritin')"),
                _turn(
                    "Cancel APT610. I made other arrangements for that visit.",
                    "cancel_appointment(appointment_id='APT610')",
                ),
                _turn("List all my appointments now, with their statuses.", "list_appointments()"),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Find Dermatology doctors with an opening on February 8, 2027.",
                    "search_doctors(specialty='Dermatology', day='2027-02-08')",
                ),
                _turn(
                    "Sign in as PT52 with birth year 1979. Book Dr. Holt, DR73, at 15:00 that day for 'Skin check'.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                    "book_appointment(doctor_id='DR73', date='2027-02-08', slot='15:00', reason='Skin check')",
                ),
                _turn(
                    "Cancel the new appointment. I'll call the practice myself.",
                    "cancel_appointment(appointment_id='APT630')",
                ),
            ),
            _case(
                _CLINIC,
                _turn("Would you check whether a patient is already signed in?", "clinic_get_login_status()"),
                _turn(
                    "Sign into PT47 with birth year 1988; I need to use the clinic portal.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                _turn(
                    "Request a refill of RX621 at Larch Corner Pharmacy.",
                    "request_prescription_refill(prescription_id='RX621', pharmacy_name='Larch Corner Pharmacy')",
                ),
                _turn(
                    "Send a refill request for RX620 to the same pharmacy too.",
                    "request_prescription_refill(prescription_id='RX620', pharmacy_name='Larch Corner Pharmacy')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Sign into patient account PT47 using 1988, and list all my appointments.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "list_appointments()",
                ),
                _turn(
                    "Move the hearing review APT611 to 2027-02-10 at 13:30.",
                    "reschedule_appointment(appointment_id='APT611', new_date='2027-02-10', new_slot='13:30')",
                ),
                _turn(
                    "Show Dr. Moss's open schedule, doctor DR72, so I can see which slot was released.",
                    "get_doctor_schedule(doctor_id='DR72')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Use PT52, birth year 1979, to open my clinic record and show my CBC results.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                    "get_lab_results(test_type='CBC')",
                ),
                _turn(
                    "Book DR71 on February 11, 2027 at 13:00 with the exact reason 'Review visit'.",
                    "book_appointment(doctor_id='DR71', date='2027-02-11', slot='13:00', reason='Review visit')",
                ),
                _turn(
                    "Show all appointments on the signed-in record so I can file the booking.", "list_appointments()"
                ),
            ),
        ],
        _MISS_FUNC: [
            _case(
                _CLINIC,
                _turn(
                    "Sign me into the clinic portal with patient ID PT52 and birth year 1979.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                ),
                *_withhold(
                    "Book Dr. Holt, DR73, for 2027-02-08 at 10:00. Enter 'Monthly follow-up' as the reason.",
                    "book_appointment(doctor_id='DR73', date='2027-02-08', slot='10:00', reason='Monthly follow-up')",
                ),
                _turn("List all my appointments for confirmation.", "list_appointments()"),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Open clinic account PT47 using birth year 1988.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                *_withhold(
                    "Move APT610 to February 11, 2027 at 13:00 with the same doctor.",
                    "reschedule_appointment(appointment_id='APT610', new_date='2027-02-11', new_slot='13:00')",
                ),
                _turn(
                    "Show the complete open schedule for DR71 after moving the visit.",
                    "get_doctor_schedule(doctor_id='DR71')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Use patient ID PT47 and birth year 1988 to sign into the appointment portal.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                *_withhold("Please cancel the hearing review APT611.", "cancel_appointment(appointment_id='APT611')"),
                _turn(
                    "Book Dr. Moss, DR72, at 11:00 on 2027-02-10. The exact reason for this one is 'Hearing aid fitting'.",
                    "book_appointment(doctor_id='DR72', date='2027-02-10', slot='11:00', reason='Hearing aid fitting')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Open PT47 in the clinic portal with birth year 1988, and show the CBC results.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "get_lab_results(test_type='CBC')",
                ),
                *_withhold(
                    "Send a refill request for RX620 to Paperbark Pharmacy.",
                    "request_prescription_refill(prescription_id='RX620', pharmacy_name='Paperbark Pharmacy')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Clinic sign-in is PT52; use 1979 for my birth year.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                ),
                *_withhold(
                    "Find the Dermatology doctors who have an opening on 2027-02-08.",
                    "search_doctors(specialty='Dermatology', day='2027-02-08')",
                ),
                _turn(
                    "Choose Dr. Dune, DR71, from those results. Make a booking at 14:30 that day with the exact reason 'Skin review'.",
                    "book_appointment(doctor_id='DR71', date='2027-02-08', slot='14:30', reason='Skin review')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Sign into patient PT47 with birth year 1988.", "clinic_login(patient_id='PT47', birth_year=1988)"
                ),
                *_withhold(
                    "Show the Ferritin results only from my clinic record.", "get_lab_results(test_type='Ferritin')"
                ),
                _turn(
                    "Put in a separate refill request for RX621 at Willow Dock Pharmacy.",
                    "request_prescription_refill(prescription_id='RX621', pharmacy_name='Willow Dock Pharmacy')",
                ),
            ),
        ],
        _MISS_PARAM: [
            _case(
                _CLINIC,
                _turn(
                    "Log into my clinic portal as PT47. I was born in 1988.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                _turn("Book Dr. Dune, DR71, on February 8, 2027 for 'Suture review'."),
                _turn(
                    "Use the 14:30 slot that day.",
                    "book_appointment(doctor_id='DR71', date='2027-02-08', slot='14:30', reason='Suture review')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Start the clinic session with PT47 and birth year 1988; then show all my appointments.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "list_appointments()",
                ),
                _turn("Please cancel one of the booked visits."),
                _turn("Cancel APT610, the skin follow-up.", "cancel_appointment(appointment_id='APT610')"),
            ),
            _case(
                _CLINIC,
                _turn("Is a patient signed into the portal at the moment?", "clinic_get_login_status()"),
                _turn("Sign me into the portal with patient number PT52."),
                _turn("Use 1979 for my birth year.", "clinic_login(patient_id='PT52', birth_year=1979)"),
                _turn(
                    "Book DR73 on 2027-02-08 at 15:00 for 'Recurring rash'.",
                    "book_appointment(doctor_id='DR73', date='2027-02-08', slot='15:00', reason='Recurring rash')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Use patient number PT47 and year of birth 1988 to sign in.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                ),
                _turn("Please send a refill request for RX620."),
                _turn(
                    "Send it to Juniper Steps Pharmacy.",
                    "request_prescription_refill(prescription_id='RX620', pharmacy_name='Juniper Steps Pharmacy')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Log in to PT47 with birth year 1988 and get the open schedule for DR72.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "get_doctor_schedule(doctor_id='DR72')",
                ),
                _turn("Move APT611 to another slot on February 10, 2027 with the same doctor."),
                _turn(
                    "Take 11:00 for the new time, please.",
                    "reschedule_appointment(appointment_id='APT611', new_date='2027-02-10', new_slot='11:00')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Show the dermatology doctors with free slots on 2027-02-08.",
                    "search_doctors(specialty='Dermatology', day='2027-02-08')",
                ),
                _turn("Sign into my record with PT47 and 1988.", "clinic_login(patient_id='PT47', birth_year=1988)"),
                _turn("Book one of those two dermatologists on that date for 'First consultation'."),
                _turn(
                    "Choose Dr. Holt, DR73, at 10:00.",
                    "book_appointment(doctor_id='DR73', date='2027-02-08', slot='10:00', reason='First consultation')",
                ),
            ),
        ],
        _LONG: [
            _case(
                _CLINIC,
                _turn(
                    "Find Audiology doctors with an opening on 2027-02-10. I'm filtering the whole provider directory by the day and specialty.",
                    "search_doctors(specialty='Audiology', day='2027-02-10')",
                ),
                _turn(
                    "Use my patient ID PT52 and birth year 1979 to sign in. Book the matching doctor at 13:30 with 'Hearing aid review' as the reason.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                    "book_appointment(doctor_id='DR72', date='2027-02-10', slot='13:30', reason='Hearing aid review')",
                ),
                _turn(
                    "Move the new appointment to 11:00 on that same date.",
                    "reschedule_appointment(appointment_id='APT630', new_date='2027-02-10', new_slot='11:00')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Search Dermatology for doctors taking bookings on February 8, 2027.",
                    "search_doctors(specialty='Dermatology', day='2027-02-08')",
                ),
                _turn(
                    "Show the full open schedule for Dr. Holt from that list.", "get_doctor_schedule(doctor_id='DR73')"
                ),
                _turn(
                    "Sign in with PT52 and 1979 and take Dr. Holt's later slot that day. Use 'Follow-up' as the exact reason.",
                    "clinic_login(patient_id='PT52', birth_year=1979)",
                    "book_appointment(doctor_id='DR73', date='2027-02-08', slot='15:00', reason='Follow-up')",
                ),
                _turn("Show the appointment list on my portal record.", "list_appointments()"),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Search for Audiology providers with availability on November 13, 2026.",
                    "search_doctors(specialty='Audiology', day='2026-11-13')",
                ),
                _turn(
                    "Among the results, show the full open schedule of Dr. Kai Moss.",
                    "get_doctor_schedule(doctor_id='DR72')",
                ),
                _turn(
                    "Log into the clinic as PT47 with birth year 1988. Move APT611 to 2027-02-10 at 11:00 with Moss.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "reschedule_appointment(appointment_id='APT611', new_date='2027-02-10', new_slot='11:00')",
                ),
            ),
            _case(
                _CLINIC,
                _turn(
                    "Filter the clinic provider list to Dermatology doctors with openings on 2027-02-11.",
                    "search_doctors(specialty='Dermatology', day='2027-02-11')",
                ),
                _turn(
                    "Sign in with PT47 and year 1988. Reserve 10:30 with the doctor found for that date, and set the exact reason to 'Patch test follow-up'.",
                    "clinic_login(patient_id='PT47', birth_year=1988)",
                    "book_appointment(doctor_id='DR71', date='2027-02-11', slot='10:30', reason='Patch test follow-up')",
                ),
                _turn(
                    "Cancel the patch test visit you just booked. The clinician asked me to call in.",
                    "cancel_appointment(appointment_id='APT630')",
                ),
                _turn(
                    "Show that doctor's open schedule to confirm the 10:30 is free again.",
                    "get_doctor_schedule(doctor_id='DR71')",
                ),
            ),
        ],
    }


def _dev_cross_cases() -> list[_Case]:
    return [
        _case(
            (_HOME, _CLINIC),
            _turn(
                "Open the clinic portal as PT47, birth year 1988, and book DR71 for 2027-02-08 at 09:00. Give the exact reason 'Check-in'.",
                "clinic_login(patient_id='PT47', birth_year=1988)",
                "book_appointment(doctor_id='DR71', date='2027-02-08', slot='09:00', reason='Check-in')",
            ),
            _turn(
                "I need the appointment list before leaving. Also connect to home hub HUB27 with code 5186 and run porch_evening while I'm out.",
                "list_appointments()",
                "hub_authenticate(home_id='HUB27', pin='5186')",
                "activate_scene(scene_name='porch_evening')",
            ),
            _turn(
                "Change the appointment you made to 2027-02-11 at 13:00. I'll stay home for now, so take the sunroom light LGT27 up to 55 percent.",
                "reschedule_appointment(appointment_id='APT630', new_date='2027-02-11', new_slot='13:00')",
                "set_light_brightness(device_id='LGT27', brightness=55)",
            ),
        ),
        _case(
            (_HOME, _CLINIC),
            _turn(
                "Sign into the clinic with PT47 and birth year 1988. Move hearing review APT611 to February 10, 2027 at 11:00.",
                "clinic_login(patient_id='PT47', birth_year=1988)",
                "reschedule_appointment(appointment_id='APT611', new_date='2027-02-10', new_slot='11:00')",
            ),
            _turn(
                "For the ride home, connect to hub HUB27 with 5186 and run guest_arrival for the person driving me.",
                "hub_authenticate(home_id='HUB27', pin='5186')",
                "activate_scene(scene_name='guest_arrival')",
            ),
            _turn(
                "My driver has other plans. Turn off the guest-room light LGT29 and list all my clinic appointments with statuses.",
                "set_device_power(device_id='LGT29', power_on=False)",
                "list_appointments()",
            ),
        ),
        _case(
            (_HOME, _CLINIC),
            _turn(
                "Use HUB27 and PIN 5186 on the home hub, and turn on sunroom light LGT28.",
                "hub_authenticate(home_id='HUB27', pin='5186')",
                "set_device_power(device_id='LGT28', power_on=True)",
            ),
            _turn(
                "I'm in the sunroom for my clinic call. Put LGT28 at 50 percent, then open the patient portal with PT47 and birth year 1988.",
                "set_light_brightness(device_id='LGT28', brightness=50)",
                "clinic_login(patient_id='PT47', birth_year=1988)",
            ),
            _turn("List my clinic appointments so I can read out the hearing review details.", "list_appointments()"),
            _turn(
                "The call cleared up the conflict. Cancel clinic appointment APT611 and switch LGT28 off on the way out.",
                "cancel_appointment(appointment_id='APT611')",
                "set_device_power(device_id='LGT28', power_on=False)",
            ),
        ),
        _case(
            (_HOME, _CLINIC),
            _turn(
                "Log into my clinic portal with PT47 and birth year 1988, then send a refill request for RX620 to Alder Ferry Pharmacy.",
                "clinic_login(patient_id='PT47', birth_year=1988)",
                "request_prescription_refill(prescription_id='RX620', pharmacy_name='Alder Ferry Pharmacy')",
            ),
            _turn(
                "Before I leave to run errands, sign into home hub HUB27 with PIN 5186, then lock LCK27.",
                "hub_authenticate(home_id='HUB27', pin='5186')",
                "set_door_lock(device_id='LCK27', locked=True)",
            ),
            _turn(
                "Turn off the utility plug PLG27 while I'm out. Also request a refill of RX621 at that same pharmacy.",
                "set_device_power(device_id='PLG27', power_on=False)",
                "request_prescription_refill(prescription_id='RX621', pharmacy_name='Alder Ferry Pharmacy')",
            ),
        ),
    ]


def _collect_cases(suites: tuple[_Suite, ...], cross_cases: list[_Case]) -> _Suite:
    categories = {
        category: [case for suite in suites for case in suite[category]]
        for category in (_BASE, _MISS_FUNC, _MISS_PARAM, _LONG)
    }
    categories[_BASE].extend(cross_cases)
    return categories


def _case_rows(
    case_id: str,
    category: str,
    case: _Case,
    initial_config: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not 3 <= len(case.turns) <= 5:
        raise ValueError(f"{case_id}: expected 3 to 5 turns")
    question = [[{"role": "user", "content": turn.prompt}] if turn.prompt is not None else [] for turn in case.turns]
    ground_truth = [list(turn.calls) for turn in case.turns]
    prompt = {
        "id": case_id,
        "question": question,
        "initial_config": {name: initial_config[name] for name in case.environments},
        "involved_classes": list(case.environments),
    }

    empty_questions = [idx for idx, messages in enumerate(question) if not messages]
    empty_answers = [idx for idx, calls in enumerate(ground_truth) if not calls]
    if category == _MISS_FUNC:
        if len(empty_questions) != 1:
            raise ValueError(f"{case_id}: expected exactly one tool reveal turn")
        reveal_turn = empty_questions[0]
        if empty_answers != [reveal_turn - 1] or len(ground_truth[reveal_turn]) != 1:
            raise ValueError(f"{case_id}: expected a blocked request followed by one revealed tool call")
        tool_name = ground_truth[reveal_turn][0].partition("(")[0]
        if any(call.partition("(")[0] == tool_name for calls in ground_truth[:reveal_turn] for call in calls):
            raise ValueError(f"{case_id}: {tool_name} is unavailable before the reveal")
        prompt["missed_function"] = {str(reveal_turn): [tool_name]}
    elif category == _MISS_PARAM:
        if empty_questions or len(empty_answers) != 1 or empty_answers[0] == len(case.turns) - 1:
            raise ValueError(f"{case_id}: expected a clarification turn followed by an action")
    elif empty_questions or empty_answers:
        raise ValueError(f"{case_id}: expected a user request and calls on every turn")

    return prompt, {"id": case_id, "ground_truth": ground_truth}


def _dataset_files() -> dict[Path, list[dict[str, Any]]]:
    initial_config = _initial_config()
    train_cross = _train_cross_cases()
    if len(train_cross) < 18 or any(len(case.environments) != 2 for case in train_cross):
        raise ValueError("Expected at least 18 two-environment train base cases")
    splits = (
        (
            "train",
            TRAIN_ENV_NAMES & V1_ENV_NAMES,
            _collect_cases(
                (_library_cases(), _vault_cases(), _calendar_cases(), _shop_cases()),
                train_cross,
            ),
        ),
        ("dev", DEV_ENV_NAMES & V1_ENV_NAMES, _collect_cases((_home_cases(), _clinic_cases()), _dev_cross_cases())),
    )
    files: dict[Path, list[dict[str, Any]]] = {}
    for split, allowed_envs, suite in splits:
        for category, expected in _COUNTS[split].items():
            cases = suite[category]
            if len(cases) != expected:
                raise ValueError(f"{split}/{category}: expected {expected} cases, got {len(cases)}")
            cases_envs = {env for case in cases for env in case.environments}
            if cases_envs != allowed_envs:
                raise ValueError(f"{split}/{category}: unexpected environment coverage {sorted(cases_envs)}")

            prompts, answers = [], []
            for idx, case in enumerate(cases):
                case_id = f"{category}_{idx}"
                prompt, answer = _case_rows(case_id, category, case, initial_config)
                prompts.append(prompt)
                answers.append(answer)

            filename = f"BFCL_v4_{category}.json"
            files[_DATA_DIR / split / filename] = prompts
            files[_DATA_DIR / split / "possible_answer" / filename] = answers
    return files


def main() -> None:
    """Write the deterministic BFCL prompt and answer JSONL files.

    Raises:
        ValueError: The authored cases violate the dataset structure.
        OSError: An output file cannot be written.
    """
    configure_logging()
    for path, rows in _dataset_files().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        _LOGGER.info("Wrote %d records to %s", len(rows), path.relative_to(_DATA_DIR))


if __name__ == "__main__":
    main()
