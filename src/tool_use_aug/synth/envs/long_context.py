"""V2 archive fixtures for the original six synthetic simulators."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

_LOCATIONS = ("Alder Quay", "Glass Market", "Cedar Junction", "Harbour Annex", "North Atrium")
_TOPICS = ("access ramps", "salt marshes", "heritage glazing", "water surveys", "boundary signs", "market awnings")
_SHELVES = ("Reference", "Field Studies", "Conservation", "Local History", "Materials")
_SUPPLIERS = ("Gannet Works", "Iris Packaging", "Bramble & Co", "Red Kite Foundry")
_SURVEY_START = date(2024, 1, 9)


def library_archive(count: int) -> dict[str, dict[str, Any]]:
    """Build catalog records with distinct editions and cataloguer notes.

    Args:
        count: Number of historical titles.

    Returns:
        Book records keyed by archive ID.
    """
    return {
        f"V2BK{i:04d}": {
            "title": f"{_LOCATIONS[i % len(_LOCATIONS)]} guide to {_TOPICS[i % len(_TOPICS)]}, edition {i // 6 + 1}",
            "author": ("Ari Mason", "Noor Kerr", "Emi Flores", "Rin Koch")[i % 4],
            "genre": _SHELVES[i % len(_SHELVES)],
            "copies_available": i % 4,
            "total_copies": 4,
            "catalogue_note": f"Survey copy {i:03d} from the community reference collection. "
            "Includes a foldout site map, a revised inventory of drawings and a short index by street name.",
            "edition_year": 1980 + i % 43,
        }
        for i in range(count)
    }


def calendar_archive(count: int, rooms: list[str]) -> dict[str, dict[str, Any]]:
    """Build historical scheduled events with rooms, guests and agendas.

    Args:
        count: Number of historical events.
        rooms: Rooms to rotate through.

    Returns:
        Calendar records keyed by archive ID.
    """
    return {
        f"V2EVT{i:04d}": {
            "title": f"{_LOCATIONS[i % len(_LOCATIONS)]} {_TOPICS[i % len(_TOPICS)]} review {i + 1}",
            "date": (_SURVEY_START + timedelta(days=i)).isoformat(),
            "start_hour": 8 + i % 8,
            "end_hour": 9 + i % 8,
            "room_name": rooms[i % len(rooms)] if rooms else "",
            "attendees": [f"field-team-{i % 7}@archive.example", f"room-host-{i % 5}@archive.example"],
            "reminder_minutes": 10 + 5 * (i % 5),
            "status": "scheduled",
            "agenda": f"File the signed worksheet {i:03d}, review outstanding inspections, "
            f"and confirm that the revised {_TOPICS[(i + 1) % len(_TOPICS)]} drawing reached the field crew.",
        }
        for i in range(count)
    }


def shop_archive(count: int) -> dict[str, dict[str, Any]]:
    """Build a surplus store inventory with suppliers and product notes.

    Args:
        count: Number of catalog items.

    Returns:
        Product records keyed by archive SKU.
    """
    kinds = ("lockable crates", "survey poles", "binder clips", "cotton labels", "insulated sleeves")
    return {
        f"V2SKU{i:04d}": {
            "name": f"Surplus {kinds[i % len(kinds)]}, lot {i + 1:03d}",
            "category": ("Packaging", "Survey", "Stationery")[i % 3],
            "price": round(9.5 + (i * 17 % 810) / 10, 2),
            "stock": 3 + i % 22,
            "supplier": _SUPPLIERS[i % len(_SUPPLIERS)],
            "product_note": f"Carton contains {2 + i % 12} units from the cancelled site order. "
            "Outer box may be marked with an older store code. Inner packs are checked and ready for dispatch.",
        }
        for i in range(count)
    }


def vault_archive(count: int) -> dict[str, Any]:
    """Build a register of individually filed historical field notes.

    Args:
        count: Number of archived note entries.

    Returns:
        A vault folder containing the register and nested source notes.
    """
    folders: dict[str, Any] = {}
    lines = []
    for i in range(count):
        name = _LOCATIONS[i % len(_LOCATIONS)]
        topic = _TOPICS[i % len(_TOPICS)]
        day = (_SURVEY_START + timedelta(days=i)).isoformat()
        note = f"observations-{i + 1:04d}.md"
        area = name.casefold().replace(" ", "-")
        text = (
            f"{day} | {name} | {topic.title()} | {area}/{note}\n"
            f"Walkover packet {i + 1:03d}. Photos filed in date order; "
            f"recheck {_TOPICS[(i + 2) % len(_TOPICS)]} when the revised access map arrives."
        )
        folders.setdefault(area, {"folders": {}, "notes": {}})["notes"][note] = {
            "content": text,
            "archived": False,
            "tags": ["survey", area],
        }
        lines.append(text)
    return {
        "folders": folders,
        "notes": {"survey-register.md": {"content": "\n\n".join(lines), "archived": False, "tags": ["index"]}},
    }


def home_archive(count: int) -> dict[str, dict[str, Any]]:
    """Build an inventory of commissioned utility-wing devices.

    Args:
        count: Number of utility devices.

    Returns:
        Device records keyed by archive identifier.
    """
    sites = ("filter bench", "meter cabinet", "air handler", "wash bay", "drying rack")
    return {
        f"V2SEN{i:04d}": {
            "room": "UtilityWing",
            "power": bool(i % 3),
            "kind": "plug",
            "label": f"{sites[i % len(sites)].title()} outlet {i // len(sites) + 1}",
            "circuit": f"Utility subpanel {(i % 6) + 1}, breaker {(i % 18) + 1}",
            "commissioned": (_SURVEY_START + timedelta(days=i)).isoformat(),
            "maintenance": f"Power draw last checked at {18 + i % 74} watts. "
            "Confirm the physical label against the service sheet before replacing the outlet module.",
            "schedule": ("Night cycle", "Occupied hours", "Manual only")[i % 3],
        }
        for i in range(count)
    }


def clinic_archive(count: int) -> dict[str, dict[str, Any]]:
    """Build fictional clinic directory entries with schedules and locations.

    Args:
        count: Number of directory entries.

    Returns:
        Provider records keyed by archive identifier.
    """
    specialties = ("Optometry", "Audiology", "Podiatry", "Allergology", "Physiotherapy")
    first_names = ("Adrian", "Eloise", "Pavel", "Ayana", "Leona", "Samir", "Talia", "Emmett")
    last_names = ("Rowe", "Javed", "Nash", "Yoon", "Lenz", "Morgan", "Kato", "Soto", "Cruz", "Doyle")
    return {
        f"V2DOC{i:04d}": {
            "name": f"Dr. {first_names[i % len(first_names)]} {last_names[i // len(first_names) % len(last_names)]}",
            "specialty": specialties[i % len(specialties)],
            "schedule": {(_SURVEY_START + timedelta(days=i)).isoformat(): ["08:30", "11:00", "13:30"]},
            "location": f"{_LOCATIONS[i % len(_LOCATIONS)]}, consulting suite {i % 12 + 1}",
            "directory_note": f"The {_LOCATIONS[i % len(_LOCATIONS)]} desk handles follow-up bookings, "
            "appointment letters and interpreter requests. New patient paperwork can be collected at reception.",
        }
        for i in range(count)
    }
