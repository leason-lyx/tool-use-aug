"""Deterministic fixture helpers for the V3 simulators."""

from copy import deepcopy
from datetime import date, timedelta
from typing import Any

_ARCHIVE_START = date(2025, 1, 6)
_SECTIONS = ("Atrium", "Concourse", "Annex", "North Gallery", "Courtyard", "East Wing")
_REVIEWERS = ("Avery Bell", "Inez Holt", "Nico Tran", "Rowan Pike", "Lea Wynn", "Samir Moss")


def load_state(defaults: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    """Isolate simulator state from its caller and the default fixture.

    Args:
        defaults: Default state of the simulator.
        scenario: Case-specific overrides.

    Returns:
        Independent copy of the combined state.
    """
    return deepcopy(defaults | scenario)


def archive_record(index: int, subjects: tuple[str, ...], action: str) -> dict[str, Any]:
    """Build an individually dated archive record with plausible review details.

    Args:
        index: Stable record number, starting at zero.
        subjects: Domain-specific record topics.
        action: Domain-specific review request.

    Returns:
        JSON-serializable archive record.
    """
    subject = subjects[index % len(subjects)]
    area = _SECTIONS[(index // len(subjects)) % len(_SECTIONS)]
    reviewer = _REVIEWERS[(index + index // len(subjects)) % len(_REVIEWERS)]
    return {
        "title": f"{area} {subject} / revision {index // len(_SECTIONS) + 1}",
        "date": (_ARCHIVE_START + timedelta(days=2 * index)).isoformat(),
        "reference": f"REG-{index + 841:04d}",
        "reviewer": reviewer,
        "note": f"{reviewer} reconciled the {subject} worksheet for {area}. {action} "
        f"The signed copy is filed under batch {index // 4 + 1:03d} with the corresponding inspection sheet.",
    }
