"""Fictional docket records, exhibit clearance, and filing receipts."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "attorneys": {"counsel": "marble-desk"},
    "matters": {
        "MAT301": {"title": "Gallery lease review", "owner": "counsel", "opened": "2034-04-04", "filing_days": 12}
    },
    "exhibits": {
        "EX301": {
            "matter_id": "MAT301",
            "title": "Lease exhibit",
            "source": "sealed-record",
            "tags": [],
            "privileged": True,
            "public_summary": "",
        }
    },
    "filings": {},
    "day": "2034-04-09",
    "next_exhibit_num": 302,
    "next_filing_num": 501,
    "archive": [],
    "counsel": None,
}


class LegalDocketAPI:
    """Manage access, public exhibit copies, and deadlines in a fictional docket."""

    def __init__(self) -> None:
        self._load_scenario({})

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.attorneys: dict[str, str] = state["attorneys"]
        self.matters: dict[str, dict[str, Any]] = state["matters"]
        self.exhibits: dict[str, dict[str, Any]] = state["exhibits"]
        self.filings: dict[str, dict[str, Any]] = state["filings"]
        self.day: str = state["day"]
        self.next_exhibit_num: int = state["next_exhibit_num"]
        self.next_filing_num: int = state["next_filing_num"]
        self.archive: list[dict[str, Any]] = state["archive"]
        self.counsel: str | None = state["counsel"]
        if long_context:
            self.archive.extend(
                archive_record(
                    index,
                    ("docket receipt", "public exhibit index", "deadline bulletin"),
                    "Reconcile the public docket and the receipt register.",
                )
                for index in range(state.get("rich_context_records", 65))
            )

    def _matter(self, matter_id: str) -> dict[str, Any] | None:
        row = self.matters.get(matter_id)
        return row if self.counsel is not None and row is not None and row["owner"] == self.counsel else None

    def _exhibit(self, exhibit_id: str) -> dict[str, Any] | None:
        row = self.exhibits.get(exhibit_id)
        return row if row is not None and self._matter(row["matter_id"]) is not None else None

    def _deadline(self, matter: dict[str, Any]) -> date:
        return date.fromisoformat(matter["opened"]) + timedelta(days=matter["filing_days"])

    def docket_login(self, attorney: str, passcode: str) -> dict[str, Any]:
        """Authenticate for the fictional filing desk.

        Args:
            attorney: Attorney account name.
            passcode: Desk passcode.

        Returns:
            Account name or a structured error.
        """
        if not passcode or self.attorneys.get(attorney) != passcode:
            return {"error": "Docket credentials were rejected."}
        self.counsel = attorney
        return {"attorney": attorney}

    def docket_search_matters(self, keyword: str = "") -> dict[str, Any]:
        """Search the signed-in attorney's matters.

        Args:
            keyword: Case-insensitive matter title filter.

        Returns:
            Matching matter identifiers and titles or a structured error.
        """
        if self.counsel is None:
            return {"error": "Sign in to the filing desk first."}
        return {
            "matters": [
                {"matter_id": key, "title": row["title"]}
                for key, row in sorted(self.matters.items())
                if row["owner"] == self.counsel and keyword.casefold() in row["title"].casefold()
            ]
        }

    def docket_get_matter(self, matter_id: str) -> dict[str, Any]:
        """Read an assigned matter.

        Args:
            matter_id: Matter identifier from search.

        Returns:
            Matter details or a structured error.
        """
        row = self._matter(matter_id)
        if row is None:
            return {"error": "Choose a matter assigned to the signed-in attorney."}
        return {"matter_id": matter_id, **row}

    def docket_upload_exhibit(self, matter_id: str, title: str, source: str, privileged: bool) -> dict[str, Any]:
        """Register a fictional exhibit reference.

        Args:
            matter_id: Matter receiving the exhibit.
            title: Exact exhibit title.
            source: Reference to a fictional source document.
            privileged: Whether the reference requires a cleared public summary.

        Returns:
            Exhibit identifier and title or a structured error.
        """
        if self._matter(matter_id) is None or not (title.strip() and source.strip()):
            return {"error": "Choose an assigned matter with a nonempty exhibit title and source."}
        key = f"EX{self.next_exhibit_num}"
        while key in self.exhibits:
            self.next_exhibit_num += 1
            key = f"EX{self.next_exhibit_num}"
        self.next_exhibit_num += 1
        self.exhibits[key] = {
            "matter_id": matter_id,
            "title": title,
            "source": source,
            "privileged": privileged,
            "public_summary": "",
            "tags": [],
        }
        return {"exhibit_id": key, "title": title, "privileged": privileged}

    def docket_tag_exhibit(self, exhibit_id: str, tag: str) -> dict[str, Any]:
        """Add a docket tag to an accessible exhibit.

        Args:
            exhibit_id: Exhibit identifier within an assigned matter.
            tag: Exact tag to add.

        Returns:
            Exhibit identifier and updated tags or a structured error.
        """
        row = self._exhibit(exhibit_id)
        if row is None or not tag.strip():
            return {"error": "Choose an accessible exhibit and a nonempty tag."}
        row["tags"] = sorted({*row["tags"], tag})
        return {"exhibit_id": exhibit_id, "tags": list(row["tags"])}

    def docket_list_exhibits(self, matter_id: str) -> dict[str, Any]:
        """List exhibit identifiers and titles for a matter.

        Args:
            matter_id: Matter identifier from search.

        Returns:
            Exhibit index or a structured error.
        """
        if self._matter(matter_id) is None:
            return {"error": "Choose a matter assigned to the signed-in attorney."}
        return {
            "exhibits": [
                {"exhibit_id": key, "title": row["title"], "tags": list(row["tags"])}
                for key, row in sorted(self.exhibits.items())
                if row["matter_id"] == matter_id
            ]
        }

    def docket_review_privilege(self, exhibit_id: str) -> dict[str, Any]:
        """Read whether the exhibit needs a cleared public summary.

        Args:
            exhibit_id: Exhibit identifier within an assigned matter.

        Returns:
            Privilege and clearance status or a structured error.
        """
        row = self._exhibit(exhibit_id)
        if row is None:
            return {"error": "Choose an exhibit from an assigned matter."}
        return {
            "exhibit_id": exhibit_id,
            "privileged": row["privileged"],
            "cleared": not row["privileged"] or bool(row["public_summary"]),
        }

    def docket_record_redaction(self, exhibit_id: str, public_summary: str) -> dict[str, Any]:
        """Record the approved public summary for a held exhibit.

        Args:
            exhibit_id: Privileged exhibit in an assigned matter.
            public_summary: Exact public wording already approved by the reviewer.

        Returns:
            Privilege and clearance status or a structured error.
        """
        row = self._exhibit(exhibit_id)
        if row is None or not row["privileged"] or not public_summary.strip():
            return {"error": "Provide approved public wording for an accessible privileged exhibit."}
        row["public_summary"] = public_summary
        return self.docket_review_privilege(exhibit_id)

    def docket_deadline(self, matter_id: str) -> dict[str, Any]:
        """Calculate the fictional docket's configured calendar-day deadline.

        Args:
            matter_id: Matter identifier from search.

        Returns:
            Deadline and whether it has elapsed in the fixture or a structured error.
        """
        row = self._matter(matter_id)
        if row is None:
            return {"error": "Choose a matter assigned to the signed-in attorney."}
        deadline = self._deadline(row)
        return {
            "matter_id": matter_id,
            "deadline": deadline.isoformat(),
            "elapsed": date.fromisoformat(self.day) > deadline,
        }

    def docket_file_brief(self, matter_id: str, exhibit_id: str, title: str) -> dict[str, Any]:
        """File a fictional brief with an eligible public exhibit.

        Args:
            matter_id: Matter receiving the filing.
            exhibit_id: Public or cleared exhibit belonging to that matter.
            title: Exact brief title.

        Returns:
            Filing receipt or a structured error.
        """
        matter, exhibit = self._matter(matter_id), self._exhibit(exhibit_id)
        if matter is None or exhibit is None or exhibit["matter_id"] != matter_id or not title.strip():
            return {"error": "A brief title and an exhibit in the same assigned matter are required."}
        if exhibit["privileged"] and not exhibit["public_summary"]:
            return {"error": "The privileged exhibit needs an approved public summary before filing."}
        if date.fromisoformat(self.day) > self._deadline(matter):
            return {"error": "The simulated filing deadline has elapsed."}
        if any(row["matter_id"] == matter_id and row["title"] == title for row in self.filings.values()):
            return {"error": "A brief with this title already exists for the matter."}
        key = f"FILE{self.next_filing_num}"
        while key in self.filings:
            self.next_filing_num += 1
            key = f"FILE{self.next_filing_num}"
        self.next_filing_num += 1
        row = {"filing_id": key, "matter_id": matter_id, "exhibit_id": exhibit_id, "title": title, "filed_on": self.day}
        self.filings[key] = row
        return dict(row)

    def docket_list_filings(self, matter_id: str) -> dict[str, Any]:
        """List receipts in an accessible matter.

        Args:
            matter_id: Matter identifier from search.

        Returns:
            Filing receipts or a structured error.
        """
        if self._matter(matter_id) is None:
            return {"error": "Choose a matter assigned to the signed-in attorney."}
        return {"filings": [dict(row) for row in self.filings.values() if row["matter_id"] == matter_id]}

    def docket_audit(self, keyword: str = "") -> dict[str, Any]:
        """Read accessible receipts and public historical entries.

        Args:
            keyword: Optional case-insensitive record filter.

        Returns:
            Matching public audit entries or a structured error.
        """
        if self.counsel is None:
            return {"error": "Sign in to the filing desk first."}
        receipts = [row for row in self.filings.values() if self._matter(row["matter_id"]) is not None]
        return {
            "records": deepcopy(
                [row for row in [*receipts, *self.archive] if keyword.casefold() in str(row).casefold()]
            )
        }


_ATTORNEY = ("string", "Attorney account name.")
_MATTER = ("string", "Matter identifier from search.")
_EXHIBIT = ("string", "Exhibit identifier within the matter.")
_TITLE = ("string", "Exact title.")
_FILTER = ("string", "Case-insensitive filter. Empty returns all records.")
_PRIVILEGED = ("boolean", "Whether the exhibit requires a cleared public summary.")
_CLEARANCE = {
    "exhibit_id": _EXHIBIT,
    "privileged": _PRIVILEGED,
    "cleared": ("boolean", "Whether the exhibit is cleared for filing."),
}
_BRIEF = {"matter_id": _MATTER, "exhibit_id": _EXHIBIT, "title": _TITLE}
_RECEIPT = {
    **_BRIEF,
    "filing_id": ("string", "Filed brief receipt identifier."),
    "filed_on": ("string", "Filing date in the scenario."),
}

FUNC_DOCS = [
    tool_doc(
        "docket_login",
        "Authenticate for the fictional filing desk.",
        {"attorney": _ATTORNEY, "passcode": ("string", "Desk passcode.")},
        {"attorney": _ATTORNEY},
    ),
    tool_doc(
        "docket_search_matters",
        "Search matters assigned to this attorney.",
        {"keyword": _FILTER},
        {"matters": ("array", "Matching matters.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "docket_get_matter",
        "Read an assigned matter's metadata.",
        {"matter_id": _MATTER},
        {
            "matter_id": _MATTER,
            "title": _TITLE,
            "opened": ("string", "Opening date."),
            "filing_days": ("integer", "Allowed calendar days in the scenario."),
        },
    ),
    tool_doc(
        "docket_upload_exhibit",
        "Register a fictional exhibit and classify access.",
        {
            "matter_id": _MATTER,
            "title": _TITLE,
            "source": ("string", "Source document reference."),
            "privileged": _PRIVILEGED,
        },
        {"exhibit_id": _EXHIBIT, "title": _TITLE, "privileged": _PRIVILEGED},
    ),
    tool_doc(
        "docket_tag_exhibit",
        "Add a tag to an accessible exhibit.",
        {"exhibit_id": _EXHIBIT, "tag": ("string", "Exact tag.")},
        {"exhibit_id": _EXHIBIT, "tags": ("array", "Updated tags.")},
    ),
    tool_doc(
        "docket_list_exhibits",
        "Read the exhibit index for a matter.",
        {"matter_id": _MATTER},
        {"exhibits": ("array", "Exhibit index.")},
    ),
    tool_doc(
        "docket_review_privilege",
        "Check whether an exhibit is cleared for filing.",
        {"exhibit_id": _EXHIBIT},
        _CLEARANCE,
    ),
    tool_doc(
        "docket_record_redaction",
        "Record approved public wording for a privileged exhibit.",
        {"exhibit_id": _EXHIBIT, "public_summary": ("string", "Exact wording authorized by the reviewer.")},
        _CLEARANCE,
    ),
    tool_doc(
        "docket_deadline",
        "Calculate the deadline specified in the fictional matter.",
        {"matter_id": _MATTER},
        {
            "matter_id": _MATTER,
            "deadline": ("string", "ISO deadline."),
            "elapsed": ("boolean", "Whether the deadline elapsed."),
        },
    ),
    tool_doc(
        "docket_file_brief", "File a brief with its cleared exhibit before the simulated deadline.", _BRIEF, _RECEIPT
    ),
    tool_doc(
        "docket_list_filings",
        "Read receipts for an assigned matter.",
        {"matter_id": _MATTER},
        {"filings": ("array", "Filing receipts.")},
    ),
    tool_doc(
        "docket_audit",
        "Read accessible receipts and public archival entries.",
        {"keyword": _FILTER},
        {"records": ("array", "Audit entries.")},
        defaults={"keyword": ""},
    ),
]
