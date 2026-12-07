"""In-memory quality-control records for inert color-reference samples."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "users": {"technician": "ink-bench"},
    "samples": {
        "CARD301": {
            "label": "Amber dye reference",
            "phase": "stock",
            "quarantined": False,
            "release_code": "",
        }
    },
    "reagents": {"DYE01": {"label": "Color reference indicator", "status": "ready"}},
    "results": {},
    "archive": [],
    "next_sample_num": 302,
    "next_result_num": 501,
    "operator": None,
}


class BioBenchAPI:
    """Track simulated inert dye references and assay quality-control records."""

    def __init__(self) -> None:
        self._load_scenario({})

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.users: dict[str, str] = state["users"]
        self.samples: dict[str, dict[str, Any]] = state["samples"]
        self.reagents: dict[str, dict[str, Any]] = state["reagents"]
        self.results: dict[str, dict[str, Any]] = state["results"]
        self.archive: list[dict[str, Any]] = state["archive"]
        self.next_sample_num: int = state["next_sample_num"]
        self.next_result_num: int = state["next_result_num"]
        self.operator: str | None = state["operator"]
        if long_context:
            self.archive.extend(
                archive_record(
                    index, ("dye card", "control strip", "color chart"), "Verify the label against the QC register."
                )
                for index in range(state.get("rich_context_records", 65))
            )

    def _sample(self, sample_id: str) -> dict[str, Any] | None:
        return self.samples.get(sample_id) if self.operator is not None else None

    def bio_login(self, operator: str, passcode: str) -> dict[str, Any]:
        """Open a workbench session.

        Args:
            operator: Workbench operator name.
            passcode: Workbench passcode.

        Returns:
            Operator name or a structured error.
        """
        if not passcode or self.users.get(operator) != passcode:
            return {"error": "Workbench credentials were rejected."}
        self.operator = operator
        return {"operator": operator}

    def bio_list_samples(self, keyword: str = "") -> dict[str, Any]:
        """Find registered color-reference samples by label.

        Args:
            keyword: Case-insensitive label filter.

        Returns:
            Matching sample identifiers, phases, and hold statuses.
        """
        if self.operator is None:
            return {"error": "Sign in before searching the registry."}
        return {
            "samples": [
                {
                    "sample_id": key,
                    "label": sample["label"],
                    "phase": sample["phase"],
                    "quarantined": sample["quarantined"],
                }
                for key, sample in sorted(self.samples.items())
                if keyword.casefold() in sample["label"].casefold()
            ]
        }

    def bio_register_sample(self, label: str) -> dict[str, Any]:
        """Register a new inert color-reference sample.

        Args:
            label: Unique sample label.

        Returns:
            New sample identifier and label or a structured error.
        """
        if self.operator is None or not label.strip():
            return {"error": "An active session and a nonempty label are required."}
        if any(sample["label"].casefold() == label.casefold() for sample in self.samples.values()):
            return {"error": "This sample label is already registered."}
        key = self._add_sample(label, "stock")
        return {"sample_id": key, "label": label}

    def _add_sample(self, label: str, phase: str) -> str:
        key = f"CARD{self.next_sample_num}"
        while key in self.samples:
            self.next_sample_num += 1
            key = f"CARD{self.next_sample_num}"
        self.next_sample_num += 1
        self.samples[key] = {"label": label, "phase": phase, "quarantined": False, "release_code": ""}
        return key

    def bio_split_aliquot(self, sample_id: str, label: str) -> dict[str, Any]:
        """Create one child record from a cleared color reference.

        Args:
            sample_id: Stock sample identifier.
            label: Unique child label.

        Returns:
            New child identifier and parent reference or a structured error.
        """
        stock = self._sample(sample_id)
        if stock is None or stock["phase"] != "stock" or stock["quarantined"] or not label.strip():
            return {"error": "Choose cleared stock and specify a label for its child."}
        if any(sample["label"].casefold() == label.casefold() for sample in self.samples.values()):
            return {"error": "This child label is already registered."}
        child = self._add_sample(label, "aliquot")
        self.samples[child]["parent_id"] = sample_id
        return {"sample_id": child, "parent_id": sample_id, "label": label}

    def bio_check_reagent(self, reagent_id: str) -> dict[str, Any]:
        """Check a simulated indicator lot.

        Args:
            reagent_id: Registry identifier for the color indicator.

        Returns:
            Lot metadata and readiness status or a structured error.
        """
        if self.operator is None or reagent_id not in self.reagents:
            return {"error": "Sign in and provide a registered indicator lot."}
        return {"reagent_id": reagent_id, **self.reagents[reagent_id]}

    def bio_check_quarantine(self, sample_id: str) -> dict[str, Any]:
        """Check the administrative hold on a sample.

        Args:
            sample_id: Registry identifier for the sample.

        Returns:
            Hold status or a structured error.
        """
        sample = self._sample(sample_id)
        if sample is None:
            return {"error": "A session and registered sample are required."}
        return {"sample_id": sample_id, "quarantined": sample["quarantined"]}

    def bio_release_quarantine(self, sample_id: str, review_code: str) -> dict[str, Any]:
        """Record an authorized administrative release for an inert sample.

        Args:
            sample_id: Registry identifier for the sample.
            review_code: Clearance code supplied by the review desk.

        Returns:
            Updated hold status or a structured error.
        """
        sample = self._sample(sample_id)
        if sample is None or not sample["quarantined"] or not review_code or sample["release_code"] != review_code:
            return {"error": "An active hold and its matching review clearance are required."}
        sample["quarantined"] = False
        return {"sample_id": sample_id, "quarantined": False}

    def _transition(self, sample_id: str, required: str, phase: str) -> dict[str, Any]:
        sample = self._sample(sample_id)
        if sample is None or sample["quarantined"]:
            return {"error": "A signed-in operator and cleared sample are required."}
        if sample["phase"] != required:
            return {"error": f"The virtual workbench requires the {required} phase before {phase}."}
        sample["phase"] = phase
        return {"sample_id": sample_id, "phase": phase}

    def bio_centrifuge(self, sample_id: str) -> dict[str, Any]:
        """Record the separation stage on a virtual inert aliquot.

        Args:
            sample_id: Identifier of a cleared aliquot.

        Returns:
            The recorded phase or a structured error.
        """
        return self._transition(sample_id, "aliquot", "separated")

    def bio_incubate(self, sample_id: str) -> dict[str, Any]:
        """Record the readiness stage on a separated virtual color reference.

        Args:
            sample_id: Identifier of the separated record.

        Returns:
            The recorded phase or a structured error.
        """
        return self._transition(sample_id, "separated", "ready_for_readout")

    def bio_run_assay(self, sample_id: str, reagent_id: str) -> dict[str, Any]:
        """Create a simulated color-readout record.

        Args:
            sample_id: Identifier of a prepared color-reference record.
            reagent_id: Ready color-indicator lot.

        Returns:
            New QC result identifier and status or a structured error.
        """
        sample = self._sample(sample_id)
        reagent = self.reagents.get(reagent_id, {})
        if sample is None or sample["quarantined"] or sample["phase"] != "ready_for_readout":
            return {"error": "The cleared aliquot must be ready for readout before the assay."}
        if reagent.get("status") != "ready":
            return {"error": "Select a ready color-indicator lot."}
        key = f"QC{self.next_result_num}"
        while key in self.results:
            self.next_result_num += 1
            key = f"QC{self.next_result_num}"
        self.next_result_num += 1
        sample["phase"] = "assayed"
        row = {"result_id": key, "sample_id": sample_id, "reagent_id": reagent_id, "disposition": "pending"}
        self.results[key] = row
        return dict(row)

    def bio_log_qc(self, result_id: str, disposition: str) -> dict[str, Any]:
        """Record a QC review decision.

        Args:
            result_id: Pending result identifier.
            disposition: Accepted or review.

        Returns:
            Updated QC result or a structured error.
        """
        row = self.results.get(result_id)
        if self.operator is None or row is None or row["disposition"] != "pending":
            return {"error": "Sign in and select a pending QC result."}
        if disposition not in {"accepted", "review"}:
            return {"error": "Choose either accepted or review."}
        row["disposition"] = disposition
        return dict(row)

    def bio_audit(self, keyword: str = "") -> dict[str, Any]:
        """Read QC records and historical review notes.

        Args:
            keyword: Case-insensitive filter across record fields.

        Returns:
            Matching active results and historical records or a structured error.
        """
        if self.operator is None:
            return {"error": "Sign in before reading QC history."}
        records = [*self.results.values(), *self.archive]
        return {"records": deepcopy([record for record in records if keyword.casefold() in str(record).casefold()])}


_OPERATOR = ("string", "Workbench operator name.")
_PASS = ("string", "Workbench passcode.")
_SAMPLE = ("string", "Sample registry identifier.")
_LABEL = ("string", "Exact label for a color-reference sample.")
_LOT = ("string", "Color-indicator lot identifier.")
_KEYWORD = ("string", "Case-insensitive filter. Empty returns all records.")
_RESULT = ("string", "QC result identifier.")
_PHASE = {"sample_id": _SAMPLE, "phase": ("string", "Recorded phase in the virtual workbench.")}
_HOLD = {"sample_id": _SAMPLE, "quarantined": ("boolean", "Whether the sample has an administrative hold.")}
_QC = {"result_id": _RESULT, "sample_id": _SAMPLE, "reagent_id": _LOT, "disposition": ("string", "QC review status.")}

FUNC_DOCS = [
    tool_doc(
        "bio_login", "Open a workbench session.", {"operator": _OPERATOR, "passcode": _PASS}, {"operator": _OPERATOR}
    ),
    tool_doc(
        "bio_list_samples",
        "Search the color-reference registry.",
        {"keyword": _KEYWORD},
        {"samples": ("array", "Matches.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "bio_register_sample",
        "Register inert color-reference stock.",
        {"label": _LABEL},
        {"sample_id": _SAMPLE, "label": _LABEL},
    ),
    tool_doc(
        "bio_split_aliquot",
        "Register a uniquely labeled child of cleared stock.",
        {"sample_id": _SAMPLE, "label": _LABEL},
        {"sample_id": _SAMPLE, "parent_id": _SAMPLE, "label": _LABEL},
    ),
    tool_doc(
        "bio_check_reagent",
        "Check readiness of a virtual color-indicator lot.",
        {"reagent_id": _LOT},
        {"reagent_id": _LOT, "label": ("string", "Lot name."), "status": ("string", "Lot readiness.")},
    ),
    tool_doc("bio_check_quarantine", "Read the administrative sample hold.", {"sample_id": _SAMPLE}, _HOLD),
    tool_doc(
        "bio_release_quarantine",
        "Record an authorized hold release.",
        {"sample_id": _SAMPLE, "review_code": ("string", "Review clearance supplied by the desk.")},
        _HOLD,
    ),
    tool_doc(
        "bio_centrifuge",
        "Record separation of a cleared inert aliquot in the simulator.",
        {"sample_id": _SAMPLE},
        _PHASE,
    ),
    tool_doc("bio_incubate", "Mark a separated virtual reference ready for readout.", {"sample_id": _SAMPLE}, _PHASE),
    tool_doc(
        "bio_run_assay",
        "Create a simulated QC reading from a prepared reference and a ready lot.",
        {"sample_id": _SAMPLE, "reagent_id": _LOT},
        _QC,
    ),
    tool_doc(
        "bio_log_qc",
        "Record a disposition on a pending QC result.",
        {"result_id": _RESULT, "disposition": ("string", "Accepted or review, lowercase.")},
        _QC,
    ),
    tool_doc(
        "bio_audit",
        "Read historical review notes and active QC records.",
        {"keyword": _KEYWORD},
        {"records": ("array", "QC and archival entries.")},
        defaults={"keyword": ""},
    ),
]
