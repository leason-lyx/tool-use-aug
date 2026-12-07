"""Held-out ClinicAPI environment reserved strictly for internal Dev/Validation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import clinic_archive

DEFAULT_STATE: dict[str, Any] = {
    "patients": {"PAT01": {"name": "Hannah Wu", "birth_year": 1994}},
    "doctors": {
        "DOC01": {
            "name": "Dr. Samuel Patel",
            "specialty": "Cardiology",
            "schedule": {"2026-07-02": ["09:00", "14:00"]},
        },
        "DOC02": {
            "name": "Dr. Claire Bennett",
            "specialty": "Dermatology",
            "schedule": {"2026-07-03": ["10:00", "15:30"]},
        },
    },
    "appointments": {},
    "lab_results": [
        {"patient_id": "PAT01", "test_type": "LipidPanel", "date": "2026-05-12", "summary": "LDL 98 mg/dL (normal)"}
    ],
    "prescriptions": {
        "RX101": {
            "patient_id": "PAT01",
            "medication": "Cetirizine 10mg",
            "refills_remaining": 2,
            "refill_requests": [],
        }
    },
    "next_appointment_num": 301,
    "current_patient": None,
}

_API_PREFIX = (
    "This tool belongs to ClinicAPI, a patient portal for doctor discovery, appointment "
    "booking/rescheduling/cancellation, lab result lookup, and prescription refills. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "clinic_login",
        "description": f"{_API_PREFIX}Authenticate a patient using patient ID and four-digit birth year.",
        "parameters": {
            "type": "dict",
            "properties": {
                "patient_id": {"type": "string", "description": "Patient ID (e.g., 'PAT01')."},
                "birth_year": {"type": "integer", "description": "Patient birth year (e.g., 1994)."},
            },
            "required": ["patient_id", "birth_year"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Whether login succeeded."},
                "patient_name": {"type": "string", "description": "Patient full name."},
            },
        },
    },
    {
        "name": "clinic_get_login_status",
        "description": f"{_API_PREFIX}Check whether a patient is currently signed in.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Authentication status."},
                "patient_id": {"type": "string", "description": "Active patient ID or null."},
            },
        },
    },
    {
        "name": "search_doctors",
        "description": f"{_API_PREFIX}Search clinic doctors by optional specialty and YYYY-MM-DD available date.",
        "parameters": {
            "type": "dict",
            "properties": {
                "specialty": {
                    "type": "string",
                    "description": "Case-insensitive medical specialty filter.",
                    "default": "",
                },
                "day": {
                    "type": "string",
                    "description": "Optional YYYY-MM-DD date requiring at least one free slot.",
                    "default": "",
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"doctors": {"type": "array", "description": "Matching doctor records."}},
        },
    },
    {
        "name": "get_doctor_schedule",
        "description": f"{_API_PREFIX}Return all open dates and time slots for a specific doctor ID.",
        "parameters": {
            "type": "dict",
            "properties": {
                "doctor_id": {"type": "string", "description": "Doctor identifier (e.g., 'DOC01')."},
            },
            "required": ["doctor_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"schedule": {"type": "dict", "description": "Mapping of date to available slots."}},
        },
    },
    {
        "name": "book_appointment",
        "description": f"{_API_PREFIX}Book an available doctor appointment slot for the signed-in patient.",
        "parameters": {
            "type": "dict",
            "properties": {
                "doctor_id": {"type": "string", "description": "Doctor ID."},
                "date": {"type": "string", "description": "Appointment date (YYYY-MM-DD)."},
                "slot": {"type": "string", "description": "Time slot string (e.g., '09:00')."},
                "reason": {"type": "string", "description": "Short reason for the visit."},
            },
            "required": ["doctor_id", "date", "slot", "reason"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "appointment_id": {"type": "string", "description": "Created appointment ID."},
                "status": {"type": "string", "description": "Booking confirmation."},
            },
        },
    },
    {
        "name": "list_appointments",
        "description": f"{_API_PREFIX}List all appointments belonging to the currently logged-in patient.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {"appointments": {"type": "array", "description": "Patient appointments."}},
        },
    },
    {
        "name": "reschedule_appointment",
        "description": f"{_API_PREFIX}Move an existing booked appointment to another open date and slot with the same doctor.",
        "parameters": {
            "type": "dict",
            "properties": {
                "appointment_id": {"type": "string", "description": "Appointment ID to reschedule."},
                "new_date": {"type": "string", "description": "New YYYY-MM-DD date."},
                "new_slot": {"type": "string", "description": "New available time slot string."},
            },
            "required": ["appointment_id", "new_date", "new_slot"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Reschedule confirmation."}},
        },
    },
    {
        "name": "cancel_appointment",
        "description": f"{_API_PREFIX}Cancel a booked appointment and return its time slot to the doctor's schedule.",
        "parameters": {
            "type": "dict",
            "properties": {
                "appointment_id": {"type": "string", "description": "Appointment ID to cancel."},
            },
            "required": ["appointment_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Cancellation confirmation."}},
        },
    },
    {
        "name": "get_lab_results",
        "description": f"{_API_PREFIX}Retrieve lab results for the authenticated patient, optionally filtered by test type.",
        "parameters": {
            "type": "dict",
            "properties": {
                "test_type": {
                    "type": "string",
                    "description": "Optional case-insensitive test type filter.",
                    "default": "",
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"results": {"type": "array", "description": "Matching lab records."}},
        },
    },
    {
        "name": "request_prescription_refill",
        "description": f"{_API_PREFIX}Submit a refill request for an active prescription to a chosen pharmacy.",
        "parameters": {
            "type": "dict",
            "properties": {
                "prescription_id": {"type": "string", "description": "Prescription ID (e.g., 'RX101')."},
                "pharmacy_name": {"type": "string", "description": "Destination pharmacy name."},
            },
            "required": ["prescription_id", "pharmacy_name"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "prescription_id": {"type": "string", "description": "Prescription ID."},
                "refills_remaining": {"type": "integer", "description": "Remaining refills after request."},
            },
        },
    },
]


class ClinicAPI:
    """Stateful patient portal simulator reserved for held-out Dev/Validation."""

    def __init__(self) -> None:
        self.patients: dict[str, dict[str, Any]] = {}
        self.doctors: dict[str, dict[str, Any]] = {}
        self.appointments: dict[str, dict[str, Any]] = {}
        self.lab_results: list[dict[str, Any]] = []
        self.prescriptions: dict[str, dict[str, Any]] = {}
        self.next_appointment_num: int = 301
        self.current_patient: str | None = None
        self._api_description = _API_PREFIX
        self._rich_directory = False

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load clinic state and optionally inject distractor specialist entries."""
        defaults = deepcopy(DEFAULT_STATE)
        self.patients = deepcopy(scenario.get("patients", defaults["patients"]))
        self.doctors = deepcopy(scenario.get("doctors", defaults["doctors"]))
        self.appointments = deepcopy(scenario.get("appointments", defaults["appointments"]))
        self.lab_results = deepcopy(scenario.get("lab_results", defaults["lab_results"]))
        self.prescriptions = deepcopy(scenario.get("prescriptions", defaults["prescriptions"]))
        self.next_appointment_num = int(scenario.get("next_appointment_num", defaults["next_appointment_num"]))
        self.current_patient = scenario.get("current_patient", defaults["current_patient"])
        self._rich_directory = long_context and bool(scenario.get("rich_context_records", 0))
        if self._rich_directory and (count := scenario.get("rich_context_records", 0)):
            self.doctors.update(clinic_archive(count))
        elif long_context:
            specialties = ("Podiatry", "Optometry", "Audiology", "Rheumatology", "Hematology")
            for idx in range(1, 36):
                doc_id = f"DOCLC{idx:03d}"
                if doc_id in self.doctors:
                    continue
                self.doctors[doc_id] = {
                    "name": f"Dr. Consulting Physician {idx}",
                    "specialty": specialties[idx % len(specialties)],
                    "schedule": {f"2026-11-{(idx % 25) + 1:02d}": ["11:00"]},
                }

    def clinic_login(self, patient_id: str, birth_year: int) -> dict[str, Any]:
        """Authenticate a patient."""
        patient = self.patients.get(patient_id)
        if patient is None or int(patient["birth_year"]) != int(birth_year):
            return {"error": "Invalid patient ID or birth year."}
        self.current_patient = patient_id
        return {"logged_in": True, "patient_name": patient["name"]}

    def clinic_get_login_status(self) -> dict[str, Any]:
        """Return clinic authentication status."""
        return {"logged_in": self.current_patient is not None, "patient_id": self.current_patient}

    def search_doctors(self, specialty: str = "", day: str = "") -> dict[str, Any]:
        """Search clinic doctors."""
        spec = specialty.strip().lower()
        found: list[dict[str, Any]] = []
        for doc_id in sorted(self.doctors):
            doc = self.doctors[doc_id]
            if spec and doc["specialty"].lower() != spec:
                continue
            if day and not doc["schedule"].get(day):
                continue
            entry = {"doctor_id": doc_id, "name": doc["name"], "specialty": doc["specialty"]}
            if self._rich_directory and "directory_note" in doc:
                entry.update(location=doc["location"], directory_note=doc["directory_note"])
            found.append(entry)
        return {"doctors": found}

    def get_doctor_schedule(self, doctor_id: str) -> dict[str, Any]:
        """Inspect open schedule slots for one doctor."""
        doc = self.doctors.get(doctor_id)
        if doc is None:
            return {"error": f"Doctor '{doctor_id}' not found."}
        return {"doctor_id": doctor_id, "name": doc["name"], "schedule": deepcopy(doc["schedule"])}

    def book_appointment(self, doctor_id: str, date: str, slot: str, reason: str) -> dict[str, Any]:
        """Book an appointment for the authenticated patient."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        doc = self.doctors.get(doctor_id)
        if doc is None:
            return {"error": f"Doctor '{doctor_id}' not found."}
        slots = doc["schedule"].get(date, [])
        if slot not in slots:
            return {"error": f"Slot '{slot}' on '{date}' is unavailable for '{doctor_id}'."}
        slots.remove(slot)
        appt_id = f"APT{self.next_appointment_num}"
        self.next_appointment_num += 1
        self.appointments[appt_id] = {
            "patient_id": self.current_patient,
            "doctor_id": doctor_id,
            "date": date,
            "slot": slot,
            "reason": reason,
            "status": "booked",
        }
        return {"appointment_id": appt_id, "status": "booked"}

    def list_appointments(self) -> dict[str, Any]:
        """List appointments for the authenticated patient."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        items = [
            {"appointment_id": appt_id, **meta}
            for appt_id, meta in sorted(self.appointments.items())
            if meta["patient_id"] == self.current_patient
        ]
        return {"appointments": items}

    def reschedule_appointment(self, appointment_id: str, new_date: str, new_slot: str) -> dict[str, Any]:
        """Move a booked appointment to another open slot with the same doctor."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        appt = self.appointments.get(appointment_id)
        if appt is None or appt["patient_id"] != self.current_patient or appt["status"] != "booked":
            return {"error": f"Booked appointment '{appointment_id}' not found."}
        doc = self.doctors[appt["doctor_id"]]
        new_slots = doc["schedule"].get(new_date, [])
        if new_slot not in new_slots:
            return {"error": f"Slot '{new_slot}' on '{new_date}' is unavailable."}
        old_slots = doc["schedule"].setdefault(appt["date"], [])
        old_slots.append(appt["slot"])
        old_slots.sort()
        new_slots.remove(new_slot)
        appt["date"] = new_date
        appt["slot"] = new_slot
        return {"status": f"Rescheduled '{appointment_id}' to {new_date} {new_slot}."}

    def cancel_appointment(self, appointment_id: str) -> dict[str, Any]:
        """Cancel a booked appointment."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        appt = self.appointments.get(appointment_id)
        if appt is None or appt["patient_id"] != self.current_patient:
            return {"error": f"Appointment '{appointment_id}' not found."}
        if appt["status"] != "booked":
            return {"error": f"Appointment '{appointment_id}' is already '{appt['status']}'."}
        doc = self.doctors[appt["doctor_id"]]
        old_slots = doc["schedule"].setdefault(appt["date"], [])
        old_slots.append(appt["slot"])
        old_slots.sort()
        appt["status"] = "cancelled"
        return {"status": f"Cancelled appointment '{appointment_id}'."}

    def get_lab_results(self, test_type: str = "") -> dict[str, Any]:
        """Return lab results for the authenticated patient."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        norm = test_type.strip().lower()
        items = [
            rec
            for rec in self.lab_results
            if rec["patient_id"] == self.current_patient and (not norm or rec["test_type"].lower() == norm)
        ]
        return {"results": items}

    def request_prescription_refill(self, prescription_id: str, pharmacy_name: str) -> dict[str, Any]:
        """Request a refill for an active prescription."""
        if self.current_patient is None:
            return {"error": "Patient authentication required."}
        rx = self.prescriptions.get(prescription_id)
        if rx is None or rx["patient_id"] != self.current_patient:
            return {"error": f"Prescription '{prescription_id}' not found."}
        if int(rx["refills_remaining"]) <= 0:
            return {"error": f"No refills remaining for '{prescription_id}'."}
        if not pharmacy_name.strip():
            return {"error": "Pharmacy name cannot be empty."}
        rx["refills_remaining"] -= 1
        rx["refill_requests"].append({"pharmacy_name": pharmacy_name.strip(), "status": "requested"})
        return {"prescription_id": prescription_id, "refills_remaining": rx["refills_remaining"]}
