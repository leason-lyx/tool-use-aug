"""Runtime registration and tool-doc export for held-out BFCL-compatible environments."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_type_hints

from tool_use_aug.logging import configure_logging


@dataclass(frozen=True)
class EnvSpec:
    """Metadata describing one held-out synthetic environment."""

    class_name: str
    module_path: str
    doc_filename: str
    split: Literal["train", "dev"]
    introduced_in: int = 1


_V3_EXPAND_SPECS = (
    EnvSpec("BioBenchAPI", "tool_use_aug.synth.envs.bio_bench_api", "bio_bench_api.json", "train", 3),
    EnvSpec("ShipDockAPI", "tool_use_aug.synth.envs.ship_dock_api", "ship_dock_api.json", "train", 3),
    EnvSpec("EnergyGridAPI", "tool_use_aug.synth.envs.energy_grid_api", "energy_grid_api.json", "train", 3),
    EnvSpec("MediaStudioAPI", "tool_use_aug.synth.envs.media_studio_api", "media_studio_api.json", "train", 3),
    EnvSpec("LegalDocketAPI", "tool_use_aug.synth.envs.legal_docket_api", "legal_docket_api.json", "train", 3),
)

ENV_SPECS: tuple[EnvSpec, ...] = (
    EnvSpec("LibraryAPI", "tool_use_aug.synth.envs.library_api", "library_api.json", "train"),
    EnvSpec("NoteVaultAPI", "tool_use_aug.synth.envs.note_vault_api", "note_vault_api.json", "train"),
    EnvSpec("CalendarAPI", "tool_use_aug.synth.envs.calendar_api", "calendar_api.json", "train"),
    EnvSpec("OrderHubAPI", "tool_use_aug.synth.envs.order_hub_api", "order_hub_api.json", "train"),
    EnvSpec("SmartHomeAPI", "tool_use_aug.synth.envs.smart_home_api", "smart_home_api.json", "dev"),
    EnvSpec("ClinicAPI", "tool_use_aug.synth.envs.clinic_api", "clinic_api.json", "dev"),
    EnvSpec("ProjectBoardAPI", "tool_use_aug.synth.envs.project_board_api", "project_board_api.json", "train", 2),
    EnvSpec("WarehouseAPI", "tool_use_aug.synth.envs.warehouse_api", "warehouse_api.json", "dev", 2),
    EnvSpec("RepoWorkspaceAPI", "tool_use_aug.synth.envs.repo_workspace_api", "repo_workspace_api.json", "train", 3),
    EnvSpec("LedgerCalcAPI", "tool_use_aug.synth.envs.ledger_calc_api", "ledger_calc_api.json", "train", 3),
    EnvSpec("TeamChatAPI", "tool_use_aug.synth.envs.team_chat_api", "team_chat_api.json", "train", 3),
    EnvSpec("ItineraryDeskAPI", "tool_use_aug.synth.envs.itinerary_desk_api", "itinerary_desk_api.json", "train", 3),
    EnvSpec("LabRigAPI", "tool_use_aug.synth.envs.lab_rig_api", "lab_rig_api.json", "train", 3),
    EnvSpec("IncidentDeskAPI", "tool_use_aug.synth.envs.incident_desk_api", "incident_desk_api.json", "train", 3),
    EnvSpec("ComputeGridAPI", "tool_use_aug.synth.envs.compute_grid_api", "compute_grid_api.json", "train", 3),
    EnvSpec("BoxOfficeAPI", "tool_use_aug.synth.envs.box_office_api", "box_office_api.json", "train", 3),
    EnvSpec("CampusLabAPI", "tool_use_aug.synth.envs.campus_lab_api", "campus_lab_api.json", "dev", 3),
    *_V3_EXPAND_SPECS,
)

ENV_SPEC_BY_NAME: dict[str, EnvSpec] = {spec.class_name: spec for spec in ENV_SPECS}
TRAIN_ENV_NAMES: frozenset[str] = frozenset(spec.class_name for spec in ENV_SPECS if spec.split == "train")
V3_EXPAND_ENV_NAMES: frozenset[str] = frozenset(spec.class_name for spec in _V3_EXPAND_SPECS)
V3_TRAIN_ENV_NAMES: frozenset[str] = TRAIN_ENV_NAMES - V3_EXPAND_ENV_NAMES
DEV_ENV_NAMES: frozenset[str] = frozenset(spec.class_name for spec in ENV_SPECS if spec.split == "dev")
V1_ENV_NAMES: frozenset[str] = frozenset(spec.class_name for spec in ENV_SPECS if spec.introduced_in == 1)
V2_ENV_NAMES: frozenset[str] = frozenset(spec.class_name for spec in ENV_SPECS if spec.introduced_in <= 2)
OFFICIAL_BFCL_ENV_NAMES: frozenset[str] = frozenset(
    {
        "GorillaFileSystem",
        "MathAPI",
        "MessageAPI",
        "TwitterAPI",
        "TicketAPI",
        "TradingBot",
        "TravelAPI",
        "VehicleControlAPI",
        "WebSearchAPI",
        "MemoryAPI_kv",
        "MemoryAPI_vector",
        "MemoryAPI_rec_sum",
    }
)


def register_custom_envs() -> None:
    """Register held-out synthetic environments in BFCL's global lookup tables.

    Raises:
        ValueError: An environment name is already mapped to a different simulator.
    """
    from bfcl_eval.constants import executable_backend_config

    for spec in ENV_SPECS:
        existing = executable_backend_config.CLASS_FILE_PATH_MAPPING.get(spec.class_name)
        if existing is not None and existing != spec.module_path:
            raise ValueError(f"Custom environment {spec.class_name} collides with {existing}")
    for spec in ENV_SPECS:
        executable_backend_config.CLASS_FILE_PATH_MAPPING[spec.class_name] = spec.module_path
        executable_backend_config.MULTI_TURN_FUNC_DOC_FILE_MAPPING[spec.class_name] = spec.doc_filename


def load_env_func_docs(class_name: str) -> list[dict[str, Any]]:
    """Load the BFCL-formatted tool schemas declared by a custom environment module.

    Args:
        class_name: Registered custom environment class name.

    Returns:
        List of BFCL function documentation dicts.

    Raises:
        KeyError: The environment name is not registered.
    """
    spec = ENV_SPEC_BY_NAME[class_name]
    module = importlib.import_module(spec.module_path)
    return list(module.FUNC_DOCS)


def verify_env_contracts() -> None:
    """Verify method uniqueness, denylist safety, and doc-to-signature consistency across all envs.

    Raises:
        ValueError: Any environment violates BFCL execution or schema contracts.
    """
    from bfcl_eval.constants import executable_backend_config

    official_docs = Path(executable_backend_config.__file__).resolve().parents[1] / "data" / "multi_turn_func_doc"
    official_methods = {
        json.loads(line)["name"]
        for path in official_docs.glob("*.json")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not official_methods:
        raise ValueError(f"No pinned official tool definitions found in {official_docs}")
    disallowed = {"kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"}
    schema_types: dict[object, str] = {
        str: "string",
        float: "float",
        int: "integer",
        bool: "boolean",
        list[str]: "array",
    }
    seen_methods: dict[str, str] = {}
    for spec in ENV_SPECS:
        if spec.class_name in OFFICIAL_BFCL_ENV_NAMES:
            raise ValueError(f"Custom env name collides with official BFCL env: {spec.class_name}")
        module = importlib.import_module(spec.module_path)
        cls = getattr(module, spec.class_name)
        instance = cls()
        public_methods = {
            name: method
            for name, method in inspect.getmembers(instance, predicate=inspect.ismethod)
            if not name.startswith("_")
        }
        docs = load_env_func_docs(spec.class_name)
        doc_by_name = {doc["name"]: doc for doc in docs}
        if len(doc_by_name) != len(docs) or set(doc_by_name) != set(public_methods):
            raise ValueError(
                f"{spec.class_name}: FUNC_DOCS mismatch; extra={set(doc_by_name) - set(public_methods)}, "
                f"missing={set(public_methods) - set(doc_by_name)}"
            )
        for name, method in public_methods.items():
            if spec.introduced_in >= 3 and name in official_methods:
                raise ValueError(f"{spec.class_name}.{name} collides with an official BFCL tool")
            if name in disallowed:
                raise ValueError(f"{spec.class_name}.{name} collides with BFCL eval denylist")
            if name in seen_methods:
                raise ValueError(f"Duplicate tool name '{name}' in {seen_methods[name]} and {spec.class_name}")
            seen_methods[name] = spec.class_name
            sig = inspect.signature(method)
            params = doc_by_name[name]["parameters"]
            props = set(params.get("properties", {}))
            required = set(params.get("required", []))
            sig_params = set(sig.parameters)
            sig_required = {
                pname for pname, param in sig.parameters.items() if param.default is inspect.Parameter.empty
            }
            if props != sig_params:
                raise ValueError(f"{spec.class_name}.{name}: schema properties {props} != signature {sig_params}")
            if required != sig_required:
                raise ValueError(f"{spec.class_name}.{name}: schema required {required} != signature {sig_required}")
            if spec.introduced_in >= 3:
                annotations = get_type_hints(method)
                for param_name, param in sig.parameters.items():
                    annotation = annotations.get(param_name)
                    prop = params["properties"][param_name]
                    if (
                        prop["type"] != schema_types.get(annotation)
                        or prop.get("default", inspect.Parameter.empty) != param.default
                        or (annotation == list[str] and prop.get("items") != {"type": "string"})
                    ):
                        raise ValueError(f"{spec.class_name}.{name}: schema does not match parameter {param_name}")


def export_func_docs(dataset_dir: Path, env_names: Sequence[str] | None = None) -> Path:
    """Write BFCL multi_turn_func_doc JSONL files for the requested custom environments.

    Args:
        dataset_dir: Root BFCL-formatted dataset directory.
        env_names: Optional subset of custom environment class names; defaults to all.

    Returns:
        Path to the created ``multi_turn_func_doc`` directory.
    """
    verify_env_contracts()
    doc_dir = dataset_dir / "multi_turn_func_doc"
    doc_dir.mkdir(parents=True, exist_ok=True)
    selected = list(env_names) if env_names is not None else [spec.class_name for spec in ENV_SPECS]
    for class_name in selected:
        spec = ENV_SPEC_BY_NAME[class_name]
        docs = load_env_func_docs(class_name)
        out_path = doc_dir / spec.doc_filename
        with out_path.open("w", encoding="utf-8") as stream:
            for doc in docs:
                stream.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return doc_dir


def main() -> None:
    """Verify environment contracts and optionally export BFCL multi_turn_func_doc files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, help="Dataset root directory to export multi_turn_func_doc into")
    parser.add_argument("--split", choices=("train", "dev", "all"), default="all", help="Which split's docs to export")
    args = parser.parse_args()
    configure_logging()
    verify_env_contracts()
    if args.export_dir is not None:
        if args.split == "train":
            selected: Sequence[str] | None = sorted(TRAIN_ENV_NAMES)
        elif args.split == "dev":
            selected = sorted(DEV_ENV_NAMES)
        else:
            selected = None
        export_func_docs(args.export_dir.resolve(), selected)


if __name__ == "__main__":
    main()
