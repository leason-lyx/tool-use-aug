"""Helpers for declaring BFCL tool schemas for held-out environments."""

from __future__ import annotations

from typing import Any


def tool_doc(
    name: str,
    description: str,
    parameters: dict[str, tuple[str, str]],
    response: dict[str, tuple[str, str]],
    *,
    defaults: dict[str, Any] | None = None,
    item_types: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Describe a simulator tool in BFCL's function-document format.

    Args:
        name: Public simulator method name.
        description: Operation and effects presented to the model.
        parameters: Parameter names mapped to BFCL types and descriptions.
        response: Returned fields mapped to BFCL types and descriptions.
        defaults: Optional parameter defaults.
        item_types: Element types for array parameters.

    Returns:
        The complete BFCL tool document.
    """
    optional = defaults or {}
    elements = item_types or {}
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "dict",
            "properties": {
                key: {
                    "type": kind,
                    "description": detail,
                    **({"default": optional[key]} if key in optional else {}),
                    **({"items": {"type": elements[key]}} if key in elements else {}),
                }
                for key, (kind, detail) in parameters.items()
            },
            "required": [key for key in parameters if key not in optional],
        },
        "response": {
            "type": "dict",
            "properties": {key: {"type": kind, "description": detail} for key, (kind, detail) in response.items()},
        },
    }
