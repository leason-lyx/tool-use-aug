"""Held-out NoteVaultAPI environment for hierarchical folder/note navigation and editing."""

from __future__ import annotations

import difflib
from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import vault_archive

DEFAULT_STATE: dict[str, Any] = {
    "root_name": "vault",
    "folders": {
        "projects": {
            "notes": {
                "roadmap.md": {"content": "Q1: Core API\nQ2: Reliability", "tags": ["planning"], "archived": False},
            },
            "folders": {},
        },
        "inbox": {"notes": {}, "folders": {}},
    },
    "notes": {},
    "cwd": [],
}

_API_PREFIX = (
    "This tool belongs to NoteVaultAPI, a hierarchical knowledge vault with folders, "
    "notes, tags, full-text search, and note comparison. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "vault_current_path",
        "description": f"{_API_PREFIX}Return the current folder path inside the note vault.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {"path": {"type": "string", "description": "Current vault folder path."}},
        },
    },
    {
        "name": "vault_list_items",
        "description": f"{_API_PREFIX}List subfolders and notes directly inside the current vault folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "include_archived": {
                    "type": "boolean",
                    "description": "If True, include archived notes in the listing.",
                    "default": False,
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {
                "folders": {"type": "array", "description": "Subfolder names in current folder."},
                "notes": {"type": "array", "description": "Note names in current folder."},
            },
        },
    },
    {
        "name": "vault_enter_folder",
        "description": (
            f"{_API_PREFIX}Move one level into a direct subfolder or '..' for the parent folder. "
            "Multi-level paths are not allowed."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "folder_name": {
                    "type": "string",
                    "description": "Direct subfolder name in current folder, or '..' to move up one level.",
                },
            },
            "required": ["folder_name"],
        },
        "response": {
            "type": "dict",
            "properties": {"path": {"type": "string", "description": "Updated current folder path."}},
        },
    },
    {
        "name": "vault_create_folder",
        "description": f"{_API_PREFIX}Create a new subfolder inside the current vault folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "folder_name": {"type": "string", "description": "Name of the subfolder to create."},
            },
            "required": ["folder_name"],
        },
        "response": {
            "type": "dict",
            "properties": {"created": {"type": "string", "description": "Created folder name."}},
        },
    },
    {
        "name": "vault_create_note",
        "description": f"{_API_PREFIX}Create a new note in the current folder with optional content and tags.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Local filename for the new note."},
                "content": {"type": "string", "description": "Initial text content of the note.", "default": ""},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of tags to attach to the note.",
                    "default": [],
                },
            },
            "required": ["note_name"],
        },
        "response": {
            "type": "dict",
            "properties": {"created": {"type": "string", "description": "Created note name."}},
        },
    },
    {
        "name": "vault_read_note",
        "description": f"{_API_PREFIX}Read the content and tags of a note in the current folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Name of the note in the current folder."},
            },
            "required": ["note_name"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "content": {"type": "string", "description": "Full text content of the note."},
                "tags": {"type": "array", "description": "Attached tags."},
            },
        },
    },
    {
        "name": "vault_append_note",
        "description": f"{_API_PREFIX}Append a new line of text to an existing note in the current folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Name of the note in the current folder."},
                "text": {"type": "string", "description": "Text to append as a new line."},
            },
            "required": ["note_name", "text"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Update confirmation."}},
        },
    },
    {
        "name": "vault_search_note",
        "description": f"{_API_PREFIX}Find lines containing a keyword in a note within the current folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Name of the note in the current folder."},
                "keyword": {"type": "string", "description": "Substring to match in lines (case-insensitive)."},
            },
            "required": ["note_name", "keyword"],
        },
        "response": {
            "type": "dict",
            "properties": {"matching_lines": {"type": "array", "description": "Matching lines from the note."}},
        },
    },
    {
        "name": "vault_find_items",
        "description": f"{_API_PREFIX}Recursively list note and folder paths under the current folder matching a keyword.",
        "parameters": {
            "type": "dict",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Case-insensitive substring to match item names; empty lists everything.",
                    "default": "",
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"matches": {"type": "array", "description": "Relative paths under the current folder."}},
        },
    },
    {
        "name": "vault_move_note",
        "description": (
            f"{_API_PREFIX}Move a note from the current folder into a direct subfolder or '..' (parent folder)."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Name of the note in the current folder."},
                "target_folder": {
                    "type": "string",
                    "description": "Direct subfolder name in the current folder, or '..' for parent folder.",
                },
            },
            "required": ["note_name", "target_folder"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Move confirmation."}},
        },
    },
    {
        "name": "vault_tag_note",
        "description": f"{_API_PREFIX}Attach a tag to a note in the current folder.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_name": {"type": "string", "description": "Name of the note in the current folder."},
                "tag": {"type": "string", "description": "Tag label to add (e.g., 'reviewed')."},
            },
            "required": ["note_name", "tag"],
        },
        "response": {
            "type": "dict",
            "properties": {"tags": {"type": "array", "description": "Updated sorted list of tags."}},
        },
    },
    {
        "name": "vault_compare_notes",
        "description": f"{_API_PREFIX}Compare two notes in the current folder line by line.",
        "parameters": {
            "type": "dict",
            "properties": {
                "note_a": {"type": "string", "description": "First note name in the current folder."},
                "note_b": {"type": "string", "description": "Second note name in the current folder."},
            },
            "required": ["note_a", "note_b"],
        },
        "response": {
            "type": "dict",
            "properties": {"diff": {"type": "string", "description": "Line-by-line unified diff output."}},
        },
    },
]


class NoteVaultAPI:
    """Hierarchical note vault simulator compatible with BFCL multi-turn evaluation."""

    def __init__(self) -> None:
        self.root_name: str = "vault"
        self.tree: dict[str, Any] = {"folders": {}, "notes": {}}
        self.cwd: list[str] = []
        self._api_description = _API_PREFIX

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load folder/note hierarchy and optionally populate distractor archive folders."""
        defaults = deepcopy(DEFAULT_STATE)
        self.root_name = str(scenario.get("root_name", defaults["root_name"]))
        self.tree = {
            "folders": deepcopy(scenario.get("folders", defaults["folders"])),
            "notes": deepcopy(scenario.get("notes", defaults["notes"])),
        }
        self.cwd = list(scenario.get("cwd", defaults["cwd"]))
        if long_context and (count := scenario.get("rich_context_records", 0)):
            node = self.tree
            for segment in scenario.get("rich_archive_path", []):
                node = node["folders"][segment]
            node["folders"].setdefault("survey-archive", vault_archive(count))
        elif long_context:
            archive_notes: dict[str, Any] = {}
            for idx in range(1, 41):
                archive_notes[f"retro_log_{idx:03d}.md"] = {
                    "content": (f"Sprint {idx} archival checkpoint.\nStatus: sealed.\nReference code: ARC-{idx:04d}."),
                    "tags": ["archive", f"sprint_{idx % 4}"],
                    "archived": False,
                }
            self.tree["folders"].setdefault("historical_logs", {"folders": {}, "notes": archive_notes})

    def _current_node(self) -> dict[str, Any]:
        node = self.tree
        for segment in self.cwd:
            node = node["folders"][segment]
        return node

    def _parent_node(self) -> dict[str, Any] | None:
        if not self.cwd:
            return None
        node = self.tree
        for segment in self.cwd[:-1]:
            node = node["folders"][segment]
        return node

    def vault_current_path(self) -> dict[str, str]:
        """Return the current vault path."""
        parts = [self.root_name, *self.cwd]
        return {"path": "/" + "/".join(parts)}

    def vault_list_items(self, include_archived: bool = False) -> dict[str, list[str]]:
        """List direct subfolders and notes."""
        node = self._current_node()
        folders = sorted(node["folders"])
        notes = sorted(
            name for name, meta in node["notes"].items() if include_archived or not bool(meta.get("archived", False))
        )
        return {"folders": folders, "notes": notes}

    def vault_enter_folder(self, folder_name: str) -> dict[str, Any]:
        """Change directory one level down or up."""
        if "/" in folder_name or "\\" in folder_name:
            return {"error": "Only single-level folder names or '..' are allowed."}
        if folder_name == "..":
            if not self.cwd:
                return {"error": "Already at the vault root folder."}
            self.cwd.pop()
            return self.vault_current_path()
        node = self._current_node()
        if folder_name not in node["folders"]:
            return {"error": f"Subfolder '{folder_name}' does not exist in current folder."}
        self.cwd.append(folder_name)
        return self.vault_current_path()

    def vault_create_folder(self, folder_name: str) -> dict[str, Any]:
        """Create a subfolder in the current folder."""
        if not folder_name or "/" in folder_name or folder_name in (".", ".."):
            return {"error": f"Invalid folder name '{folder_name}'."}
        node = self._current_node()
        if folder_name in node["folders"]:
            return {"error": f"Subfolder '{folder_name}' already exists."}
        node["folders"][folder_name] = {"folders": {}, "notes": {}}
        return {"created": folder_name}

    def vault_create_note(self, note_name: str, content: str = "", tags: list[str] | None = None) -> dict[str, Any]:
        """Create a note in the current folder."""
        if not note_name or "/" in note_name:
            return {"error": f"Invalid note name '{note_name}'."}
        node = self._current_node()
        if note_name in node["notes"]:
            return {"error": f"Note '{note_name}' already exists."}
        normalized_tags = sorted(dict.fromkeys(tags or []))
        node["notes"][note_name] = {"content": content, "tags": normalized_tags, "archived": False}
        return {"created": note_name}

    def vault_read_note(self, note_name: str) -> dict[str, Any]:
        """Read a note in the current folder."""
        node = self._current_node()
        note = node["notes"].get(note_name)
        if note is None:
            return {"error": f"Note '{note_name}' not found in current folder."}
        return {"content": note["content"], "tags": list(note["tags"])}

    def vault_append_note(self, note_name: str, text: str) -> dict[str, Any]:
        """Append a line to an existing note."""
        node = self._current_node()
        note = node["notes"].get(note_name)
        if note is None:
            return {"error": f"Note '{note_name}' not found in current folder."}
        note["content"] = f"{note['content']}\n{text}" if note["content"] else text
        return {"status": f"Appended text to '{note_name}'."}

    def vault_search_note(self, note_name: str, keyword: str) -> dict[str, Any]:
        """Search lines inside a note."""
        node = self._current_node()
        note = node["notes"].get(note_name)
        if note is None:
            return {"error": f"Note '{note_name}' not found in current folder."}
        kw = keyword.lower()
        lines = [line for line in note["content"].splitlines() if kw in line.lower()]
        return {"matching_lines": lines}

    def vault_find_items(self, keyword: str = "") -> dict[str, list[str]]:
        """Recursively find subfolders and notes under the current folder."""
        kw = keyword.lower()
        matches: list[str] = []

        def walk(node: dict[str, Any], prefix: str) -> None:
            for folder_name in sorted(node["folders"]):
                rel = f"{prefix}/{folder_name}" if prefix else folder_name
                if not kw or kw in folder_name.lower():
                    matches.append(rel)
                walk(node["folders"][folder_name], rel)
            for note_name in sorted(node["notes"]):
                rel = f"{prefix}/{note_name}" if prefix else note_name
                if not kw or kw in note_name.lower():
                    matches.append(rel)

        walk(self._current_node(), "")
        return {"matches": matches}

    def vault_move_note(self, note_name: str, target_folder: str) -> dict[str, Any]:
        """Move a note into a direct subfolder or parent folder."""
        if "/" in note_name or "/" in target_folder:
            return {"error": "Only local note names and single-level target folders (or '..') are allowed."}
        node = self._current_node()
        if note_name not in node["notes"]:
            return {"error": f"Note '{note_name}' not found in current folder."}
        if target_folder == "..":
            destination = self._parent_node()
            if destination is None:
                return {"error": "Cannot move above the vault root folder."}
        else:
            destination = node["folders"].get(target_folder)
            if destination is None:
                return {"error": f"Target folder '{target_folder}' does not exist in current folder."}
        if note_name in destination["notes"]:
            return {"error": f"A note named '{note_name}' already exists in '{target_folder}'."}
        destination["notes"][note_name] = node["notes"].pop(note_name)
        return {"status": f"Moved '{note_name}' to '{target_folder}'."}

    def vault_tag_note(self, note_name: str, tag: str) -> dict[str, Any]:
        """Attach a tag to a note."""
        node = self._current_node()
        note = node["notes"].get(note_name)
        if note is None:
            return {"error": f"Note '{note_name}' not found in current folder."}
        clean = tag.strip()
        if not clean:
            return {"error": "Tag cannot be empty."}
        if clean not in note["tags"]:
            note["tags"] = sorted([*note["tags"], clean])
        return {"tags": list(note["tags"])}

    def vault_compare_notes(self, note_a: str, note_b: str) -> dict[str, Any]:
        """Compute unified line diff between two notes in the current folder."""
        node = self._current_node()
        first = node["notes"].get(note_a)
        second = node["notes"].get(note_b)
        if first is None:
            return {"error": f"Note '{note_a}' not found in current folder."}
        if second is None:
            return {"error": f"Note '{note_b}' not found in current folder."}
        diff_lines = list(
            difflib.unified_diff(
                first["content"].splitlines(),
                second["content"].splitlines(),
                fromfile=note_a,
                tofile=note_b,
                lineterm="",
            )
        )
        return {"diff": "\n".join(diff_lines)}
