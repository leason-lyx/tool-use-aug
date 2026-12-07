"""A virtual nested text workspace for held-out file workflows."""

from __future__ import annotations

import difflib
import json
from pathlib import PurePosixPath
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "cwd": "/",
    "directories": ["/", "/drafts", "/drafts/proofs"],
    "files": {"/drafts/proofs/notes.txt": "east ramp\nwest railing\n", "/drafts/proofs/plan.txt": "west railing\n"},
}


class RepoWorkspaceAPI:
    """Maintain a case-local tree and apply text operations within it."""

    def __init__(self) -> None:
        self.cwd: str = "/"
        self.directories: list[str] = []
        self.files: dict[str, str] = {}

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.cwd, self.directories, self.files = state["cwd"], state["directories"], state["files"]
        if long_context:
            if "/archive" not in self.directories:
                self.directories.append("/archive")
                self.directories.sort()
            records = []
            for idx in range(state.get("rich_context_records", 64)):
                entry = archive_record(
                    idx,
                    ("survey sketch", "fixture drawing", "access map", "handover proof"),
                    "Compare the index against the current folder listing before filing.",
                )
                path = f"/archive/worksheet-{idx + 1:04d}.txt"
                self.files.setdefault(path, entry["note"])
                records.append(json.dumps({"path": path, **entry}))
            self.files.setdefault("/archive/survey-register.txt", "\n".join(records))

    def _path(self, path: str) -> str | None:
        if not path or "\\" in path or "\x00" in path:
            return None
        parts = [] if path.startswith("/") else self.cwd.strip("/").split("/") if self.cwd != "/" else []
        for part in PurePosixPath(path).parts:
            if part in ("/", "//", "."):
                continue
            if part == "..":
                if not parts:
                    return None
                parts.pop()
            else:
                parts.append(part)
        return "/" + "/".join(parts)

    def repo_pwd(self) -> dict[str, Any]:
        """Return the current virtual directory.

        Returns:
            Result containing path, or a structured error.
        """
        return {"path": self.cwd}

    def repo_enter(self, path: str) -> dict[str, Any]:
        """Enter an existing directory, including '..' for its parent.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.directories:
            return {"error": f"No directory at {path!r} from {self.cwd}."}
        self.cwd = target
        return {"path": self.cwd}

    def repo_list(self, path: str = ".") -> dict[str, Any]:
        """List immediate child directories and files.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, directories, files, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.directories:
            return {"error": f"Unknown directory {path!r}."}
        return {
            "path": target,
            "directories": sorted(
                PurePosixPath(p).name
                for p in self.directories
                if p != target and str(PurePosixPath(p).parent) == target
            ),
            "files": sorted(PurePosixPath(p).name for p in self.files if str(PurePosixPath(p).parent) == target),
        }

    def repo_mkdir(self, path: str) -> dict[str, Any]:
        """Create a directory under an existing parent.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, or a structured error.
        """
        target = self._path(path)
        if target is None or target in self.directories or target in self.files:
            return {"error": "The new directory path is invalid or taken."}
        if str(PurePosixPath(target).parent) not in self.directories:
            return {"error": "Create the parent directory first."}
        self.directories.append(target)
        self.directories.sort()
        return {"path": target}

    def repo_read(self, path: str) -> dict[str, Any]:
        """Read a complete text file.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, text, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.files:
            return {"error": f"No text file at {path!r} from {self.cwd}."}
        return {"path": target, "text": self.files[target]}

    def repo_write(self, path: str, text: str) -> dict[str, Any]:
        """Write a text file, replacing its content if it exists.

        Args:
            path: Absolute workspace path or a path relative to the current directory.
            text: Exact text to save or send.

        Returns:
            Result containing path, characters, or a structured error.
        """
        target = self._path(path)
        if target is None or target in self.directories or str(PurePosixPath(target).parent) not in self.directories:
            return {"error": "A file path under an existing directory is required."}
        self.files[target] = text
        return {"path": target, "characters": len(text)}

    def repo_append(self, path: str, text: str) -> dict[str, Any]:
        """Append exact text to an existing workspace file.

        Args:
            path: Absolute workspace path or a path relative to the current directory.
            text: Exact text to save or send.

        Returns:
            Result containing path, characters, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.files:
            return {"error": "Append requires an existing text file."}
        self.files[target] += text
        return {"path": target, "characters": len(self.files[target])}

    def repo_grep(self, path: str, pattern: str) -> dict[str, Any]:
        """Return lines containing the case-insensitive literal pattern.

        Args:
            path: Absolute workspace path or a path relative to the current directory.
            pattern: Literal text to match without regard to case.

        Returns:
            Result containing path, matches, or a structured error.
        """
        result = self.repo_read(path)
        if "error" in result:
            return result
        needle = pattern.casefold()
        return {
            "path": result["path"],
            "matches": [line for line in result["text"].splitlines() if needle in line.casefold()],
        }

    def repo_diff(self, source: str, destination: str) -> dict[str, Any]:
        """Compare two text files as a unified line diff.

        Args:
            source: Path of the existing source file.
            destination: Path of the destination file.

        Returns:
            Result containing diff, or a structured error.
        """
        left, right = self.repo_read(source), self.repo_read(destination)
        if "error" in left or "error" in right:
            return {"error": "Both paths must refer to existing text files."}
        lines = difflib.unified_diff(
            left["text"].splitlines(),
            right["text"].splitlines(),
            fromfile=left["path"],
            tofile=right["path"],
            lineterm="",
        )
        return {"diff": "\n".join(lines)}

    def repo_sort(self, path: str) -> dict[str, Any]:
        """Sort the lines in an existing file, preserving its final newline.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, lines, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.files:
            return {"error": "Choose an existing text file to sort."}
        text = self.files[target]
        lines = sorted(text.splitlines())
        self.files[target] = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
        return {"path": target, "lines": len(lines)}

    def repo_count(self, path: str) -> dict[str, Any]:
        """Count lines and whitespace-delimited words in a text file.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, lines, words, or a structured error.
        """
        result = self.repo_read(path)
        if "error" in result:
            return result
        text = result["text"]
        return {"path": result["path"], "lines": len(text.splitlines()), "words": len(text.split())}

    def repo_copy(self, source: str, destination: str) -> dict[str, Any]:
        """Copy an existing file to a new file path without overwriting.

        Args:
            source: Path of the existing source file.
            destination: Path of the destination file.

        Returns:
            Result containing source, path, or a structured error.
        """
        left, right = self._path(source), self._path(destination)
        if left is None or left not in self.files:
            return {"error": "The source file does not exist."}
        if right is None or right in self.files or right in self.directories:
            return {"error": "The destination path is invalid or occupied."}
        if str(PurePosixPath(right).parent) not in self.directories:
            return {"error": "The destination directory does not exist."}
        self.files[right] = self.files[left]
        return {"source": left, "path": right}

    def repo_move(self, source: str, destination: str) -> dict[str, Any]:
        """Move an existing file to a new file path without overwriting.

        Args:
            source: Path of the existing source file.
            destination: Path of the destination file.

        Returns:
            Result containing source, path, or a structured error.
        """
        result = self.repo_copy(source, destination)
        if "error" not in result:
            del self.files[result["source"]]
        return result

    def repo_delete(self, path: str) -> dict[str, Any]:
        """Delete one existing text file from the virtual workspace.

        Args:
            path: Absolute workspace path or a path relative to the current directory.

        Returns:
            Result containing path, deleted, or a structured error.
        """
        target = self._path(path)
        if target is None or target not in self.files:
            return {"error": "Choose an existing text file to delete."}
        del self.files[target]
        return {"path": target, "deleted": True}


FUNC_DOCS = [
    tool_doc(
        "repo_pwd",
        "Return the current virtual directory.",
        {},
        {"path": ("string", "Resolved virtual file or directory path.")},
    ),
    tool_doc(
        "repo_enter",
        "Enter an existing directory, including '..' for its parent.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {"path": ("string", "Resolved virtual file or directory path.")},
    ),
    tool_doc(
        "repo_list",
        "List immediate child directories and files.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {
            "path": ("string", "Resolved virtual file or directory path."),
            "directories": ("array", "Directories."),
            "files": ("array", "Files."),
        },
        defaults={"path": "."},
    ),
    tool_doc(
        "repo_mkdir",
        "Create a directory under an existing parent.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {"path": ("string", "Resolved virtual file or directory path.")},
    ),
    tool_doc(
        "repo_read",
        "Read a complete text file.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {"path": ("string", "Resolved virtual file or directory path."), "text": ("string", "Exact saved text.")},
    ),
    tool_doc(
        "repo_write",
        "Write a text file, replacing its content if it exists.",
        {
            "path": ("string", "Absolute workspace path or a path relative to the current directory."),
            "text": ("string", "Exact text to save or send."),
        },
        {
            "path": ("string", "Resolved virtual file or directory path."),
            "characters": ("integer", "New file length in characters."),
        },
    ),
    tool_doc(
        "repo_append",
        "Append exact text to an existing workspace file.",
        {
            "path": ("string", "Absolute workspace path or a path relative to the current directory."),
            "text": ("string", "Exact text to save or send."),
        },
        {
            "path": ("string", "Resolved virtual file or directory path."),
            "characters": ("integer", "New file length in characters."),
        },
    ),
    tool_doc(
        "repo_grep",
        "Return lines containing the case-insensitive literal pattern.",
        {
            "path": ("string", "Absolute workspace path or a path relative to the current directory."),
            "pattern": ("string", "Literal text to match without regard to case."),
        },
        {
            "path": ("string", "Resolved virtual file or directory path."),
            "matches": ("array", "Matching text lines in source order."),
        },
    ),
    tool_doc(
        "repo_diff",
        "Compare two text files as a unified line diff.",
        {
            "source": ("string", "Path of the existing source file."),
            "destination": ("string", "Path of the destination file."),
        },
        {"diff": ("string", "Unified line diff.")},
    ),
    tool_doc(
        "repo_sort",
        "Sort the lines in an existing file, preserving its final newline.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {"path": ("string", "Resolved virtual file or directory path."), "lines": ("integer", "Lines.")},
    ),
    tool_doc(
        "repo_count",
        "Count lines and whitespace-delimited words in a text file.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {
            "path": ("string", "Resolved virtual file or directory path."),
            "lines": ("integer", "Lines."),
            "words": ("integer", "Words."),
        },
    ),
    tool_doc(
        "repo_copy",
        "Copy an existing file to a new file path without overwriting.",
        {
            "source": ("string", "Path of the existing source file."),
            "destination": ("string", "Path of the destination file."),
        },
        {"source": ("string", "Source."), "path": ("string", "Resolved virtual file or directory path.")},
    ),
    tool_doc(
        "repo_move",
        "Move an existing file to a new file path without overwriting.",
        {
            "source": ("string", "Path of the existing source file."),
            "destination": ("string", "Path of the destination file."),
        },
        {"source": ("string", "Source."), "path": ("string", "Resolved virtual file or directory path.")},
    ),
    tool_doc(
        "repo_delete",
        "Delete one existing text file from the virtual workspace.",
        {"path": ("string", "Absolute workspace path or a path relative to the current directory.")},
        {"path": ("string", "Resolved virtual file or directory path."), "deleted": ("boolean", "Deleted.")},
    ),
]
