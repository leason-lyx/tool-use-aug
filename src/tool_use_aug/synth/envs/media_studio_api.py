"""Project-local clips, render locks, and export records for a virtual studio."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "users": {"editor": "linen-cut"},
    "projects": {"STUDIO301": {"name": "Lobby reel", "lock_owner": None}},
    "assets": {
        "CLIP301": {
            "project_id": "STUDIO301",
            "name": "Room pan",
            "duration": 36,
            "kind": "video",
            "audio_target": None,
        }
    },
    "codecs": {"h264": ["video"], "wav": ["audio"], "preview": ["audio", "video"]},
    "jobs": {},
    "next_clip_num": 302,
    "next_render_num": 501,
    "archive": [],
    "editor": None,
}


class MediaStudioAPI:
    """Track edits and render jobs in a simulated post-production studio."""

    def __init__(self) -> None:
        self._load_scenario({})

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.users: dict[str, str] = state["users"]
        self.projects: dict[str, dict[str, Any]] = state["projects"]
        self.assets: dict[str, dict[str, Any]] = state["assets"]
        self.codecs: dict[str, list[str]] = state["codecs"]
        self.jobs: dict[str, dict[str, Any]] = state["jobs"]
        self.next_clip_num: int = state["next_clip_num"]
        self.next_render_num: int = state["next_render_num"]
        self.archive: list[dict[str, Any]] = state["archive"]
        self.editor: str | None = state["editor"]
        if long_context:
            self.archive.extend(
                archive_record(
                    index,
                    ("edit decision list", "export log", "sound review"),
                    "Confirm the cut and mix notes match the delivery log.",
                )
                for index in range(state.get("rich_context_records", 65))
            )

    def _project(self, project_id: str) -> dict[str, Any] | None:
        return self.projects.get(project_id) if self.editor is not None else None

    def studio_login(self, editor: str, passcode: str) -> dict[str, Any]:
        """Open an editor session.

        Args:
            editor: Editor account name.
            passcode: Studio passcode.

        Returns:
            Editor name or a structured error.
        """
        if not passcode or self.users.get(editor) != passcode:
            return {"error": "Studio credentials were rejected."}
        self.editor = editor
        return {"editor": editor}

    def studio_list_assets(self, project_id: str, keyword: str = "") -> dict[str, Any]:
        """Search clips in one project.

        Args:
            project_id: Studio project identifier.
            keyword: Optional case-insensitive clip name filter.

        Returns:
            Matching clip metadata or a structured error.
        """
        if self._project(project_id) is None:
            return {"error": "Sign in and select a known project."}
        return {
            "assets": [
                {"asset_id": key, **row}
                for key, row in sorted(self.assets.items())
                if row["project_id"] == project_id and keyword.casefold() in row["name"].casefold()
            ]
        }

    def studio_trim_clip(self, asset_id: str, start: int, end: int) -> dict[str, Any]:
        """Trim a clip in place at integer second offsets.

        Args:
            asset_id: Clip identifier from the project assets.
            start: Inclusive start offset in seconds.
            end: Exclusive end offset in seconds.

        Returns:
            Updated asset metadata or a structured error.
        """
        row = self.assets.get(asset_id)
        if self.editor is None or row is None or not 0 <= start < end <= row["duration"]:
            return {"error": "Sign in and provide a nonempty trim within the clip's duration."}
        row.update(duration=end - start, trim_start=start, trim_end=end)
        return {"asset_id": asset_id, **row}

    def studio_splice(self, first_id: str, second_id: str, name: str) -> dict[str, Any]:
        """Create a sequence from two clips in the same project.

        Args:
            first_id: Clip that plays first.
            second_id: Clip that plays second.
            name: Exact name for the new sequence.

        Returns:
            New asset identifier and sequence metadata or a structured error.
        """
        first, second = self.assets.get(first_id), self.assets.get(second_id)
        if self.editor is None or first is None or second is None or not name.strip():
            return {"error": "Sign in and provide two known clips and a sequence name."}
        if first["project_id"] != second["project_id"] or first["kind"] != second["kind"]:
            return {"error": "Use two clips with the same media kind and project."}
        key = f"CLIP{self.next_clip_num}"
        while key in self.assets:
            self.next_clip_num += 1
            key = f"CLIP{self.next_clip_num}"
        self.next_clip_num += 1
        row = {
            "project_id": first["project_id"],
            "name": name,
            "kind": first["kind"],
            "duration": first["duration"] + second["duration"],
            "audio_target": None,
            "sources": [first_id, second_id],
        }
        self.assets[key] = row
        return {"asset_id": key, **deepcopy(row)}

    def studio_normalize_audio(self, asset_id: str, target: int) -> dict[str, Any]:
        """Set the integrated loudness target for the clip's export.

        Args:
            asset_id: Clip or sequence identifier.
            target: Whole-number LUFS target from -30 through -8.

        Returns:
            Asset identifier with its target or a structured error.
        """
        row = self.assets.get(asset_id)
        if self.editor is None or row is None or not -30 <= target <= -8:
            return {"error": "Choose a project asset and a target from -30 to -8 LUFS."}
        row["audio_target"] = target
        return {"asset_id": asset_id, "audio_target": target}

    def studio_list_codecs(self, kind: str) -> dict[str, Any]:
        """List compatible export codecs for the given media kind.

        Args:
            kind: Audio or video, lowercase.

        Returns:
            Supported codec names or a structured error.
        """
        if self.editor is None or kind not in {"audio", "video"}:
            return {"error": "Sign in and choose audio or video."}
        return {"codecs": [codec for codec, kinds in sorted(self.codecs.items()) if kind in kinds]}

    def studio_check_render_lock(self, project_id: str) -> dict[str, Any]:
        """Read the project render lock and current owner.

        Args:
            project_id: Studio project identifier.

        Returns:
            Lock owner or a structured error.
        """
        row = self._project(project_id)
        if row is None:
            return {"error": "Sign in and select a known project."}
        return {"project_id": project_id, "lock_owner": row["lock_owner"]}

    def studio_acquire_render_lock(self, project_id: str) -> dict[str, Any]:
        """Acquire an unowned render lock for the signed-in editor.

        Args:
            project_id: Studio project identifier.

        Returns:
            Current lock owner or a structured error.
        """
        row = self._project(project_id)
        if row is None or row["lock_owner"] not in (None, self.editor):
            return {"error": "The project lock is not available to this editor."}
        row["lock_owner"] = self.editor
        return self.studio_check_render_lock(project_id)

    def studio_release_render_lock(self, project_id: str) -> dict[str, Any]:
        """Release a render lock owned by the signed-in editor.

        Args:
            project_id: Studio project identifier.

        Returns:
            Current lock owner or a structured error.
        """
        row = self._project(project_id)
        if row is None or row["lock_owner"] != self.editor:
            return {"error": "Only the current owner can release the project lock."}
        row["lock_owner"] = None
        return self.studio_check_render_lock(project_id)

    def studio_submit_render(self, project_id: str, asset_id: str, codec: str, output_name: str) -> dict[str, Any]:
        """Queue one export of an edited clip.

        Args:
            project_id: Studio project identifier.
            asset_id: Clip or sequence identifier from that project.
            codec: Export codec supported by the asset.
            output_name: Exact name for the export.

        Returns:
            New job identifier and status or a structured error.
        """
        project, asset = self._project(project_id), self.assets.get(asset_id)
        if project is None or project["lock_owner"] != self.editor:
            return {"error": "The signed-in editor must hold the project render lock."}
        if asset is None or asset["project_id"] != project_id or not output_name.strip():
            return {"error": "Choose an asset in this project and a nonempty export name."}
        if asset["kind"] not in self.codecs.get(codec, []) or asset["audio_target"] is None:
            return {"error": "Select a compatible codec and normalize the audio before export."}
        if any(job["project_id"] == project_id and job["output_name"] == output_name for job in self.jobs.values()):
            return {"error": "An export already uses this name within the project."}
        key = f"RENDER{self.next_render_num}"
        while key in self.jobs:
            self.next_render_num += 1
            key = f"RENDER{self.next_render_num}"
        self.next_render_num += 1
        row = {
            "job_id": key,
            "project_id": project_id,
            "asset_id": asset_id,
            "codec": codec,
            "output_name": output_name,
            "status": "queued",
        }
        self.jobs[key] = row
        return dict(row)

    def studio_render_status(self, job_id: str) -> dict[str, Any]:
        """Read a submitted render job.

        Args:
            job_id: Job identifier returned after submission.

        Returns:
            Render details or a structured error.
        """
        row = self.jobs.get(job_id)
        if self.editor is None or row is None:
            return {"error": "Sign in and select a known render job."}
        return dict(row)

    def studio_audit(self, keyword: str = "") -> dict[str, Any]:
        """Read render and historical edit records.

        Args:
            keyword: Optional case-insensitive record filter.

        Returns:
            Matching render and archival records or a structured error.
        """
        if self.editor is None:
            return {"error": "Open an editor session first."}
        records = [*self.jobs.values(), *self.archive]
        return {"records": deepcopy([entry for entry in records if keyword.casefold() in str(entry).casefold()])}


_EDITOR = ("string", "Editor account name.")
_PROJECT = ("string", "Studio project identifier.")
_ASSET = ("string", "Clip or sequence identifier.")
_TARGET = ("integer", "Whole-number loudness target, from -30 to -8 LUFS.")
_FILTER = ("string", "Case-insensitive filter. Empty returns all records.")
_JOB_ID = ("string", "Render job identifier.")
_LOCK = {"project_id": _PROJECT, "lock_owner": ("string", "Current owner or null.")}
_EXPORT = {
    "project_id": _PROJECT,
    "asset_id": _ASSET,
    "codec": ("string", "Output codec."),
    "output_name": ("string", "Exact name for the export."),
}
_JOB = {**_EXPORT, "job_id": _JOB_ID, "status": ("string", "Render lifecycle status.")}
_CLIP = {"asset_id": _ASSET, "duration": ("integer", "Clip duration in seconds."), "name": ("string", "Clip name.")}

FUNC_DOCS = [
    tool_doc(
        "studio_login",
        "Open an editor session.",
        {"editor": _EDITOR, "passcode": ("string", "Studio account passcode.")},
        {"editor": _EDITOR},
    ),
    tool_doc(
        "studio_list_assets",
        "Search clips within a project.",
        {"project_id": _PROJECT, "keyword": _FILTER},
        {"assets": ("array", "Matching clips.")},
        defaults={"keyword": ""},
    ),
    tool_doc(
        "studio_trim_clip",
        "Trim a clip in place at two offsets.",
        {
            "asset_id": _ASSET,
            "start": ("integer", "Inclusive start, in seconds."),
            "end": ("integer", "Exclusive end, in seconds."),
        },
        _CLIP,
    ),
    tool_doc(
        "studio_splice",
        "Join two clips with a common project and media kind.",
        {"first_id": _ASSET, "second_id": _ASSET, "name": ("string", "Exact sequence name.")},
        _CLIP,
    ),
    tool_doc(
        "studio_normalize_audio",
        "Set the audio loudness target.",
        {"asset_id": _ASSET, "target": _TARGET},
        {"asset_id": _ASSET, "audio_target": _TARGET},
    ),
    tool_doc(
        "studio_list_codecs",
        "Find codecs that support an audio or video asset.",
        {"kind": ("string", "Audio or video, lowercase.")},
        {"codecs": ("array", "Usable codecs.")},
    ),
    tool_doc("studio_check_render_lock", "Read the project render lock owner.", {"project_id": _PROJECT}, _LOCK),
    tool_doc(
        "studio_acquire_render_lock",
        "Acquire the render lock for the signed-in editor.",
        {"project_id": _PROJECT},
        _LOCK,
    ),
    tool_doc("studio_release_render_lock", "Release a render lock this editor owns.", {"project_id": _PROJECT}, _LOCK),
    tool_doc(
        "studio_submit_render",
        "Queue an export with a compatible codec, normalized audio, and a held render lock.",
        _EXPORT,
        _JOB,
    ),
    tool_doc("studio_render_status", "Read a submitted render job.", {"job_id": _JOB_ID}, _JOB),
    tool_doc(
        "studio_audit",
        "Read render and historical edit records.",
        {"keyword": _FILTER},
        {"records": ("array", "Audit entries.")},
        defaults={"keyword": ""},
    ),
]
