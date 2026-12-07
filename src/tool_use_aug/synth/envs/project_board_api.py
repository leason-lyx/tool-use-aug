"""Stateful project tracker for the held-out synthetic train split."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc

_ACCOUNT = ("string", "Workspace email.")
_PROJECT = ("string", "Project ID returned by the workspace project list.")
_ISSUE = ("string", "Issue ID returned by search or creation.")
_SPRINT = ("string", "Sprint name in the issue's project.")
_ISSUE_RESULT = {"issue": ("dict", "Issue record, including its ID and current fields.")}
_STATUS = ("string", "One of open, in_progress or resolved.")
DEFAULT_STATE: dict[str, Any] = {
    "accounts": {"mira@board.example": "paper-lantern", "ian@board.example": "evening-tide"},
    "projects": {"PRJ801": {"name": "Lantern Retrofit", "sprints": ["Survey", "Proof"]}},
    "issues": {
        "ISS801": {
            "project_id": "PRJ801",
            "title": "Inspect the ramp",
            "description": "Record the handrail dimensions.",
            "status": "open",
            "assignee": "",
            "sprint": "Survey",
            "comments": [],
            "archived": False,
        },
    },
    "next_issue_num": 802,
    "current_user": None,
}

FUNC_DOCS = [
    tool_doc(
        "board_login",
        "Sign in to the project workspace.",
        {"email": _ACCOUNT, "passcode": ("string", "Workspace passcode.")},
        {"email": _ACCOUNT},
    ),
    tool_doc(
        "board_list_projects",
        "List projects and their sprint names in the signed-in workspace.",
        {},
        {"projects": ("array", "Project records including their IDs and sprints.")},
    ),
    tool_doc(
        "board_search_issues",
        "Search active issues by project, title or description substring, and optional status.",
        {
            "project_id": _PROJECT,
            "keyword": ("string", "Case-insensitive title or description substring."),
            "status": ("string", "Status filter, or empty for all statuses."),
        },
        {"issues": ("array", "Matching active issue records.")},
        defaults={"project_id": "", "keyword": "", "status": ""},
    ),
    tool_doc(
        "board_get_issue",
        "Read a single issue, including archived issues and comments.",
        {"issue_id": _ISSUE},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_create_issue",
        "Create an open, unassigned issue in a project.",
        {
            "project_id": _PROJECT,
            "title": ("string", "Exact issue title."),
            "description": ("string", "Exact description for the issue."),
        },
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_update_issue",
        "Replace the description and set the status of an active issue.",
        {"issue_id": _ISSUE, "description": ("string", "Replacement description."), "status": _STATUS},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_assign_issue",
        "Assign an active issue to a workspace member.",
        {"issue_id": _ISSUE, "assignee": _ACCOUNT},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_comment_issue",
        "Append a comment to an active issue as the signed-in member.",
        {"issue_id": _ISSUE, "text": ("string", "Exact comment text.")},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_move_to_sprint",
        "Move an active issue to another sprint in its project.",
        {"issue_id": _ISSUE, "sprint": _SPRINT},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_list_sprint",
        "List the active issues in one sprint in a project.",
        {"project_id": _PROJECT, "sprint": _SPRINT},
        {"issues": ("array", "Active sprint issues.")},
    ),
    tool_doc(
        "board_archive_issue",
        "Archive a resolved issue and remove it from active search and sprint lists.",
        {"issue_id": _ISSUE},
        _ISSUE_RESULT,
    ),
    tool_doc(
        "board_list_members",
        "List email addresses of the workspace members.",
        {},
        {"members": ("array", "Workspace member email addresses.")},
    ),
]


class ProjectBoardAPI:
    """Manage issues, sprints, and member activity in a simulated workspace."""

    def __init__(self) -> None:
        self.accounts: dict[str, str] = {}
        self.projects: dict[str, dict[str, Any]] = {}
        self.issues: dict[str, dict[str, Any]] = {}
        self.next_issue_num: int = 1
        self.current_user: str | None = None

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        state = deepcopy(DEFAULT_STATE | scenario)
        self.accounts = state["accounts"]
        self.projects = state["projects"]
        self.issues = state["issues"]
        self.next_issue_num = state["next_issue_num"]
        self.current_user = state["current_user"]
        if long_context:
            project_id = "PRJLC"
            self.projects.setdefault(project_id, {"name": "Facilities Backlog", "sprints": ["Intake", "Review"]})
            areas = ("storefront glazing", "lobby ramp", "freight cage", "west canopy", "archive shelves")
            jobs = ("recheck measurements", "file inspection photos", "price replacement hardware", "draft handover")
            for idx in range(1, state.get("rich_context_records", 65) + 1):
                area = areas[idx % len(areas)]
                job = jobs[(idx // len(areas)) % len(jobs)]
                self.issues.setdefault(
                    f"ISSLC{idx:03d}",
                    {
                        "project_id": project_id,
                        "title": f"{area.title()} follow-up {idx:03d}",
                        "description": f"Facilities survey batch {idx // 5 + 1}. Please {job} for the {area}. "
                        "Attach the inspection sheet and confirm which work can be done outside opening hours.",
                        "status": ("open", "in_progress")[idx % 2],
                        "assignee": "",
                        "sprint": ("Intake", "Review")[idx % 2],
                        "archived": False,
                        "comments": [{"author": "intake@board.example", "text": "Survey packet received for review."}],
                    },
                )

    def _issue_result(self, issue_id: str) -> dict[str, Any]:
        return {"issue": {"issue_id": issue_id, **deepcopy(self.issues[issue_id])}}

    def _require_issue(self, issue_id: str, active: bool = True) -> dict[str, Any] | None:
        issue = self.issues.get(issue_id)
        if self.current_user is None or not issue or (active and issue["archived"]):
            return None
        return issue

    def board_login(self, email: str, passcode: str) -> dict[str, Any]:
        """Authenticate a workspace member.

        Args:
            email: Workspace member address.
            passcode: Exact workspace passcode.

        Returns:
            Signed-in email or an authentication error.
        """
        if email not in self.accounts or self.accounts[email] != passcode:
            return {"error": "Invalid workspace credentials."}
        self.current_user = email
        return {"email": email}

    def board_list_projects(self) -> dict[str, Any]:
        """List the workspace's projects and sprints.

        Returns:
            Project records with IDs or an authentication error.
        """
        if self.current_user is None:
            return {"error": "Workspace authentication required."}
        return {"projects": [{"project_id": key, **deepcopy(value)} for key, value in sorted(self.projects.items())]}

    def board_search_issues(self, project_id: str = "", keyword: str = "", status: str = "") -> dict[str, Any]:
        """Find active issues.

        Args:
            project_id: Restrict search to this project, if set.
            keyword: Case-insensitive substring in the title or description.
            status: Restrict search to this status, if set.

        Returns:
            Matching issue records or a validation or authentication error.
        """
        if self.current_user is None:
            return {"error": "Workspace authentication required."}
        if project_id and project_id not in self.projects:
            return {"error": "Unknown workspace project."}
        needle = keyword.casefold()
        return {
            "issues": [
                self._issue_result(key)["issue"]
                for key, issue in sorted(self.issues.items())
                if not issue["archived"]
                and (not project_id or issue["project_id"] == project_id)
                and (not status or issue["status"] == status)
                and (needle in issue["title"].casefold() or needle in issue["description"].casefold())
            ]
        }

    def board_get_issue(self, issue_id: str) -> dict[str, Any]:
        """Read one issue.

        Args:
            issue_id: Issue identifier.

        Returns:
            Issue with comments or an access error.
        """
        if self._require_issue(issue_id, active=False) is None:
            return {"error": "Issue unavailable in this session."}
        return self._issue_result(issue_id)

    def board_create_issue(self, project_id: str, title: str, description: str) -> dict[str, Any]:
        """Create a new active issue.

        Args:
            project_id: Destination project ID.
            title: Exact title.
            description: Initial issue description.

        Returns:
            The created issue or a validation or authentication error.
        """
        if self.current_user is None:
            return {"error": "Workspace authentication required."}
        if project_id not in self.projects or not title.strip():
            return {"error": "A known project and nonempty title are required."}
        issue_id = f"ISS{self.next_issue_num}"
        while issue_id in self.issues:
            self.next_issue_num += 1
            issue_id = f"ISS{self.next_issue_num}"
        self.next_issue_num += 1
        self.issues[issue_id] = {
            "project_id": project_id,
            "title": title,
            "description": description,
            "status": "open",
            "assignee": "",
            "sprint": "",
            "comments": [],
            "archived": False,
        }
        return self._issue_result(issue_id)

    def board_update_issue(self, issue_id: str, description: str, status: str) -> dict[str, Any]:
        """Replace an active issue's description and status.

        Args:
            issue_id: Issue identifier.
            description: Replacement description.
            status: Open, in_progress or resolved.

        Returns:
            The saved issue or a validation error.
        """
        issue = self._require_issue(issue_id)
        if issue is None or status not in {"open", "in_progress", "resolved"}:
            return {"error": "An accessible active issue and supported status are required."}
        issue.update(description=description, status=status)
        return self._issue_result(issue_id)

    def board_assign_issue(self, issue_id: str, assignee: str) -> dict[str, Any]:
        """Set the workspace member responsible for an issue.

        Args:
            issue_id: Active issue identifier.
            assignee: Member email address.

        Returns:
            The assigned issue or an access or membership error.
        """
        issue = self._require_issue(issue_id)
        if issue is None or assignee not in self.accounts:
            return {"error": "An accessible active issue and workspace assignee are required."}
        issue["assignee"] = assignee
        return self._issue_result(issue_id)

    def board_comment_issue(self, issue_id: str, text: str) -> dict[str, Any]:
        """Add a comment as the current workspace member.

        Args:
            issue_id: Active issue identifier.
            text: Exact comment body.

        Returns:
            The updated issue or an access or validation error.
        """
        issue = self._require_issue(issue_id)
        if issue is None or not text.strip():
            return {"error": "An accessible active issue and nonempty comment are required."}
        issue["comments"].append({"author": self.current_user, "text": text})
        return self._issue_result(issue_id)

    def board_move_to_sprint(self, issue_id: str, sprint: str) -> dict[str, Any]:
        """Move an active issue into a project sprint.

        Args:
            issue_id: Issue identifier.
            sprint: Existing sprint name in the issue's project.

        Returns:
            The updated issue or an access or validation error.
        """
        issue = self._require_issue(issue_id)
        if issue is None or sprint not in self.projects[issue["project_id"]]["sprints"]:
            return {"error": "Unknown sprint for this active issue."}
        issue["sprint"] = sprint
        return self._issue_result(issue_id)

    def board_list_sprint(self, project_id: str, sprint: str) -> dict[str, Any]:
        """List active issues in a named sprint.

        Args:
            project_id: Project identifier.
            sprint: Sprint name in the selected project.

        Returns:
            Sprint issues or an access or validation error.
        """
        project = self.projects.get(project_id)
        if self.current_user is None or project is None or sprint not in project["sprints"]:
            return {"error": "Unknown sprint in this workspace session."}
        return {
            "issues": [
                self._issue_result(key)["issue"]
                for key, issue in sorted(self.issues.items())
                if issue["project_id"] == project_id and issue["sprint"] == sprint and not issue["archived"]
            ]
        }

    def board_archive_issue(self, issue_id: str) -> dict[str, Any]:
        """Archive a resolved issue.

        Args:
            issue_id: Active resolved issue identifier.

        Returns:
            The archived issue or an access or status error.
        """
        issue = self._require_issue(issue_id)
        if issue is None or issue["status"] != "resolved":
            return {"error": "An accessible resolved issue is required."}
        issue["archived"] = True
        return self._issue_result(issue_id)

    def board_list_members(self) -> dict[str, Any]:
        """List workspace member email addresses.

        Returns:
            Member addresses or an authentication error.
        """
        if self.current_user is None:
            return {"error": "Workspace authentication required."}
        return {"members": sorted(self.accounts)}
