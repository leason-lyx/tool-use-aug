"""A session-gated virtual team workspace."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_DEFAULT: dict[str, Any] = {
    "users": {
        "U301": {"name": "Sana Reed", "passcode": "cotton-33", "admin": True},
        "U302": {"name": "Rory Fox", "passcode": "paper-46", "admin": False},
    },
    "channels": {
        "CH301": {
            "name": "Proof desk",
            "description": "Proof routing.",
            "roles": {"U301": "owner"},
            "messages": [],
            "archived": False,
        }
    },
    "direct_messages": [],
    "current_user": None,
    "next_channel_num": 302,
    "next_message_num": 601,
}


class TeamChatAPI:
    """Manage channel membership, pinned notes, and direct correspondence."""

    def __init__(self) -> None:
        self.users: dict[str, dict[str, Any]] = {}
        self.channels: dict[str, dict[str, Any]] = {}
        self.direct_messages: list[dict[str, Any]] = []
        self.current_user: str | None = None
        self.next_channel_num: int = 1
        self.next_message_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.users, self.channels = state["users"], state["channels"]
        self.direct_messages, self.current_user = state["direct_messages"], state["current_user"]
        self.next_channel_num, self.next_message_num = state["next_channel_num"], state["next_message_num"]
        if long_context:
            for idx in range(state.get("rich_context_records", 74)):
                row = archive_record(
                    idx,
                    ("handover chat", "packing chat", "inspection chat", "access chat"),
                    "The routing note records which team owns the follow-up.",
                )
                self.channels.setdefault(
                    f"CHARCH{idx:04d}",
                    {
                        "name": row["title"],
                        "description": row["note"],
                        "roles": {},
                        "messages": [],
                        "archived": True,
                        "reference": row["reference"],
                        "date": row["date"],
                    },
                )

    def _role(self, channel_id: str) -> str:
        if self.current_user is None:
            return ""
        channel = self.channels.get(channel_id)
        return channel["roles"].get(self.current_user, "") if channel and not channel["archived"] else ""

    def _message(self, text: str) -> dict[str, Any]:
        item = {"message_id": f"MSG{self.next_message_num}", "author": self.current_user, "text": text, "pinned": False}
        self.next_message_num += 1
        return item

    def chat_login(self, user_id: str, passcode: str) -> dict[str, Any]:
        """Authenticate a team member.

        Args:
            user_id: Team member ID from the workspace directory.
            passcode: Exact simulator account passcode.

        Returns:
            Result containing user id, name, or a structured error.
        """
        user = self.users.get(user_id)
        if user is None or user["passcode"] != passcode:
            return {"error": "Invalid team credentials."}
        self.current_user = user_id
        return {"user_id": user_id, "name": user["name"]}

    def chat_logout(self) -> dict[str, Any]:
        """End the authenticated team session.

        Returns:
            Result containing logged out, or a structured error.
        """
        if self.current_user is None:
            return {"error": "There is no active team session."}
        self.current_user = None
        return {"logged_out": True}

    def chat_find_user(self, name: str) -> dict[str, Any]:
        """Find team members whose display names contain the given substring.

        Args:
            name: Exact name for the record or name substring when searching.

        Returns:
            Result containing users, or a structured error.
        """
        if self.current_user is None:
            return {"error": "Team login required to search membership."}
        return {
            "users": [
                {"user_id": key, "name": user["name"]}
                for key, user in sorted(self.users.items())
                if name.casefold() in user["name"].casefold()
            ]
        }

    def chat_list_channels(self, include_archived: bool = False) -> dict[str, Any]:
        """List channel names and descriptions, optionally including archived channels.

        Args:
            include_archived: Whether to include archived records.

        Returns:
            Result containing channels, or a structured error.
        """
        if self.current_user is None:
            return {"error": "Team login required to list channels."}
        return {
            "channels": [
                {"channel_id": key, **{k: v for k, v in channel.items() if k not in {"messages", "roles"}}}
                for key, channel in sorted(self.channels.items())
                if include_archived or not channel["archived"]
            ]
        }

    def chat_create_channel(self, name: str, description: str) -> dict[str, Any]:
        """Create a channel and make the current user its owner.

        Args:
            name: Exact name for the record or name substring when searching.
            description: Exact description text.

        Returns:
            Result containing channel id, name, or a structured error.
        """
        if self.current_user is None or not name.strip():
            return {"error": "Log in and supply a nonempty channel name."}
        if any(name.casefold() == c["name"].casefold() and not c["archived"] for c in self.channels.values()):
            return {"error": "An active channel already uses that name."}
        key = f"CH{self.next_channel_num}"
        while key in self.channels:
            self.next_channel_num += 1
            key = f"CH{self.next_channel_num}"
        self.next_channel_num += 1
        self.channels[key] = {
            "name": name,
            "description": description,
            "roles": {self.current_user: "owner"},
            "messages": [],
            "archived": False,
        }
        return {"channel_id": key, "name": name}

    def chat_join_channel(self, channel_id: str) -> dict[str, Any]:
        """Enroll the signed-in user in an active channel.

        Args:
            channel_id: Channel ID from the channel list or creation.

        Returns:
            Result containing channel id, role, or a structured error.
        """
        channel = self.channels.get(channel_id)
        if self.current_user is None or not channel or channel["archived"]:
            return {"error": "An active channel and signed-in team member are required."}
        role = channel["roles"].setdefault(self.current_user, "member")
        return {"channel_id": channel_id, "role": role}

    def chat_read_channel(self, channel_id: str) -> dict[str, Any]:
        """Read messages and member roles in an active channel you joined.

        Args:
            channel_id: Channel ID from the channel list or creation.

        Returns:
            Result containing channel id, messages, roles, or a structured error.
        """
        if not self._role(channel_id):
            return {"error": "Join the active channel before reading its messages."}
        return {"channel_id": channel_id, **deepcopy(self.channels[channel_id])}

    def chat_post_message(self, channel_id: str, text: str) -> dict[str, Any]:
        """Post exact text in an active channel you joined.

        Args:
            channel_id: Channel ID from the channel list or creation.
            text: Exact text to save or send.

        Returns:
            Result containing channel id, message id, text, or a structured error.
        """
        if not self._role(channel_id) or not text.strip():
            return {"error": "Join the active channel and supply a nonempty message first."}
        message = self._message(text)
        self.channels[channel_id]["messages"].append(message)
        return {"channel_id": channel_id, **message}

    def chat_edit_message(self, channel_id: str, message_id: str, text: str) -> dict[str, Any]:
        """Replace a message written by the signed-in member.

        Args:
            channel_id: Channel ID from the channel list or creation.
            message_id: Message ID from the channel history.
            text: Exact text to save or send.

        Returns:
            Result containing channel id, message id, text, or a structured error.
        """
        if not self._role(channel_id) or not text.strip():
            return {"error": "An active membership and nonempty replacement text are required."}
        for message in self.channels[channel_id]["messages"]:
            if message["message_id"] == message_id and message["author"] == self.current_user:
                message["text"] = text
                return {"channel_id": channel_id, **message}
        return {"error": "The message is unavailable or belongs to a different author."}

    def chat_pin_message(self, channel_id: str, message_id: str) -> dict[str, Any]:
        """Pin a channel message as the owner or moderator.

        Args:
            channel_id: Channel ID from the channel list or creation.
            message_id: Message ID from the channel history.

        Returns:
            Result containing channel id, message id, pinned, or a structured error.
        """
        if self._role(channel_id) not in {"owner", "moderator"}:
            return {"error": "Only the owner or moderator of an active channel can pin a message."}
        for message in self.channels[channel_id]["messages"]:
            if message["message_id"] == message_id:
                message["pinned"] = True
                return {"channel_id": channel_id, **message}
        return {"error": "Unknown message in this channel."}

    def chat_send_direct(self, user_id: str, text: str) -> dict[str, Any]:
        """Send exact text to another team member.

        Args:
            user_id: Team member ID from the workspace directory.
            text: Exact text to save or send.

        Returns:
            Result containing message id, recipient, text, or a structured error.
        """
        if self.current_user is None or user_id not in self.users or user_id == self.current_user or not text.strip():
            return {"error": "A signed-in sender, distinct existing recipient and nonempty text are required."}
        message = {**self._message(text), "recipient": user_id}
        self.direct_messages.append(message)
        return message.copy()

    def chat_set_role(self, channel_id: str, user_id: str, role: str) -> dict[str, Any]:
        """Set an existing member's role as the channel owner.

        Args:
            channel_id: Channel ID from the channel list or creation.
            user_id: Team member ID from the workspace directory.
            role: New role, either member or moderator.

        Returns:
            Result containing channel id, user id, role, or a structured error.
        """
        if self._role(channel_id) != "owner" or role not in {"member", "moderator"}:
            return {"error": "Only the owner can set a member or moderator role."}
        roles = self.channels[channel_id]["roles"]
        if user_id not in roles or roles[user_id] == "owner":
            return {"error": "Choose a non-owner who has joined this channel."}
        roles[user_id] = role
        return {"channel_id": channel_id, "user_id": user_id, "role": role}

    def chat_archive_channel(self, channel_id: str) -> dict[str, Any]:
        """Archive an active channel as its owner.

        Args:
            channel_id: Channel ID from the channel list or creation.

        Returns:
            Result containing channel id, archived, or a structured error.
        """
        if self._role(channel_id) != "owner":
            return {"error": "Only the owner of an active channel can archive it."}
        self.channels[channel_id]["archived"] = True
        return {"channel_id": channel_id, "archived": True}


FUNC_DOCS = [
    tool_doc(
        "chat_login",
        "Authenticate a team member.",
        {
            "user_id": ("string", "Team member ID from the workspace directory."),
            "passcode": ("string", "Exact simulator account passcode."),
        },
        {"user_id": ("string", "User id."), "name": ("string", "Display name.")},
    ),
    tool_doc("chat_logout", "End the authenticated team session.", {}, {"logged_out": ("boolean", "Logged out.")}),
    tool_doc(
        "chat_find_user",
        "Find team members whose display names contain the given substring.",
        {"name": ("string", "Exact name for the record or name substring when searching.")},
        {"users": ("array", "Users.")},
    ),
    tool_doc(
        "chat_list_channels",
        "List channel names and descriptions, optionally including archived channels.",
        {"include_archived": ("boolean", "Whether to include archived records.")},
        {"channels": ("array", "Channels.")},
        defaults={"include_archived": False},
    ),
    tool_doc(
        "chat_create_channel",
        "Create a channel and make the current user its owner.",
        {
            "name": ("string", "Exact name for the record or name substring when searching."),
            "description": ("string", "Exact description text."),
        },
        {"channel_id": ("string", "Channel id."), "name": ("string", "Display name.")},
    ),
    tool_doc(
        "chat_join_channel",
        "Enroll the signed-in user in an active channel.",
        {"channel_id": ("string", "Channel ID from the channel list or creation.")},
        {"channel_id": ("string", "Channel id."), "role": ("string", "Role.")},
    ),
    tool_doc(
        "chat_read_channel",
        "Read messages and member roles in an active channel you joined.",
        {"channel_id": ("string", "Channel ID from the channel list or creation.")},
        {"channel_id": ("string", "Channel id."), "messages": ("array", "Messages."), "roles": ("dict", "Roles.")},
    ),
    tool_doc(
        "chat_post_message",
        "Post exact text in an active channel you joined.",
        {
            "channel_id": ("string", "Channel ID from the channel list or creation."),
            "text": ("string", "Exact text to save or send."),
        },
        {
            "channel_id": ("string", "Channel id."),
            "message_id": ("string", "Message id."),
            "text": ("string", "Exact saved text."),
        },
    ),
    tool_doc(
        "chat_edit_message",
        "Replace a message written by the signed-in member.",
        {
            "channel_id": ("string", "Channel ID from the channel list or creation."),
            "message_id": ("string", "Message ID from the channel history."),
            "text": ("string", "Exact text to save or send."),
        },
        {
            "channel_id": ("string", "Channel id."),
            "message_id": ("string", "Message id."),
            "text": ("string", "Exact saved text."),
        },
    ),
    tool_doc(
        "chat_pin_message",
        "Pin a channel message as the owner or moderator.",
        {
            "channel_id": ("string", "Channel ID from the channel list or creation."),
            "message_id": ("string", "Message ID from the channel history."),
        },
        {
            "channel_id": ("string", "Channel id."),
            "message_id": ("string", "Message id."),
            "pinned": ("boolean", "Pinned."),
        },
    ),
    tool_doc(
        "chat_send_direct",
        "Send exact text to another team member.",
        {
            "user_id": ("string", "Team member ID from the workspace directory."),
            "text": ("string", "Exact text to save or send."),
        },
        {
            "message_id": ("string", "Message id."),
            "recipient": ("string", "Recipient."),
            "text": ("string", "Exact saved text."),
        },
    ),
    tool_doc(
        "chat_set_role",
        "Set an existing member's role as the channel owner.",
        {
            "channel_id": ("string", "Channel ID from the channel list or creation."),
            "user_id": ("string", "Team member ID from the workspace directory."),
            "role": ("string", "New role, either member or moderator."),
        },
        {"channel_id": ("string", "Channel id."), "user_id": ("string", "User id."), "role": ("string", "Role.")},
    ),
    tool_doc(
        "chat_archive_channel",
        "Archive an active channel as its owner.",
        {"channel_id": ("string", "Channel ID from the channel list or creation.")},
        {"channel_id": ("string", "Channel id."), "archived": ("boolean", "Archived.")},
    ),
]
