"""Held-out SmartHomeAPI environment reserved strictly for internal Dev/Validation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import home_archive

DEFAULT_STATE: dict[str, Any] = {
    "homes": {"HOME01": "9042"},
    "rooms": ["LivingRoom", "Bedroom", "Entryway"],
    "devices": {
        "LGT1": {"room": "LivingRoom", "kind": "light", "power": False, "brightness": 50},
        "THM1": {"room": "LivingRoom", "kind": "thermostat", "power": True, "target_celsius": 22, "mode": "auto"},
        "LCK1": {"room": "Entryway", "kind": "lock", "locked": True},
    },
    "scenes": {
        "night_mode": [
            {"device_id": "LGT1", "action": "power", "value": False},
            {"device_id": "LCK1", "action": "lock", "value": True},
        ]
    },
    "active_home": None,
}

_API_PREFIX = (
    "This tool belongs to SmartHomeAPI, which controls home hub authentication, room devices, "
    "lighting brightness, thermostat temperature, door locks, and automation scenes. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "hub_authenticate",
        "description": f"{_API_PREFIX}Authenticate with the smart-home hub using a home ID and PIN.",
        "parameters": {
            "type": "dict",
            "properties": {
                "home_id": {"type": "string", "description": "Home hub identifier (e.g., 'HOME01')."},
                "pin": {"type": "string", "description": "Four-digit hub PIN."},
            },
            "required": ["home_id", "pin"],
        },
        "response": {
            "type": "dict",
            "properties": {"authenticated": {"type": "boolean", "description": "Whether login succeeded."}},
        },
    },
    {
        "name": "hub_get_auth_status",
        "description": f"{_API_PREFIX}Check whether the smart-home hub session is authenticated.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "authenticated": {"type": "boolean", "description": "Authentication status."},
                "home_id": {"type": "string", "description": "Active home ID or null."},
            },
        },
    },
    {
        "name": "list_home_rooms",
        "description": f"{_API_PREFIX}Return all configured rooms in the authenticated home.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {"rooms": {"type": "array", "description": "Room names."}},
        },
    },
    {
        "name": "list_room_devices",
        "description": f"{_API_PREFIX}List all devices installed in a specified room.",
        "parameters": {
            "type": "dict",
            "properties": {
                "room_name": {"type": "string", "description": "Name of the room to inspect."},
            },
            "required": ["room_name"],
        },
        "response": {
            "type": "dict",
            "properties": {"devices": {"type": "array", "description": "Device records in the room."}},
        },
    },
    {
        "name": "get_device_state",
        "description": f"{_API_PREFIX}Retrieve the current state of one smart-home device.",
        "parameters": {
            "type": "dict",
            "properties": {
                "device_id": {"type": "string", "description": "Unique device identifier."},
            },
            "required": ["device_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"device_id": {"type": "string", "description": "Device state fields."}},
        },
    },
    {
        "name": "set_device_power",
        "description": f"{_API_PREFIX}Turn a light, thermostat, or plug device on or off.",
        "parameters": {
            "type": "dict",
            "properties": {
                "device_id": {"type": "string", "description": "Device identifier."},
                "power_on": {"type": "boolean", "description": "True to power on, False to power off."},
            },
            "required": ["device_id", "power_on"],
        },
        "response": {
            "type": "dict",
            "properties": {"power": {"type": "boolean", "description": "Updated power state."}},
        },
    },
    {
        "name": "set_thermostat_temp",
        "description": f"{_API_PREFIX}Set target temperature (16-30 C) and mode ('auto', 'heat', 'cool') on a thermostat.",
        "parameters": {
            "type": "dict",
            "properties": {
                "device_id": {"type": "string", "description": "Thermostat device ID."},
                "target_celsius": {"type": "integer", "description": "Target temperature in Celsius (16-30)."},
                "mode": {
                    "type": "string",
                    "description": "Operating mode: 'auto', 'heat', or 'cool'.",
                    "default": "auto",
                },
            },
            "required": ["device_id", "target_celsius"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "target_celsius": {"type": "integer", "description": "Updated target temperature."},
                "mode": {"type": "string", "description": "Updated mode."},
            },
        },
    },
    {
        "name": "set_light_brightness",
        "description": f"{_API_PREFIX}Set brightness percentage (0-100) for a light that is currently powered on.",
        "parameters": {
            "type": "dict",
            "properties": {
                "device_id": {"type": "string", "description": "Light device ID."},
                "brightness": {"type": "integer", "description": "Brightness percentage from 0 to 100."},
            },
            "required": ["device_id", "brightness"],
        },
        "response": {
            "type": "dict",
            "properties": {"brightness": {"type": "integer", "description": "Updated brightness."}},
        },
    },
    {
        "name": "set_door_lock",
        "description": f"{_API_PREFIX}Lock or unlock a smart door lock.",
        "parameters": {
            "type": "dict",
            "properties": {
                "device_id": {"type": "string", "description": "Door lock device ID."},
                "locked": {"type": "boolean", "description": "True to lock, False to unlock."},
            },
            "required": ["device_id", "locked"],
        },
        "response": {
            "type": "dict",
            "properties": {"locked": {"type": "boolean", "description": "Updated lock state."}},
        },
    },
    {
        "name": "activate_scene",
        "description": f"{_API_PREFIX}Execute all device actions configured for a named smart-home scene.",
        "parameters": {
            "type": "dict",
            "properties": {
                "scene_name": {"type": "string", "description": "Configured scene name (e.g., 'night_mode')."},
            },
            "required": ["scene_name"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "scene_name": {"type": "string", "description": "Activated scene name."},
                "applied_count": {"type": "integer", "description": "Number of device actions applied."},
            },
        },
    },
]


class SmartHomeAPI:
    """Stateful smart-home hub simulator reserved for held-out Dev/Validation."""

    def __init__(self) -> None:
        self.homes: dict[str, str] = {}
        self.rooms: list[str] = []
        self.devices: dict[str, dict[str, Any]] = {}
        self.scenes: dict[str, list[dict[str, Any]]] = {}
        self.active_home: str | None = None
        self._api_description = _API_PREFIX

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load home state and optionally inject distractor basement/utility devices."""
        defaults = deepcopy(DEFAULT_STATE)
        self.homes = deepcopy(scenario.get("homes", defaults["homes"]))
        self.rooms = list(scenario.get("rooms", defaults["rooms"]))
        self.devices = deepcopy(scenario.get("devices", defaults["devices"]))
        self.scenes = deepcopy(scenario.get("scenes", defaults["scenes"]))
        self.active_home = scenario.get("active_home", defaults["active_home"])
        if long_context and (count := scenario.get("rich_context_records", 0)):
            if "UtilityWing" not in self.rooms:
                self.rooms.append("UtilityWing")
            self.devices.update(home_archive(count))
        elif long_context:
            if "UtilityWing" not in self.rooms:
                self.rooms.append("UtilityWing")
            for idx in range(1, 41):
                dev_id = f"SENLC{idx:03d}"
                if dev_id in self.devices:
                    continue
                self.devices[dev_id] = {
                    "room": "UtilityWing",
                    "kind": "plug",
                    "power": bool(idx % 2),
                }

    def hub_authenticate(self, home_id: str, pin: str) -> dict[str, Any]:
        """Authenticate with the home hub."""
        if self.homes.get(home_id) != str(pin):
            return {"error": "Invalid home ID or PIN."}
        self.active_home = home_id
        return {"authenticated": True, "home_id": home_id}

    def hub_get_auth_status(self) -> dict[str, Any]:
        """Return current hub authentication state."""
        return {"authenticated": self.active_home is not None, "home_id": self.active_home}

    def list_home_rooms(self) -> dict[str, Any]:
        """List rooms in the authenticated home."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        return {"rooms": list(self.rooms)}

    def list_room_devices(self, room_name: str) -> dict[str, Any]:
        """List devices inside a room."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        if room_name not in self.rooms:
            return {"error": f"Room '{room_name}' not found."}
        devices = [
            {"device_id": dev_id, **meta} for dev_id, meta in sorted(self.devices.items()) if meta["room"] == room_name
        ]
        return {"devices": devices}

    def get_device_state(self, device_id: str) -> dict[str, Any]:
        """Inspect one device state."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        dev = self.devices.get(device_id)
        if dev is None:
            return {"error": f"Device '{device_id}' not found."}
        return {"device_id": device_id, **dev}

    def set_device_power(self, device_id: str, power_on: bool) -> dict[str, Any]:
        """Toggle power on a powered device."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        dev = self.devices.get(device_id)
        if dev is None:
            return {"error": f"Device '{device_id}' not found."}
        if "power" not in dev:
            return {"error": f"Device '{device_id}' of kind '{dev['kind']}' does not support power toggling."}
        dev["power"] = bool(power_on)
        return {"device_id": device_id, "power": dev["power"]}

    def set_thermostat_temp(self, device_id: str, target_celsius: int, mode: str = "auto") -> dict[str, Any]:
        """Set target Celsius and mode on a thermostat."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        dev = self.devices.get(device_id)
        if dev is None or dev["kind"] != "thermostat":
            return {"error": f"Thermostat '{device_id}' not found."}
        if not dev.get("power", False):
            return {"error": f"Thermostat '{device_id}' is powered off. Power it on first."}
        if not (16 <= target_celsius <= 30):
            return {"error": "Temperature must be between 16 and 30 Celsius."}
        if mode not in ("auto", "heat", "cool"):
            return {"error": f"Unsupported mode '{mode}'. Choose from auto, heat, cool."}
        dev["target_celsius"] = target_celsius
        dev["mode"] = mode
        return {"device_id": device_id, "target_celsius": target_celsius, "mode": mode}

    def set_light_brightness(self, device_id: str, brightness: int) -> dict[str, Any]:
        """Adjust light brightness when powered on."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        dev = self.devices.get(device_id)
        if dev is None or dev["kind"] != "light":
            return {"error": f"Light '{device_id}' not found."}
        if not dev.get("power", False):
            return {"error": f"Light '{device_id}' is currently off. Turn it on before setting brightness."}
        if not (0 <= brightness <= 100):
            return {"error": "Brightness must be between 0 and 100."}
        dev["brightness"] = brightness
        return {"device_id": device_id, "brightness": brightness}

    def set_door_lock(self, device_id: str, locked: bool) -> dict[str, Any]:
        """Lock or unlock a smart door lock."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        dev = self.devices.get(device_id)
        if dev is None or dev["kind"] != "lock":
            return {"error": f"Door lock '{device_id}' not found."}
        dev["locked"] = bool(locked)
        return {"device_id": device_id, "locked": dev["locked"]}

    def activate_scene(self, scene_name: str) -> dict[str, Any]:
        """Apply all actions defined in a named scene."""
        if self.active_home is None:
            return {"error": "Hub authentication required."}
        actions = self.scenes.get(scene_name)
        if actions is None:
            return {"error": f"Scene '{scene_name}' not found."}
        applied = 0
        for step in actions:
            dev = self.devices.get(step["device_id"])
            if dev is None:
                continue
            action = step["action"]
            if action == "power" and "power" in dev:
                dev["power"] = bool(step["value"])
                applied += 1
            elif action == "lock" and dev["kind"] == "lock":
                dev["locked"] = bool(step["value"])
                applied += 1
            elif action == "brightness" and dev["kind"] == "light":
                dev["power"] = True
                dev["brightness"] = int(step["value"])
                applied += 1
            elif action == "target_celsius" and dev["kind"] == "thermostat":
                dev["power"] = True
                dev["target_celsius"] = int(step["value"])
                applied += 1
        return {"scene_name": scene_name, "applied_count": applied}
