"""Put the skills and the compute lock inside built wheels, but not editable installs.

An installed scagent must carry the skills it serves and the exact lock its compute environments
are built from. In an editable install those files are read from the checkout instead; copying
them into site-packages would shadow the source package.
"""

from __future__ import annotations

from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

PACKAGED = {
    "skills": "scagent/skills",
    "pixi.toml": "scagent/compute/pixi.toml",
    "pixi.lock": "scagent/compute/pixi.lock",
}


class CustomBuildHook(BuildHookInterface):  # type: ignore[misc]
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "standard":
            build_data["force_include"].update(PACKAGED)
