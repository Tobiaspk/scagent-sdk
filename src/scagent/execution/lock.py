"""What a Pixi lock pins for each environment, and a hash of exactly that.

A runtime is built into a folder named after the hash of its own lock entry (its channels,
indexes, options and packages for this platform), not of the whole lock. A release that changes
one environment then builds a fresh folder for that environment only; every other runtime keeps
the folder it already has, and an existing build can be adopted when its entry is identical.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scagent.errors import EnvironmentProfileError


@dataclass(frozen=True)
class PixiLock:
    path: Path
    environments: dict[str, dict[str, Any]]
    # Lock platform name -> conda subdir. A named platform (``linux-64-cuda-13-1``) carries
    # extra virtual packages but installs on its subdir (``linux-64``).
    subdirs: dict[str, str]

    @classmethod
    def read(cls, path: Path) -> PixiLock:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise EnvironmentProfileError(f"Pixi lock not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise EnvironmentProfileError(f"invalid Pixi lock {path}: {exc}") from exc
        environments = raw.get("environments") if isinstance(raw, dict) else None
        if not isinstance(environments, dict):
            raise EnvironmentProfileError(f"{path} lists no environments")
        subdirs = {}
        for item in raw.get("platforms") or []:
            if isinstance(item, dict) and item.get("name"):
                subdirs[str(item["name"])] = str(item.get("subdir") or item["name"])
        environments_by_name = {str(name): value or {} for name, value in environments.items()}
        return cls(path, environments_by_name, subdirs)

    def _packages(self, environment: str) -> dict[str, list[Any]]:
        """Locked packages per conda subdir (``linux-64``, ``osx-arm64``)."""

        packages = self.environments.get(environment, {}).get("packages") or {}
        return {self.subdirs.get(name, name): items for name, items in packages.items() if items}

    def platforms(self, environment: str) -> tuple[str, ...]:
        return tuple(sorted(self._packages(environment)))

    def entry_hash(self, environment: str, platform: str) -> str:
        """A short, stable hash of everything this lock pins for one environment on one platform."""

        entry = self.environments.get(environment)
        packages = self._packages(environment)
        if platform not in packages:
            raise EnvironmentProfileError(
                f"{self.path.name} has no {environment!r} environment for {platform}"
            )
        pinned = {
            "channels": entry.get("channels"),  # type: ignore[union-attr]
            "indexes": entry.get("indexes"),  # type: ignore[union-attr]
            "options": entry.get("options"),  # type: ignore[union-attr]
            "packages": sorted(json.dumps(item, sort_keys=True) for item in packages[platform]),
        }
        encoded = json.dumps(pinned, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]
