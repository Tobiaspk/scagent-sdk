"""scagent's per-user home: what this machine has built, and its local settings.

The home is ``$SCAGENT_HOME`` or ``~/.scagent``. It holds:

- ``config.toml``, written by ``scagent setup``: where each compute runtime was built, which lock
  entry it was built from, and variables every compute environment receives (reference model
  paths, for example). It is small and plain, so a person can read and edit it.
- ``.env``, optional secrets such as ``TAVILY_API_KEY``.
- ``envs/``, the default place runtimes are built; ``scagent setup --envs-dir`` puts them anywhere.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tomli

from scagent.errors import EnvironmentProfileError

CONFIG_SCHEMA_VERSION = 1


def home() -> Path:
    configured = os.environ.get("SCAGENT_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".scagent"


def config_path() -> Path:
    return home() / "config.toml"


def env_file() -> Path:
    return home() / ".env"


@dataclass(frozen=True)
class BuiltRuntime:
    """One compute runtime as built on this machine."""

    name: str
    prefix: Path
    # Hash of this runtime's entry in the lock it was built from (see scagent.execution.lock).
    lock_hash: str
    # The Pixi manifest and lock it was built from, kept for provenance.
    manifest: Path

    @property
    def lock(self) -> Path:
        return self.manifest.with_name("pixi.lock")


@dataclass(frozen=True)
class HostConfig:
    runtimes: dict[str, BuiltRuntime] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    envs_dir: Path | None = None
    written_at: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> HostConfig | None:
        """The machine's configuration, or None if ``scagent setup`` has not been run."""

        source = path or config_path()
        if not source.is_file():
            return None
        try:
            raw = tomli.loads(source.read_text(encoding="utf-8"))
        except tomli.TOMLDecodeError as exc:
            raise EnvironmentProfileError(f"invalid scagent config {source}: {exc}") from exc
        if int(raw.get("schema_version", 0)) != CONFIG_SCHEMA_VERSION:
            raise EnvironmentProfileError(
                f"{source} has an unsupported schema_version; run scagent setup again"
            )
        runtimes: dict[str, BuiltRuntime] = {}
        for name, value in (raw.get("runtimes") or {}).items():
            if not isinstance(value, dict):
                raise EnvironmentProfileError(f"{source}: runtimes.{name} must be a table")
            try:
                runtimes[name] = BuiltRuntime(
                    name=name,
                    prefix=Path(str(value["prefix"])).expanduser(),
                    lock_hash=str(value["lock_hash"]),
                    manifest=Path(str(value["manifest"])).expanduser(),
                )
            except KeyError as exc:
                raise EnvironmentProfileError(
                    f"{source}: runtimes.{name} is missing {exc.args[0]}"
                ) from exc
        environment = raw.get("environment") or {}
        if not isinstance(environment, dict) or not all(
            isinstance(value, str) for value in environment.values()
        ):
            raise EnvironmentProfileError(f"{source}: [environment] must hold string values")
        envs_dir = raw.get("envs_dir")
        return cls(
            runtimes=runtimes,
            environment={str(key): str(value) for key, value in environment.items()},
            envs_dir=Path(str(envs_dir)).expanduser() if envs_dir else None,
            written_at=str(raw.get("written_at", "")),
        )

    def to_toml(self) -> str:
        lines = [
            "# Written by `scagent setup`. Safe to edit; setup keeps [environment] as you left it.",
            f"schema_version = {CONFIG_SCHEMA_VERSION}",
            f'written_at = "{self.written_at}"',
        ]
        if self.envs_dir is not None:
            lines.append(f"envs_dir = {_quote(str(self.envs_dir))}")
        lines.append("")
        lines.append("# Variables every compute environment and readiness probe receives.")
        lines.append("[environment]")
        lines.extend(f"{key} = {_quote(value)}" for key, value in sorted(self.environment.items()))
        for runtime in sorted(self.runtimes.values(), key=lambda item: item.name):
            lines.extend(
                [
                    "",
                    f"[runtimes.{runtime.name}]",
                    f"prefix = {_quote(str(runtime.prefix))}",
                    f"lock_hash = {_quote(runtime.lock_hash)}",
                    f"manifest = {_quote(str(runtime.manifest))}",
                ]
            )
        return "\n".join(lines) + "\n"

    def write(self, path: Path | None = None) -> Path:
        target = path or config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        stamped = HostConfig(
            runtimes=self.runtimes,
            environment=self.environment,
            envs_dir=self.envs_dir,
            written_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        with tempfile.NamedTemporaryFile(
            "w", dir=target.parent, delete=False, encoding="utf-8", suffix=".tmp"
        ) as handle:
            handle.write(stamped.to_toml())
        Path(handle.name).replace(target)
        return target


def _quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def as_dict(config: HostConfig) -> dict[str, Any]:
    return {
        "envs_dir": str(config.envs_dir) if config.envs_dir else None,
        "environment": dict(config.environment),
        "runtimes": {
            name: {
                "prefix": str(runtime.prefix),
                "lock_hash": runtime.lock_hash,
                "manifest": str(runtime.manifest),
            }
            for name, runtime in config.runtimes.items()
        },
        "written_at": config.written_at,
    }
