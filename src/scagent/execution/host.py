"""This machine's compute: the shipped definitions resolved against what setup has built."""

from __future__ import annotations

import platform

from scagent import resources
from scagent.execution.lock import PixiLock
from scagent.execution.profile import ComputeDefinitions, EnvironmentRegistry
from scagent.home import HostConfig

_PLATFORMS = {
    ("Linux", "x86_64"): "linux-64",
    ("Linux", "aarch64"): "linux-aarch64",
    ("Darwin", "arm64"): "osx-arm64",
    ("Darwin", "x86_64"): "osx-64",
}


def host_platform() -> str:
    """This machine's platform in Pixi's naming."""

    system, machine = platform.system(), platform.machine()
    return _PLATFORMS.get((system, machine), f"{system.lower()}-{machine}")


def definitions() -> ComputeDefinitions:
    return ComputeDefinitions.read(resources.compute_dir() / "environments.toml")


def lock() -> PixiLock:
    return PixiLock.read(resources.compute_dir() / "pixi.lock")


def registry(config: HostConfig) -> EnvironmentRegistry:
    """The capabilities this machine can run, noting runtimes built from another release."""

    shipped = lock()
    here = host_platform()
    current = {
        name: shipped.entry_hash(name, here)
        for name in config.runtimes
        if here in shipped.platforms(name)
    }
    return definitions().registry(
        config.runtimes, environment=config.environment, current_hashes=current
    )
