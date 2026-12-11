"""``scagent setup``: build this machine's compute runtimes and record them.

Run once per machine, and again after upgrading scagent; a runtime whose lock entry did not change
is reused. Everything is written under the scagent home (``~/.scagent`` by default) or the
``--envs-dir`` the user chooses, never into the installed package or a project folder.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import tomli

from scagent import home, resources
from scagent.errors import EnvironmentProfileError, ScagentError
from scagent.execution import host
from scagent.execution.broker import EnvironmentBroker
from scagent.execution.build import (
    PIXI_INSTALL_HINT,
    build,
    detect_machine,
    find_pixi,
    plan,
    stale_folders,
)
from scagent.home import BuiltRuntime, HostConfig


@dataclass(frozen=True)
class SetupOptions:
    envs_dir: Path | None = None
    cpu_only: bool = False
    site: str | None = None
    pixi: str | None = None
    dry_run: bool = False
    prune: bool = False


@dataclass(frozen=True)
class Site:
    """Shared settings for one place scagent runs, such as a cluster (``compute/sites/*.toml``)."""

    environment: dict[str, str]
    # Where that place's runtimes are already built, readable by everyone who uses it.
    envs_dir: Path | None = None


def _site(name: str) -> Site:
    """A shipped site (``--site iris``) or a site file the user names."""

    path = Path(name).expanduser()
    if not path.is_file():
        path = resources.compute_dir() / "sites" / f"{name}.toml"
    if not path.is_file():
        known = sorted(item.stem for item in (resources.compute_dir() / "sites").glob("*.toml"))
        raise EnvironmentProfileError(
            f"no site named {name!r}; known sites: {', '.join(known) or 'none'}"
        )
    raw = tomli.loads(path.read_text(encoding="utf-8"))
    values = raw.get("environment") or {}
    if not isinstance(values, dict):
        raise EnvironmentProfileError(f"{path}: [environment] must be a table")
    envs_dir = raw.get("envs_dir")
    return Site(
        environment={str(key): str(value) for key, value in values.items()},
        envs_dir=Path(str(envs_dir)).expanduser() if envs_dir else None,
    )


def run(options: SetupOptions, log: Callable[[str], None] | None = None) -> int:
    say = log or (lambda message: print(message, file=sys.stderr))
    pixi = find_pixi(options.pixi)
    existing = HostConfig.load() or HostConfig()
    site = _site(options.site) if options.site else Site(environment={})
    envs_dir = (
        options.envs_dir or site.envs_dir or existing.envs_dir or home.home() / "envs"
    ).expanduser()
    environment = {**existing.environment, **site.environment}

    machine = detect_machine(pixi)
    definitions = host.definitions()
    the_plan = plan(definitions, host.lock(), machine, envs_dir, cpu_only=options.cpu_only)

    gpu = "with CUDA" if machine.cuda else "without CUDA"
    say(f"Machine: {machine.platform}, {gpu}. Runtimes go in {envs_dir}")
    for runtime in the_plan.runtimes:
        action = "already built" if runtime.state == "ready" else "to build"
        say(f"  {runtime.name}: {action} ({runtime.folder.name})")
    for capability, reason in sorted(the_plan.skipped.items()):
        say(f"  {capability}: not available here ({reason})")
    if options.dry_run:
        return 0
    needs_building = [runtime.name for runtime in the_plan.runtimes if runtime.state != "ready"]
    if needs_building and pixi is None:
        raise EnvironmentProfileError(
            f"{', '.join(needs_building)} must be built here. {PIXI_INSTALL_HINT}"
        )

    manifest = resources.compute_dir() / "pixi.toml"
    built: dict[str, BuiltRuntime] = dict(existing.runtimes)
    for runtime in the_plan.runtimes:
        if runtime.state == "ready":
            built[runtime.name] = BuiltRuntime(
                runtime.name, runtime.prefix, runtime.lock_hash, runtime.manifest
            )
        else:
            assert pixi is not None  # checked above
            built[runtime.name] = build(runtime, pixi=pixi, manifest=manifest, log=say)
        # Record each runtime as soon as it exists, so an interrupted setup keeps its progress.
        HostConfig(runtimes=built, environment=environment, envs_dir=envs_dir).write()

    config = HostConfig(runtimes=built, environment=environment, envs_dir=envs_dir)
    written = config.write()
    say(f"Wrote {written}")

    if options.prune:
        keep = {runtime.manifest.parent for runtime in built.values()}
        for folder in stale_folders(envs_dir, keep):
            say(f"Removing unused {folder}")
            shutil.rmtree(folder)

    return _check(config, say)


def _check(config: HostConfig, say: Callable[[str], None]) -> int:
    """Import every capability's modules in its runtime, and try the GPU where one is used."""

    say("Checking each capability in its runtime...")
    registry = host.registry(config)
    try:
        results = EnvironmentBroker(registry).probe_all()
    except ScagentError as exc:
        say(f"  FAIL  {exc}")
        return 1
    failed = 0
    for result in results:
        name = str(result.get("name", "?"))
        if result.get("available", True):
            say(f"  ok    {name} (runs on {result.get('compute_backend') or 'cpu'})")
        else:
            failed += 1
            say(f"  FAIL  {name}: {result.get('error')}")
    for name, reason in sorted(registry.unavailable.items()):
        say(f"  --    {name}: {reason}")
    if failed:
        say(f"{failed} capability check(s) failed; see above. Rerun scagent setup after fixing.")
        return 1
    say("Ready. Restart your agent, or reconnect its scagent server, to use these environments.")
    return 0


def describe(config: HostConfig | None) -> dict[str, object]:
    """What setup recorded, for ``scagent doctor``."""

    if config is None:
        return {"configured": False, "config": str(home.config_path())}
    return {"configured": True, "config": str(home.config_path()), **home.as_dict(config)}

