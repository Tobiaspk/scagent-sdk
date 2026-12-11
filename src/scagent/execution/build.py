"""Build the compute runtimes this machine needs, with Pixi, outside the install folder.

``scagent setup`` plans first: for every capability it picks the first runtime this machine can
run (CUDA runtimes only where Pixi detects CUDA), and builds the union. Each runtime goes into its
own folder named after the hash of its lock entry, ``<envs_dir>/<runtime>-<hash>``, holding a
copy of the manifest and lock it was built from. Nothing a build needs lives in the installed
package or the user's project, and an upgrade never rebuilds a runtime whose lock entry did not
change.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from scagent.errors import EnvironmentProfileError
from scagent.execution.lock import PixiLock
from scagent.execution.profile import ComputeDefinitions
from scagent.home import BuiltRuntime

PIXI_INSTALL_HINT = (
    "Pixi builds scagent's compute environments. Install it from https://pixi.sh "
    "(for example: curl -fsSL https://pixi.sh/install.sh | sh), then run scagent setup again."
)
_BUILT_MARKER = "built.json"
_FOLDER = re.compile(r"^(?P<runtime>[a-z0-9][a-z0-9-]*)-(?P<hash>[0-9a-f]{16})$")


@dataclass(frozen=True)
class Machine:
    platform: str
    cuda: bool


@dataclass(frozen=True)
class PlannedRuntime:
    name: str
    lock_hash: str
    folder: Path
    # "ready": already built from this exact lock entry; "build": to be built here.
    state: str

    @property
    def prefix(self) -> Path:
        return self.folder / ".pixi" / "envs" / self.name

    @property
    def manifest(self) -> Path:
        return self.folder / "pixi.toml"


@dataclass(frozen=True)
class Plan:
    machine: Machine
    runtimes: tuple[PlannedRuntime, ...]
    # Capabilities this machine cannot get, with the reason.
    skipped: dict[str, str] = field(default_factory=dict)


def find_pixi(explicit: str | None = None) -> Path | None:
    candidates: list[str | None] = [explicit] if explicit else []
    candidates += [shutil.which("pixi"), str(Path.home() / ".pixi" / "bin" / "pixi")]
    for candidate in candidates:
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    return None


def detect_machine(pixi: Path | None) -> Machine:
    """Platform and CUDA availability, as Pixi will see them when it installs.

    Without Pixi (enough when every runtime is already built, for example in a shared folder) the
    platform comes from Python and CUDA from whether ``nvidia-smi`` sees a GPU.
    """

    if pixi is None:
        from scagent.execution.host import host_platform

        try:
            completed = subprocess.run(
                ["nvidia-smi", "-L"], capture_output=True, text=True, check=False, timeout=60
            )
            cuda = completed.returncode == 0 and "GPU" in completed.stdout
        except (OSError, subprocess.SubprocessError):
            cuda = False
        return Machine(platform=host_platform(), cuda=cuda)
    completed = subprocess.run(
        [str(pixi), "info", "--json"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path.home(),
        timeout=120,
    )
    if completed.returncode != 0:
        raise EnvironmentProfileError(f"pixi info failed: {completed.stderr.strip()[-500:]}")
    info = json.loads(completed.stdout)
    virtual = [str(item) for item in info.get("virtual_packages") or []]
    return Machine(
        platform=str(info["platform"]),
        cuda=any(item.startswith("__cuda=") for item in virtual),
    )


def plan(
    definitions: ComputeDefinitions,
    lock: PixiLock,
    machine: Machine,
    envs_dir: Path,
    *,
    cpu_only: bool = False,
) -> Plan:
    def buildable(name: str) -> str | None:
        runtime = definitions.runtimes[name]
        if machine.platform not in lock.platforms(name):
            return f"{name} is not available for {machine.platform}"
        if runtime.cuda and cpu_only:
            return f"{name} needs CUDA and --cpu was given"
        if runtime.cuda and not machine.cuda:
            return f"{name} needs CUDA, which this machine does not have"
        return None

    chosen: set[str] = set()
    skipped: dict[str, str] = {}
    for name, capability in definitions.capabilities.items():
        reasons: list[str] = []
        for runtime in capability.runtimes:
            reason = buildable(runtime)
            gpu_missing = capability.gpu_required and not definitions.runtimes[runtime].cuda
            if reason is None and gpu_missing:
                reason = f"{name} needs a GPU and {runtime} has no CUDA"
            if reason is None:
                chosen.add(runtime)
                break
            reasons.append(reason)
        else:
            skipped[name] = "; ".join(reasons)

    planned = []
    for name in sorted(chosen):
        lock_hash = lock.entry_hash(name, machine.platform)
        folder = envs_dir / f"{name}-{lock_hash}"
        state = "ready" if _is_built(folder, name, lock_hash) else "build"
        planned.append(PlannedRuntime(name, lock_hash, folder, state))
    return Plan(machine, tuple(planned), skipped)


def _is_built(folder: Path, name: str, lock_hash: str) -> bool:
    marker = folder / _BUILT_MARKER
    if not marker.is_file() or not (folder / ".pixi" / "envs" / name / "bin" / "python").is_file():
        return False
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(recorded.get("runtime") == name and recorded.get("lock_hash") == lock_hash)


def _prepare_folder(runtime: PlannedRuntime, manifest: Path) -> None:
    runtime.folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(manifest, runtime.folder / "pixi.toml")
    shutil.copyfile(manifest.with_name("pixi.lock"), runtime.folder / "pixi.lock")
    # Keep the environment inside this folder even if the user's Pixi config detaches them.
    config = runtime.folder / ".pixi" / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("detached-environments = false\n", encoding="utf-8")


def _mark_built(runtime: PlannedRuntime, how: str, pixi_version: str) -> None:
    record = {
        "runtime": runtime.name,
        "lock_hash": runtime.lock_hash,
        "how": how,
        "pixi": pixi_version,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (runtime.folder / _BUILT_MARKER).write_text(json.dumps(record, indent=2) + "\n", "utf-8")


def pixi_version(pixi: Path) -> str:
    completed = subprocess.run(
        [str(pixi), "--version"], capture_output=True, text=True, check=False, timeout=60
    )
    return completed.stdout.strip()


def build(
    runtime: PlannedRuntime,
    *,
    pixi: Path,
    manifest: Path,
    log: Callable[[str], None],
) -> BuiltRuntime:
    """Install one runtime from the lock with Pixi; output streams to this process's stderr."""

    _prepare_folder(runtime, manifest)
    log(f"Building {runtime.name} in {runtime.folder} (this can take a while the first time)")
    environment = dict(os.environ)
    # A shared or network cache directory can be very slow; Pixi's default is fine, but never let
    # a project's own Pixi settings leak in.
    environment.pop("PIXI_PROJECT_MANIFEST", None)
    completed = subprocess.run(
        [
            str(pixi),
            "install",
            "--frozen",
            "--environment",
            runtime.name,
            "--manifest-path",
            str(runtime.manifest),
        ],
        cwd=runtime.folder,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise EnvironmentProfileError(
            f"pixi could not build {runtime.name} (exit {completed.returncode}); "
            "its output is above"
        )
    _mark_built(runtime, "built", pixi_version(pixi))
    share_with_group(runtime.folder)
    return BuiltRuntime(runtime.name, runtime.prefix, runtime.lock_hash, runtime.manifest)


def share_with_group(folder: Path) -> None:
    """Let the group read a new runtime when its parent folder is shared with that group.

    Pixi writes some files owner-only (its per-package records under conda-meta), so a runtime
    built in a lab's shared folder would otherwise be partly unreadable to the people it is for.
    """

    if not folder.parent.stat().st_mode & stat.S_IRGRP:
        return
    for root, directories, names in os.walk(folder):
        for name in directories:
            _add_group_access(Path(root) / name, execute=True)
        for name in names:
            path = Path(root) / name
            _add_group_access(path, execute=bool(path.lstat().st_mode & stat.S_IXUSR))
    _add_group_access(folder, execute=True)


def _add_group_access(path: Path, *, execute: bool) -> None:
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        return
    wanted = mode | stat.S_IRGRP | (stat.S_IXGRP if execute else 0)
    if wanted != mode:
        path.chmod(stat.S_IMODE(wanted))


def stale_folders(envs_dir: Path, keep: set[Path]) -> list[Path]:
    """Runtime folders under ``envs_dir`` the current configuration no longer uses."""

    if not envs_dir.is_dir():
        return []
    kept = {path.resolve() for path in keep}
    return sorted(
        path
        for path in envs_dir.iterdir()
        if path.is_dir() and _FOLDER.match(path.name) and path.resolve() not in kept
    )
